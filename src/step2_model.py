"""Step 2 neural models for multi-frequency probabilistic streamflow forecasting.

MFGAP-X (Multi-Frequency Gauge-Adaptive Probabilistic Cross-attention) is
inspired by PatchX's separation of endogenous streamflow state and exogenous
meteorological forcing. It differs in four material ways:

1. It encodes hourly, 6-hourly, and daily resolutions rather than downsampling
   one daily sequence inside the network.
2. It uses static basin attributes in independently trained gauged and ungauged
   regional models. Gauge availability is fixed for each fit; the active
   protocol does not use gauge dropout to share weights between modes.
3. It decodes only the requested lead times with lead-conditioned queries and
   can ingest forecast meteorology and an optional NWM prior.
4. It returns ordered conditional quantiles instead of a deterministic point.

All streamflow tensors supplied to the network should use the same transformed
target space, preferably standardized log1p specific discharge (mm h-1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


LEAD_HOURS: tuple[int, ...] = tuple(
    list(range(1, 25))
    + [30, 36, 42]
    + list(range(48, 121, 12))
    + list(range(144, 241, 24))
)
"""Unique requested forecast leads: 1-24 h, then sparse leads through 240 h."""

DEFAULT_QUANTILES: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)

if len(LEAD_HOURS) != 39 or LEAD_HOURS[-1] != 240:
    raise RuntimeError("The forecast lead schedule must contain 39 unique leads through 240 h.")


@dataclass(frozen=True)
class HydroModelConfig:
    """Architecture configuration for independently fitted MFGAP-X models."""

    forcing_dim: int
    static_dim: int
    d_model: int = 96
    n_heads: int = 4
    encoder_layers: int = 2
    lstm_layers: int = 2
    dropout: float = 0.10
    flow_patch_size: int = 6
    max_flow_age_hours: int = 24
    frequency_steps: tuple[tuple[str, int], ...] = (
        ("hourly", 1),
        ("six_hourly", 6),
        ("daily", 24),
    )
    lead_hours: tuple[int, ...] = LEAD_HOURS
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    use_nwm_prior: bool = True

    def __post_init__(self) -> None:
        if self.forcing_dim <= 0 or self.static_dim <= 0:
            raise ValueError("forcing_dim and static_dim must be positive.")
        if self.n_heads <= 0 or self.d_model <= 0 or self.d_model % self.n_heads:
            raise ValueError("d_model must be positive and divisible by n_heads.")
        if self.encoder_layers <= 0 or self.lstm_layers <= 0:
            raise ValueError("encoder_layers and lstm_layers must be positive.")
        if self.flow_patch_size <= 0:
            raise ValueError("flow_patch_size must be positive.")
        if self.max_flow_age_hours < 0:
            raise ValueError("max_flow_age_hours must be non-negative.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if (
            not self.lead_hours
            or any(lead <= 0 for lead in self.lead_hours)
            or tuple(sorted(set(self.lead_hours))) != self.lead_hours
        ):
            raise ValueError("lead_hours must be positive, strictly increasing, and unique.")
        if (
            not self.quantiles
            or len(set(self.quantiles)) != len(self.quantiles)
            or tuple(sorted(self.quantiles)) != self.quantiles
        ):
            raise ValueError("quantiles must be a non-empty, strictly increasing tuple.")
        if 0.5 not in self.quantiles or len(self.quantiles) % 2 != 1:
            raise ValueError("quantiles must have an odd count and contain 0.5.")
        if any(not 0 < q < 1 for q in self.quantiles):
            raise ValueError("all quantiles must lie strictly between zero and one.")
        if not self.frequency_steps:
            raise ValueError("at least one input frequency is required.")
        names = [name for name, _ in self.frequency_steps]
        if len(names) != len(set(names)) or any(step <= 0 for _, step in self.frequency_steps):
            raise ValueError("frequency names must be unique and step sizes positive.")


def _time_features(hours: Tensor, maximum_hour: float) -> Tensor:
    """Continuous duration-aware features used by history and lead embeddings."""

    scaled = hours / max(maximum_hour, 1.0)
    log_scaled = torch.log1p(hours) / math.log1p(max(maximum_hour, 1.0))
    daily_angle = 2 * math.pi * hours / 24.0
    annual_angle = 2 * math.pi * hours / (24.0 * 365.25)
    return torch.stack(
        (
            scaled,
            log_scaled,
            torch.sin(daily_angle),
            torch.cos(daily_angle),
            torch.sin(annual_angle),
            torch.cos(annual_angle),
        ),
        dim=-1,
    )


class DurationEmbedding(nn.Module):
    """Projects physical lag/lead durations into the model latent space."""

    def __init__(self, d_model: int, maximum_hour: float) -> None:
        super().__init__()
        self.maximum_hour = float(maximum_hour)
        self.projection = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, hours: Tensor) -> Tensor:
        return self.projection(_time_features(hours, self.maximum_hour))


class FrequencyEncoder(nn.Module):
    """Encodes one physical input frequency while preserving token resolution."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        step_hours: int,
    ) -> None:
        super().__init__()
        self.step_hours = int(step_hours)
        self.input_projection = nn.Linear(input_dim, d_model)
        self.duration_embedding = DurationEmbedding(d_model, maximum_hour=24 * 365.25)
        self.scale_embedding = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, values: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if values.ndim != 3:
            raise ValueError("frequency inputs must have shape [batch, time, feature].")
        batch, length, _ = values.shape
        if valid_mask is None:
            valid_mask = torch.isfinite(values).all(dim=-1)
        if valid_mask.shape != (batch, length):
            raise ValueError("frequency mask must have shape [batch, time].")
        valid_mask = valid_mask.bool() & torch.isfinite(values).all(dim=-1)
        if (~valid_mask).all(dim=1).any():
            raise ValueError("each frequency sequence must contain at least one valid token.")

        lag_hours = torch.arange(length, 0, -1, device=values.device, dtype=values.dtype)
        lag_hours = lag_hours * self.step_hours
        clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        clean = clean * valid_mask.to(clean.dtype).unsqueeze(-1)
        tokens = self.input_projection(clean)
        tokens = tokens + self.duration_embedding(lag_hours).unsqueeze(0) + self.scale_embedding
        tokens = self.encoder(tokens, src_key_padding_mask=~valid_mask)
        return self.output_norm(tokens), ~valid_mask


class DepthwiseSeparableTokenBlock(nn.Module):
    """Parameter-efficient local temporal block adapted from PatchX."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: Tensor) -> Tensor:
        residual = tokens
        values = tokens.transpose(1, 2)
        values = self.depthwise(values)
        values = F.gelu(values)
        values = self.pointwise(values).transpose(1, 2)
        values = self.dropout(F.gelu(values))
        return self.norm(values + residual)


class FlowStateEncoder(nn.Module):
    """Patch-encodes observed discharge and its availability mask."""

    def __init__(self, d_model: int, patch_size: int, dropout: float) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.patch_projection = nn.Conv1d(
            2,
            d_model,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        self.local_block = DepthwiseSeparableTokenBlock(d_model, dropout)
        self.lag_embedding = DurationEmbedding(d_model, maximum_hour=24 * 31)
        self.pool_score = nn.Linear(d_model, 1)
        self.recency_decay = nn.Parameter(torch.tensor(0.0))
        self.summary_projection = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Sequential(nn.Linear(d_model, d_model), nn.Sigmoid())
        self.norm = nn.LayerNorm(d_model)

    def forward(self, flow_history: Tensor, flow_mask: Tensor) -> tuple[Tensor, Tensor]:
        if flow_history.ndim == 3 and flow_history.shape[-1] == 1:
            flow_history = flow_history[..., 0]
        if flow_history.ndim != 2 or flow_mask.shape != flow_history.shape:
            raise ValueError("flow_history and flow_mask must have shape [batch, time].")
        if flow_history.shape[1] < self.patch_size:
            raise ValueError("flow history is shorter than flow_patch_size.")
        if flow_history.shape[1] % self.patch_size:
            raise ValueError("flow history length must be divisible by flow_patch_size.")

        valid = flow_mask.bool() & torch.isfinite(flow_history)
        mask = valid.to(dtype=flow_history.dtype)
        clean_flow = torch.nan_to_num(flow_history, nan=0.0, posinf=0.0, neginf=0.0)
        values = torch.stack((clean_flow * mask, mask), dim=1)
        tokens = self.patch_projection(values).transpose(1, 2)
        n_patches = tokens.shape[1]
        patch_lags = (
            torch.arange(n_patches - 1, -1, -1, device=tokens.device, dtype=tokens.dtype)
            + 0.5
        ) * self.patch_size
        tokens = tokens + self.lag_embedding(patch_lags).unsqueeze(0)
        tokens = self.local_block(tokens)

        patch_validity = F.avg_pool1d(
            mask.unsqueeze(1), kernel_size=self.patch_size, stride=self.patch_size
        ).squeeze(1)
        patch_valid = patch_validity > 0
        scaled_lag = patch_lags / patch_lags.max().clamp_min(1.0)
        scores = self.pool_score(tokens).squeeze(-1)
        scores = scores - F.softplus(self.recency_decay) * scaled_lag.unsqueeze(0)
        scores = scores.masked_fill(~patch_valid, -torch.inf)
        has_flow = valid.any(dim=1)
        # Softmax of an all-masked row is NaN, so temporarily unmask one token.
        safe_scores = scores.clone()
        safe_scores[~has_flow, -1] = 0.0
        weights = torch.softmax(safe_scores, dim=1) * patch_valid.to(tokens.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (tokens * weights.unsqueeze(-1)).sum(dim=1)

        positions = torch.arange(flow_history.shape[1], device=flow_history.device)
        last_index = torch.where(valid, positions.unsqueeze(0), -1).amax(dim=1)
        previous_valid = valid & (positions.unsqueeze(0) < last_index.unsqueeze(1))
        previous_index = torch.where(previous_valid, positions.unsqueeze(0), -1).amax(dim=1)
        last_value = clean_flow.gather(1, last_index.clamp_min(0).unsqueeze(1)).squeeze(1)
        previous_value = clean_flow.gather(1, previous_index.clamp_min(0).unsqueeze(1)).squeeze(1)
        delta_hours = (last_index - previous_index).clamp_min(1)
        slope = (last_value - previous_value) / delta_hours.to(clean_flow.dtype)
        slope = torch.where(previous_index >= 0, slope, torch.zeros_like(slope))
        age_hours = flow_history.shape[1] - 1 - last_index
        age_fraction = age_hours.to(clean_flow.dtype) / max(flow_history.shape[1] - 1, 1)
        summary = torch.stack((last_value, slope, age_fraction), dim=-1)
        summary = summary * has_flow.to(summary.dtype).unsqueeze(-1)
        state = self.norm(pooled * self.gate(pooled) + self.summary_projection(summary))
        missing_age = torch.full_like(age_hours, flow_history.shape[1])
        return state, torch.where(has_flow, age_hours, missing_age)


class MonotoneQuantileHead(nn.Module):
    """Produces non-crossing quantiles around an unconstrained median."""

    def __init__(self, d_model: int, quantiles: Sequence[float]) -> None:
        super().__init__()
        self.quantiles = tuple(float(q) for q in quantiles)
        self.median_index = self.quantiles.index(0.5)
        if self.median_index != len(self.quantiles) // 2:
            raise ValueError("0.5 must be the center quantile.")
        self.projection = nn.Linear(d_model, len(self.quantiles))

    def forward(self, hidden: Tensor) -> Tensor:
        raw = self.projection(hidden)
        middle = raw[..., self.median_index : self.median_index + 1]
        lower_steps = F.softplus(raw[..., : self.median_index]) + 1e-4
        upper_steps = F.softplus(raw[..., self.median_index + 1 :]) + 1e-4
        lower_distance = torch.cumsum(lower_steps.flip(-1), dim=-1).flip(-1)
        upper_distance = torch.cumsum(upper_steps, dim=-1)
        return torch.cat((middle - lower_distance, middle, middle + upper_distance), dim=-1)


class MFGAPX(nn.Module):
    """Multi-Frequency Gauge-Adaptive Probabilistic Cross-attention model."""

    def __init__(self, config: HydroModelConfig) -> None:
        super().__init__()
        self.config = config
        self.frequency_encoders = nn.ModuleDict(
            {
                name: FrequencyEncoder(
                    input_dim=config.forcing_dim,
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_layers=config.encoder_layers,
                    dropout=config.dropout,
                    step_hours=step_hours,
                )
                for name, step_hours in config.frequency_steps
            }
        )
        self.static_encoder = nn.Sequential(
            nn.Linear(config.static_dim, 2 * config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.flow_encoder = FlowStateEncoder(
            config.d_model, config.flow_patch_size, config.dropout
        )
        self.ungauged_state = nn.Parameter(torch.zeros(1, config.d_model))
        self.gauge_mode_embedding = nn.Embedding(2, config.d_model)
        self.lead_embedding = DurationEmbedding(config.d_model, maximum_hour=max(config.lead_hours))
        self.future_projection = nn.Linear(config.forcing_dim + 1, config.d_model)
        self.future_trajectory_encoder = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=1,
            batch_first=True,
        )
        self.future_trajectory_norm = nn.LayerNorm(config.d_model)
        self.nwm_adapter = (
            nn.Sequential(
                nn.Linear(2, config.d_model),
                nn.GELU(),
                nn.Linear(config.d_model, config.d_model),
            )
            if config.use_nwm_prior
            else None
        )
        self.cross_attention = nn.MultiheadAttention(
            config.d_model,
            config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(4 * config.d_model, config.d_model),
            nn.Dropout(config.dropout),
        )
        self.output_norm = nn.LayerNorm(config.d_model)
        self.quantile_head = MonotoneQuantileHead(config.d_model, config.quantiles)
        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "lead_hour_tensor",
            torch.tensor(config.lead_hours, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "future_hour_tensor",
            torch.arange(1, max(config.lead_hours) + 1, dtype=torch.float32),
            persistent=False,
        )

    @property
    def median_index(self) -> int:
        return self.config.quantiles.index(0.5)

    def forward(
        self,
        history_by_frequency: Mapping[str, Tensor],
        future_forcing: Tensor,
        static_attributes: Tensor,
        flow_history: Tensor | None,
        flow_mask: Tensor | None,
        gauge_available: Tensor,
        *,
        history_masks: Mapping[str, Tensor] | None = None,
        future_mask: Tensor | None = None,
        nwm_forecast: Tensor | None = None,
    ) -> Tensor:
        """Return ordered quantiles with shape [batch, lead, quantile].

        ``future_forcing`` must contain the dense hourly forecast trajectory
        from +1 h through the maximum requested lead. Lead queries are causally
        masked and cannot attend to meteorology after their valid time. During
        hindcast development, observed NLDAS forcings may be used only as an
        explicitly labeled oracle-forcing experiment. Operational forecasts
        require archived or live forecast meteorology.
        ``nwm_forecast`` is optional and must already be in the target transform.
        """

        expected_names = tuple(name for name, _ in self.config.frequency_steps)
        if set(history_by_frequency) != set(expected_names):
            raise ValueError(f"history keys must be {expected_names}.")
        batch = static_attributes.shape[0]
        n_leads = len(self.config.lead_hours)
        future_hours = max(self.config.lead_hours)
        if future_forcing.shape != (batch, future_hours, self.config.forcing_dim):
            raise ValueError("future_forcing has an incompatible shape.")
        if static_attributes.shape != (batch, self.config.static_dim):
            raise ValueError("static_attributes has an incompatible shape.")
        if gauge_available.shape not in {(batch,), (batch, 1)}:
            raise ValueError("gauge_available must have shape [batch] or [batch, 1].")

        memory_parts: list[Tensor] = []
        padding_parts: list[Tensor] = []
        masks = history_masks or {}
        for name in expected_names:
            tokens, padding = self.frequency_encoders[name](
                history_by_frequency[name], masks.get(name)
            )
            memory_parts.append(tokens)
            padding_parts.append(padding)

        lead_hours = self.lead_hour_tensor.to(dtype=future_forcing.dtype)
        lead_tokens = self.lead_embedding(lead_hours).unsqueeze(0).expand(batch, -1, -1)
        if future_mask is None:
            future_mask = torch.isfinite(future_forcing).all(dim=-1)
        if future_mask.shape != (batch, future_hours):
            raise ValueError("future_mask must have shape [batch, max_lead_hour].")
        future_valid = future_mask.bool() & torch.isfinite(future_forcing).all(dim=-1)
        clean_future = torch.nan_to_num(future_forcing, nan=0.0, posinf=0.0, neginf=0.0)
        clean_future = clean_future * future_valid.to(clean_future.dtype).unsqueeze(-1)
        future_input = torch.cat(
            (clean_future, future_valid.to(clean_future.dtype).unsqueeze(-1)), dim=-1
        )
        dense_hours = self.future_hour_tensor.to(dtype=future_forcing.dtype)
        dense_lead_tokens = self.lead_embedding(dense_hours).unsqueeze(0)
        future_tokens = self.future_projection(future_input) + dense_lead_tokens
        future_context, _ = self.future_trajectory_encoder(future_tokens)
        future_tokens = self.future_trajectory_norm(future_tokens + future_context)
        memory_parts.append(future_tokens)
        padding_parts.append(~future_valid)

        memory = torch.cat(memory_parts, dim=1)
        memory_padding = torch.cat(padding_parts, dim=1)
        clean_static = torch.nan_to_num(static_attributes, nan=0.0, posinf=0.0, neginf=0.0)
        static_state = self.static_encoder(clean_static)
        if flow_history is None:
            flow_length = history_by_frequency["hourly"].shape[1]
            flow_history = future_forcing.new_zeros((batch, flow_length))
        if flow_mask is None:
            flow_mask = torch.zeros_like(flow_history, dtype=torch.bool)
        flow_state, flow_age = self.flow_encoder(flow_history, flow_mask.bool())
        effective_gauge = (
            gauge_available.reshape(batch).bool()
            & (flow_age <= self.config.max_flow_age_hours)
        )
        state = torch.where(
            effective_gauge.unsqueeze(-1),
            flow_state,
            self.ungauged_state.expand(batch, -1),
        )
        state = state + static_state + self.gauge_mode_embedding(effective_gauge.long())

        query = state.unsqueeze(1) + lead_tokens
        if self.nwm_adapter is not None and nwm_forecast is not None:
            if nwm_forecast.shape != (batch, n_leads):
                raise ValueError("nwm_forecast must have shape [batch, lead].")
            nwm_valid = torch.isfinite(nwm_forecast)
            nwm_features = torch.stack(
                (
                    torch.nan_to_num(nwm_forecast, nan=0.0, posinf=0.0, neginf=0.0),
                    nwm_valid.to(nwm_forecast.dtype),
                ),
                dim=-1,
            )
            query = query + self.nwm_adapter(nwm_features)

        history_token_count = memory.shape[1] - future_hours
        causal_mask = torch.zeros(
            n_leads, memory.shape[1], dtype=torch.bool, device=memory.device
        )
        causal_mask[:, history_token_count:] = (
            self.future_hour_tensor.unsqueeze(0) > self.lead_hour_tensor.unsqueeze(1)
        )
        attended, _ = self.cross_attention(
            query,
            memory,
            memory,
            key_padding_mask=memory_padding,
            attn_mask=causal_mask,
            need_weights=False,
        )
        hidden = self.attention_norm(query + self.dropout(attended))
        hidden = self.output_norm(hidden + self.feed_forward(hidden))
        return self.quantile_head(hidden)


class LSTMQuantileBaseline(nn.Module):
    """Strong multi-resolution encoder-decoder LSTM with matched information.

    Each historical resolution has its own LSTM. A separate causal future LSTM
    consumes the full +1...+240 h forcing trajectory, and its states at the 39
    requested leads are decoded probabilistically. The hourly branch receives
    optional observed discharge. This is intentionally much stronger than a
    one-step daily LSTM and avoids a straw-man comparison with MFGAP-X.
    """

    def __init__(self, config: HydroModelConfig) -> None:
        super().__init__()
        self.config = config
        self.history_lstm = nn.ModuleDict()
        for name, _ in config.frequency_steps:
            extra = 4 if name == "hourly" else 1
            self.history_lstm[name] = nn.LSTM(
                input_size=config.forcing_dim + extra,
                hidden_size=config.d_model,
                num_layers=config.lstm_layers,
                dropout=config.dropout if config.lstm_layers > 1 else 0.0,
                batch_first=True,
            )
        self.static_state = nn.Sequential(
            nn.Linear(config.static_dim, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        self.history_initializer = nn.Sequential(
            nn.Linear(config.static_dim, 2 * config.lstm_layers * config.d_model),
            nn.Tanh(),
        )
        self.history_fusion = nn.Sequential(
            nn.Linear((len(config.frequency_steps) + 1) * config.d_model, 2 * config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.future_lstm = nn.LSTM(
            input_size=config.forcing_dim + 1,
            hidden_size=config.d_model,
            num_layers=config.lstm_layers,
            dropout=config.dropout if config.lstm_layers > 1 else 0.0,
            batch_first=True,
        )
        self.future_initializer = nn.Sequential(
            nn.Linear(config.d_model, 2 * config.lstm_layers * config.d_model),
            nn.Tanh(),
        )
        self.lead_embedding = DurationEmbedding(config.d_model, maximum_hour=max(config.lead_hours))
        self.nwm_adapter = (
            nn.Sequential(nn.Linear(2, config.d_model), nn.GELU(), nn.Linear(config.d_model, config.d_model))
            if config.use_nwm_prior
            else None
        )
        self.decoder = nn.Sequential(
            nn.Linear(3 * config.d_model, 2 * config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
        )
        self.quantile_head = MonotoneQuantileHead(config.d_model, config.quantiles)
        self.register_buffer(
            "lead_hour_tensor", torch.tensor(config.lead_hours, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "lead_index_tensor",
            torch.tensor([lead - 1 for lead in config.lead_hours], dtype=torch.long),
            persistent=False,
        )

    @property
    def median_index(self) -> int:
        return self.config.quantiles.index(0.5)

    def forward(
        self,
        history_by_frequency: Mapping[str, Tensor],
        future_forcing: Tensor,
        static_attributes: Tensor,
        flow_history: Tensor | None,
        flow_mask: Tensor | None,
        gauge_available: Tensor,
        *,
        history_masks: Mapping[str, Tensor] | None = None,
        future_mask: Tensor | None = None,
        nwm_forecast: Tensor | None = None,
    ) -> Tensor:
        expected_names = tuple(name for name, _ in self.config.frequency_steps)
        if set(history_by_frequency) != set(expected_names):
            raise ValueError(f"history keys must be {expected_names}.")
        hourly = history_by_frequency["hourly"]
        if hourly.ndim != 3:
            raise ValueError("frequency histories must have shape [batch, time, feature].")
        batch, hourly_length, _ = hourly.shape
        n_leads = len(self.config.lead_hours)
        future_hours = max(self.config.lead_hours)
        if future_forcing.shape != (batch, future_hours, self.config.forcing_dim):
            raise ValueError("future_forcing has an incompatible shape.")
        if static_attributes.shape != (batch, self.config.static_dim):
            raise ValueError("static_attributes has an incompatible shape.")
        if gauge_available.shape not in {(batch,), (batch, 1)}:
            raise ValueError("gauge_available must have shape [batch] or [batch, 1].")
        if future_mask is None:
            future_mask = torch.isfinite(future_forcing).all(dim=-1)
        if future_mask.shape != (batch, future_hours):
            raise ValueError("future_mask must have shape [batch, max_lead_hour].")

        if flow_history is None:
            flow_history = future_forcing.new_zeros((batch, hourly_length))
        if flow_mask is None:
            flow_mask = torch.zeros_like(flow_history, dtype=torch.bool)
        if flow_history.ndim == 3 and flow_history.shape[-1] == 1:
            flow_history = flow_history[..., 0]
        if flow_history.ndim != 2 or flow_history.shape[0] != batch or flow_mask.shape != flow_history.shape:
            raise ValueError("flow history and mask must have shape [batch, time].")
        if flow_history.shape[1] < hourly_length:
            raise ValueError("flow history must cover the hourly LSTM input.")
        flow_history = flow_history[:, -hourly_length:]
        flow_mask = flow_mask[:, -hourly_length:].bool() & torch.isfinite(flow_history)
        positions = torch.arange(hourly_length, device=flow_history.device)
        last_index = torch.where(flow_mask, positions.unsqueeze(0), -1).amax(dim=1)
        age = hourly_length - 1 - last_index
        effective_gauge = (
            gauge_available.reshape(batch).bool()
            & flow_mask.any(dim=1)
            & (age <= self.config.max_flow_age_hours)
        )
        usable_mask = flow_mask & effective_gauge.unsqueeze(1)
        clean_flow = torch.nan_to_num(flow_history, nan=0.0, posinf=0.0, neginf=0.0)
        flow_values = clean_flow * usable_mask.to(clean_flow.dtype)

        clean_static = torch.nan_to_num(static_attributes, nan=0.0, posinf=0.0, neginf=0.0)
        initial = self.history_initializer(clean_static)
        initial = initial.view(batch, 2, self.config.lstm_layers, self.config.d_model)
        h0 = initial[:, 0].transpose(0, 1).contiguous()
        c0 = initial[:, 1].transpose(0, 1).contiguous()

        masks = history_masks or {}
        history_states: list[Tensor] = []
        for name in expected_names:
            values = history_by_frequency[name]
            if values.ndim != 3 or values.shape[0] != batch or values.shape[-1] != self.config.forcing_dim:
                raise ValueError(f"history_by_frequency[{name!r}] has an incompatible shape.")
            valid = masks.get(name)
            if valid is None:
                valid = torch.isfinite(values).all(dim=-1)
            if valid.shape != values.shape[:2]:
                raise ValueError(f"history mask for {name!r} has an incompatible shape.")
            valid = valid.bool() & torch.isfinite(values).all(dim=-1)
            clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
            clean = clean * valid.to(clean.dtype).unsqueeze(-1)
            pieces = [clean, valid.to(clean.dtype).unsqueeze(-1)]
            if name == "hourly":
                pieces.extend(
                    [
                        flow_values.unsqueeze(-1),
                        usable_mask.to(clean.dtype).unsqueeze(-1),
                        effective_gauge.to(clean.dtype)
                        .view(batch, 1, 1)
                        .expand(-1, values.shape[1], -1),
                    ]
                )
            sequence = torch.cat(pieces, dim=-1)
            _, (hidden, _) = self.history_lstm[name](sequence, (h0, c0))
            history_states.append(hidden[-1])

        static_state = self.static_state(clean_static)
        context = self.history_fusion(torch.cat((*history_states, static_state), dim=-1))

        future_valid = future_mask.bool() & torch.isfinite(future_forcing).all(dim=-1)
        clean_future = torch.nan_to_num(future_forcing, nan=0.0, posinf=0.0, neginf=0.0)
        clean_future = clean_future * future_valid.to(clean_future.dtype).unsqueeze(-1)
        future_sequence = torch.cat(
            (clean_future, future_valid.to(clean_future.dtype).unsqueeze(-1)), dim=-1
        )
        future_initial = self.future_initializer(context)
        future_initial = future_initial.view(
            batch, 2, self.config.lstm_layers, self.config.d_model
        )
        future_h0 = future_initial[:, 0].transpose(0, 1).contiguous()
        future_c0 = future_initial[:, 1].transpose(0, 1).contiguous()
        future_hidden, _ = self.future_lstm(future_sequence, (future_h0, future_c0))
        lead_future_state = future_hidden.index_select(1, self.lead_index_tensor)

        lead_hours = self.lead_hour_tensor.to(dtype=future_forcing.dtype)
        lead_tokens = self.lead_embedding(lead_hours).unsqueeze(0).expand(batch, -1, -1)
        context_tokens = context.unsqueeze(1).expand(-1, n_leads, -1)
        if self.nwm_adapter is not None and nwm_forecast is not None:
            if nwm_forecast.shape != (batch, n_leads):
                raise ValueError("nwm_forecast must have shape [batch, lead].")
            nwm_valid = torch.isfinite(nwm_forecast)
            nwm_features = torch.stack(
                (
                    torch.nan_to_num(nwm_forecast, nan=0.0, posinf=0.0, neginf=0.0),
                    nwm_valid.to(nwm_forecast.dtype),
                ),
                dim=-1,
            )
            context_tokens = context_tokens + self.nwm_adapter(nwm_features)
        decoded = self.decoder(
            torch.cat((context_tokens, lead_tokens, lead_future_state), dim=-1)
        )
        return self.quantile_head(decoded)


def count_trainable_parameters(module: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""

    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
