"""HESS (2025) multi-frequency LSTM baselines for Step 2.

The ungauged model in this module follows the MF-LSTM architecture used by
Acuna Espinoza et al. (2025): 351 daily forcing tokens followed by 336 hourly
forcing tokens, a binary frequency flag, static attributes repeated at every
time step, one shared LSTM layer with 128 hidden units, and a 40 % dropout
layer immediately before the output projection.  Its default deterministic
head returns the final 24 one-step simulations used during paper training.

``GaugedMFLSTM`` is a deliberately separate model and set of weights.  It is a
forecasting adaptation rather than an architecture reported in the paper.  It
adds observed discharge and an availability mask to the recent-hourly input,
then continues the *same* recurrent state through the future forcing sequence.
No future-discharge argument exists, which makes accidental target leakage at
forecast time harder.

Inputs are expected to have been standardized using training-period statistics.
The module does not impute non-finite meteorological or static inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import torch
from torch import Tensor, nn
import torch.nn.functional as F


FORECAST_LEAD_HOURS: Final[tuple[int, ...]] = tuple(
    list(range(1, 25))
    + [30, 36, 42]
    + list(range(48, 121, 12))
    + list(range(144, 241, 24))
)
"""The 39 unique requested leads from +1 h through +240 h."""

HESS_PAPER_LR_MILESTONES: Final[dict[int, float]] = {
    1: 5.0e-4,
    10: 1.0e-4,
    25: 1.0e-5,
}
"""Learning-rate dictionary in the official HESS reproduction notebook."""


def hess_paper_learning_rate(epoch: int) -> float:
    """Return the learning rate actually used *during* a one-indexed epoch.

    The official loop initializes Adam at the epoch-1 value and updates the
    optimizer at the end of each epoch.  Consequently, epochs 1--10 use
    ``5e-4``, epochs 11--25 use ``1e-4``, and epochs 26 onward use ``1e-5``.
    This one-epoch offset is intentional and reproduces the released code.
    """

    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive, one-indexed integer.")
    if epoch <= 10:
        return HESS_PAPER_LR_MILESTONES[1]
    if epoch <= 25:
        return HESS_PAPER_LR_MILESTONES[10]
    return HESS_PAPER_LR_MILESTONES[25]


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class HESSMFLSTMConfig:
    """Configuration for the two independently trained MF-LSTM baselines.

    Defaults reproduce the recurrent architecture and sequence layout from the
    official HESS (2025) hourly CAMELS-US experiment while using this project's
    expanded 33-attribute profile. Set ``static_dim=26`` with the explicit
    paper attribute profile for an exact input-dimension reproduction.
    ``quantiles=()`` retains its deterministic linear output. Supplying
    strictly increasing probabilities enables a monotone quantile head while
    preserving the recurrent backbone.

    ``dynamic_embedding_dim`` is used only by the gauged adaptation.  That
    model needs linear segment embeddings because its daily input omits the two
    discharge channels present in its hourly history.
    """

    forcing_dim: int = 11
    static_dim: int = 33
    daily_steps: int = 351
    hourly_steps: int = 336
    future_steps: int = 240
    hidden_size: int = 128
    output_dropout: float = 0.40
    train_outputs: int = 24
    num_layers: int = 1
    forget_gate_bias: float = 3.0
    dynamic_embedding_dim: int = 10
    lead_hours: tuple[int, ...] = FORECAST_LEAD_HOURS
    quantiles: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "forcing_dim",
            "static_dim",
            "daily_steps",
            "hourly_steps",
            "future_steps",
            "hidden_size",
            "train_outputs",
            "num_layers",
            "dynamic_embedding_dim",
        ):
            _positive_integer(name, getattr(self, name))

        if self.num_layers != 1:
            raise ValueError("The HESS baseline uses exactly one shared LSTM layer.")
        if self.train_outputs > self.hourly_steps:
            raise ValueError("train_outputs cannot exceed hourly_steps.")
        if not 0.0 <= self.output_dropout < 1.0:
            raise ValueError("output_dropout must be in [0, 1).")
        if not math.isfinite(self.forget_gate_bias):
            raise ValueError("forget_gate_bias must be finite.")

        lead_hours = tuple(self.lead_hours)
        quantiles = tuple(float(value) for value in self.quantiles)
        object.__setattr__(self, "lead_hours", lead_hours)
        object.__setattr__(self, "quantiles", quantiles)

        if (
            not lead_hours
            or any(isinstance(lead, bool) or not isinstance(lead, int) for lead in lead_hours)
            or any(lead <= 0 for lead in lead_hours)
            or tuple(sorted(set(lead_hours))) != lead_hours
        ):
            raise ValueError("lead_hours must be positive, unique, and strictly increasing.")
        if lead_hours[-1] > self.future_steps:
            raise ValueError("future_steps must cover the largest requested lead hour.")
        if (
            any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in quantiles)
            or tuple(sorted(set(quantiles))) != quantiles
        ):
            raise ValueError("quantiles must be empty or strictly increasing values in (0, 1).")

    @property
    def probabilistic(self) -> bool:
        """Whether the output head returns ordered conditional quantiles."""

        return bool(self.quantiles)


def _validate_float_tensor(name: str, value: Tensor, expected_shape: tuple[int, ...]) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if tuple(value.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}; got {tuple(value.shape)}.")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype.")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values.")


def _validate_compatible(values: tuple[tuple[str, Tensor], ...]) -> None:
    reference_name, reference = values[0]
    for name, value in values[1:]:
        if value.device != reference.device:
            raise ValueError(f"{name} and {reference_name} must be on the same device.")
        if value.dtype != reference.dtype:
            raise ValueError(f"{name} and {reference_name} must use the same dtype.")


def _format_output(raw: Tensor, quantiles: tuple[float, ...]) -> Tensor:
    """Format a linear head as a point output or non-crossing quantiles."""

    if not quantiles:
        return raw.squeeze(-1)
    if len(quantiles) == 1:
        return raw
    increments = F.softplus(raw[..., 1:])
    return torch.cat((raw[..., :1], raw[..., :1] + torch.cumsum(increments, dim=-1)), dim=-1)


class _SharedMFLSTM(nn.Module):
    """Common one-layer recurrent core and output head."""

    config: HESSMFLSTMConfig

    def _initialize_recurrent_core(self, input_size: int) -> None:
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=self.config.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(self.config.output_dropout)
        output_size = len(self.config.quantiles) if self.config.quantiles else 1
        self.linear = nn.Linear(self.config.hidden_size, output_size)
        with torch.no_grad():
            start = self.config.hidden_size
            stop = 2 * self.config.hidden_size
            self.lstm.bias_hh_l0[start:stop].fill_(self.config.forget_gate_bias)

    def _recur(self, sequence: Tensor) -> Tensor:
        batch_size = sequence.shape[0]
        h0 = sequence.new_zeros((1, batch_size, self.config.hidden_size))
        c0 = sequence.new_zeros((1, batch_size, self.config.hidden_size))
        hidden, _ = self.lstm(sequence, (h0, c0))
        return hidden

    def _project_output(self, hidden: Tensor) -> Tensor:
        return _format_output(self.linear(self.dropout(hidden)), self.config.quantiles)


class UngaugedMFLSTM(_SharedMFLSTM):
    """Paper-faithful MF-LSTM without observed discharge as an input.

    This baseline is trained independently of :class:`GaugedMFLSTM`.  Each of
    its last 24 outputs is a causal one-step simulation paired with the
    observed forcing at that valid hour; they are not 24 forecast horizons.
    Under the default deterministic configuration the result has shape
    ``[batch, 24]``.  With configured quantiles it has shape
    ``[batch, 24, n_quantiles]``.
    """

    def __init__(self, config: HESSMFLSTMConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, HESSMFLSTMConfig):
            raise TypeError("config must be an HESSMFLSTMConfig instance.")
        self.config = config or HESSMFLSTMConfig()
        # Same dynamic inputs at both frequencies: the released HESS model did
        # not use frequency-specific linear embeddings in this configuration.
        input_size = self.config.forcing_dim + 1 + self.config.static_dim
        self._initialize_recurrent_core(input_size)

    def forward(
        self,
        daily_forcing: Tensor,
        hourly_forcing: Tensor,
        static_attributes: Tensor,
    ) -> Tensor:
        """Simulate the final ``train_outputs`` hourly targets.

        ``daily_forcing`` and ``hourly_forcing`` must be chronological and
        standardized.  A zero/one frequency flag is appended internally.
        Observed discharge is intentionally absent from this API.
        """

        if not isinstance(daily_forcing, Tensor) or daily_forcing.ndim != 3:
            raise ValueError("daily_forcing must have shape [batch, daily_steps, forcing_dim].")
        batch_size = daily_forcing.shape[0]
        expected_daily = (
            batch_size,
            self.config.daily_steps,
            self.config.forcing_dim,
        )
        expected_hourly = (
            batch_size,
            self.config.hourly_steps,
            self.config.forcing_dim,
        )
        expected_static = (batch_size, self.config.static_dim)
        _validate_float_tensor("daily_forcing", daily_forcing, expected_daily)
        _validate_float_tensor("hourly_forcing", hourly_forcing, expected_hourly)
        _validate_float_tensor("static_attributes", static_attributes, expected_static)
        _validate_compatible(
            (
                ("daily_forcing", daily_forcing),
                ("hourly_forcing", hourly_forcing),
                ("static_attributes", static_attributes),
            )
        )

        daily_dynamic = torch.cat(
            (daily_forcing, daily_forcing.new_zeros((batch_size, self.config.daily_steps, 1))),
            dim=-1,
        )
        hourly_dynamic = torch.cat(
            (hourly_forcing, hourly_forcing.new_ones((batch_size, self.config.hourly_steps, 1))),
            dim=-1,
        )
        dynamic = torch.cat((daily_dynamic, hourly_dynamic), dim=1)
        repeated_static = static_attributes.unsqueeze(1).expand(-1, dynamic.shape[1], -1)
        sequence = torch.cat((dynamic, repeated_static), dim=-1)
        hidden = self._recur(sequence)
        hidden = hidden[:, -self.config.train_outputs :, :]
        return self._project_output(hidden)


class GaugedMFLSTM(_SharedMFLSTM):
    """Gauged, multi-lead adaptation of the paper's shared MF-LSTM.

    Recent observed discharge is supplied only for the 336-hour historical
    segment.  The future segment is constructed internally with discharge and
    availability channels fixed to zero, and no future-flow parameter is
    accepted.  Three linear segment embeddings reconcile the unequal dynamic
    feature sets before a single chronological LSTM pass.  Default output is
    ``[batch, 39]``; a probabilistic configuration returns
    ``[batch, 39, n_quantiles]``.
    """

    def __init__(self, config: HESSMFLSTMConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, HESSMFLSTMConfig):
            raise TypeError("config must be an HESSMFLSTMConfig instance.")
        self.config = config or HESSMFLSTMConfig()
        embedding_dim = self.config.dynamic_embedding_dim
        self.segment_embeddings = nn.ModuleDict(
            {
                "daily": nn.Linear(self.config.forcing_dim + 1, embedding_dim),
                "hourly_history": nn.Linear(self.config.forcing_dim + 3, embedding_dim),
                "hourly_future": nn.Linear(self.config.forcing_dim + 3, embedding_dim),
            }
        )
        self._initialize_recurrent_core(embedding_dim + self.config.static_dim)
        self.register_buffer(
            "lead_indices",
            torch.tensor([lead - 1 for lead in self.config.lead_hours], dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        daily_forcing: Tensor,
        hourly_forcing: Tensor,
        static_attributes: Tensor,
        flow_history: Tensor,
        flow_mask: Tensor,
        future_forcing: Tensor,
    ) -> Tensor:
        """Forecast requested leads using flow observed only through issue time."""

        if not isinstance(daily_forcing, Tensor) or daily_forcing.ndim != 3:
            raise ValueError("daily_forcing must have shape [batch, daily_steps, forcing_dim].")
        batch_size = daily_forcing.shape[0]
        expected_daily = (
            batch_size,
            self.config.daily_steps,
            self.config.forcing_dim,
        )
        expected_hourly = (
            batch_size,
            self.config.hourly_steps,
            self.config.forcing_dim,
        )
        expected_future = (
            batch_size,
            self.config.future_steps,
            self.config.forcing_dim,
        )
        expected_static = (batch_size, self.config.static_dim)
        expected_flow = (batch_size, self.config.hourly_steps)
        _validate_float_tensor("daily_forcing", daily_forcing, expected_daily)
        _validate_float_tensor("hourly_forcing", hourly_forcing, expected_hourly)
        _validate_float_tensor("static_attributes", static_attributes, expected_static)
        _validate_float_tensor("future_forcing", future_forcing, expected_future)
        if not isinstance(flow_history, Tensor):
            raise TypeError("flow_history must be a torch.Tensor.")
        if tuple(flow_history.shape) != expected_flow or not flow_history.is_floating_point():
            raise ValueError(f"flow_history must be floating point with shape {expected_flow}.")
        if not isinstance(flow_mask, Tensor):
            raise TypeError("flow_mask must be a torch.Tensor.")
        if tuple(flow_mask.shape) != expected_flow:
            raise ValueError(f"flow_mask must have shape {expected_flow}.")
        if flow_mask.dtype != torch.bool:
            raise TypeError("flow_mask must have dtype torch.bool.")
        if flow_mask.device != flow_history.device:
            raise ValueError("flow_history and flow_mask must be on the same device.")
        if torch.any(flow_mask & ~torch.isfinite(flow_history)):
            raise ValueError("flow_history contains a non-finite value marked as observed.")
        _validate_compatible(
            (
                ("daily_forcing", daily_forcing),
                ("hourly_forcing", hourly_forcing),
                ("static_attributes", static_attributes),
                ("flow_history", flow_history),
                ("future_forcing", future_forcing),
            )
        )

        daily_raw = torch.cat(
            (daily_forcing, daily_forcing.new_zeros((batch_size, self.config.daily_steps, 1))),
            dim=-1,
        )

        flow_mask_float = flow_mask.to(dtype=flow_history.dtype)
        clean_flow = torch.nan_to_num(flow_history, nan=0.0, posinf=0.0, neginf=0.0)
        clean_flow = clean_flow * flow_mask_float
        hourly_raw = torch.cat(
            (
                hourly_forcing,
                clean_flow.unsqueeze(-1),
                flow_mask_float.unsqueeze(-1),
                hourly_forcing.new_ones((batch_size, self.config.hourly_steps, 1)),
            ),
            dim=-1,
        )

        future_zeros = future_forcing.new_zeros((batch_size, self.config.future_steps, 2))
        future_raw = torch.cat(
            (
                future_forcing,
                future_zeros,
                future_forcing.new_ones((batch_size, self.config.future_steps, 1)),
            ),
            dim=-1,
        )

        dynamic = torch.cat(
            (
                self.segment_embeddings["daily"](daily_raw),
                self.segment_embeddings["hourly_history"](hourly_raw),
                self.segment_embeddings["hourly_future"](future_raw),
            ),
            dim=1,
        )
        repeated_static = static_attributes.unsqueeze(1).expand(-1, dynamic.shape[1], -1)
        sequence = torch.cat((dynamic, repeated_static), dim=-1)
        hidden = self._recur(sequence)

        future_start = self.config.daily_steps + self.config.hourly_steps
        future_hidden = hidden[:, future_start:, :]
        requested_hidden = future_hidden.index_select(1, self.lead_indices)
        return self._project_output(requested_hidden)


__all__ = [
    "FORECAST_LEAD_HOURS",
    "HESS_PAPER_LR_MILESTONES",
    "HESSMFLSTMConfig",
    "GaugedMFLSTM",
    "UngaugedMFLSTM",
    "hess_paper_learning_rate",
]
