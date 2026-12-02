"""Losses, calibration, metrics, and gauge dropout for Step 2 models."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable, Mapping
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .step2_model import DEFAULT_QUANTILES, LEAD_HOURS


def lead_group_weights(
    lead_hours: Sequence[int] = LEAD_HOURS,
    boundaries: tuple[int, int] = (24, 120),
) -> Tensor:
    """Give short, medium, and long lead groups equal total loss weight."""

    leads = torch.as_tensor(tuple(lead_hours), dtype=torch.float32)
    groups = torch.where(leads <= boundaries[0], 0, torch.where(leads <= boundaries[1], 1, 2))
    weights = torch.zeros_like(leads)
    present = torch.unique(groups)
    for group in present:
        members = groups == group
        weights[members] = 1.0 / (len(present) * members.sum())
    return weights / weights.sum()


def blended_lead_weights(
    lead_hours: Sequence[int] = LEAD_HOURS,
    *,
    uniform_blend: float = 0.0,
    boundaries: tuple[int, int] = (24, 120),
) -> Tensor:
    """Blend group-balanced and uniform-per-lead loss weights.

    ``uniform_blend=0`` returns the established short/medium/long group
    weighting exactly, while ``uniform_blend=1`` gives every requested lead
    equal weight. Intermediate values form a convex combination whose sum is
    one. Keeping the default at zero preserves existing training behavior.
    """

    if isinstance(uniform_blend, bool):
        raise TypeError("uniform_blend must be a finite number in [0, 1].")
    try:
        blend = float(uniform_blend)
    except (TypeError, ValueError) as error:
        raise TypeError("uniform_blend must be a finite number in [0, 1].") from error
    if not np.isfinite(blend) or not 0.0 <= blend <= 1.0:
        raise ValueError("uniform_blend must be a finite number in [0, 1].")

    grouped = lead_group_weights(lead_hours, boundaries)
    if blend == 0.0:
        return grouped
    uniform = torch.full_like(grouped, 1.0 / grouped.numel())
    if blend == 1.0:
        return uniform
    return (1.0 - blend) * grouped + blend * uniform


def basin_normalized_median_mse(
    prediction: Tensor,
    target: Tensor,
    basin_target_std: Tensor,
    *,
    target_mask: Tensor | None = None,
) -> Tensor:
    """Return an NSE*-style squared error for the median forecast.

    The calculation matches the MF-LSTM convention: prediction errors are in
    the globally standardized target space and are divided by each basin's
    unstandardized training-period target standard deviation plus ``0.1``.
    """

    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")
    if prediction.ndim != 2:
        raise ValueError("prediction and target must have shape [batch, lead].")
    if target_mask is not None and target_mask.shape != target.shape:
        raise ValueError("target_mask must match target shape.")
    if not isinstance(basin_target_std, Tensor):
        raise TypeError("basin_target_std must be a torch.Tensor.")
    if basin_target_std.shape not in {(prediction.shape[0],), (prediction.shape[0], 1)}:
        raise ValueError("basin_target_std must have shape [batch] or [batch, 1].")

    basin_std = basin_target_std.to(
        dtype=prediction.dtype,
        device=prediction.device,
    ).reshape(-1, 1)
    if torch.any(~torch.isfinite(basin_std)) or torch.any(basin_std < 0):
        raise ValueError("basin_target_std must be finite and non-negative.")
    valid = torch.isfinite(prediction) & torch.isfinite(target)
    if target_mask is not None:
        valid &= target_mask.bool()
    if not valid.any():
        raise ValueError("the batch contains no finite median targets.")

    expanded_std = torch.broadcast_to(basin_std, prediction.shape)
    normalized_error = (
        prediction[valid] - target[valid]
    ) / (expanded_std[valid] + 0.1)
    return normalized_error.square().mean()


def pinball_loss(
    prediction: Tensor,
    target: Tensor,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    *,
    target_mask: Tensor | None = None,
    lead_weights: Tensor | None = None,
) -> Tensor:
    """Masked, horizon-balanced quantile loss."""

    if prediction.ndim != 3 or target.shape != prediction.shape[:2]:
        raise ValueError("prediction must be [batch, lead, quantile] and target [batch, lead].")
    q = torch.as_tensor(tuple(quantiles), dtype=prediction.dtype, device=prediction.device)
    if prediction.shape[-1] != len(q):
        raise ValueError("prediction quantile dimension does not match quantiles.")
    valid = torch.isfinite(target)
    if target_mask is not None:
        if target_mask.shape != target.shape:
            raise ValueError("target_mask must match target shape.")
        valid &= target_mask.bool()
    clean_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    error = clean_target.unsqueeze(-1) - prediction
    loss = torch.maximum(q * error, (q - 1.0) * error)
    if lead_weights is None:
        schedule = LEAD_HOURS if prediction.shape[1] == len(LEAD_HOURS) else range(1, prediction.shape[1] + 1)
        lead_weights = lead_group_weights(schedule)
    lead_weights = lead_weights.to(dtype=prediction.dtype, device=prediction.device)
    if lead_weights.shape != (prediction.shape[1],):
        raise ValueError("lead_weights must have one value per forecast lead.")
    weights = valid.to(prediction.dtype) * lead_weights.unsqueeze(0)
    denominator = weights.sum().clamp_min(torch.finfo(prediction.dtype).eps)
    return (loss.mean(dim=-1) * weights).sum() / denominator


class HydroForecastLoss(nn.Module):
    """Quantile objective with a small robust median-forecast auxiliary term."""

    def __init__(
        self,
        quantiles: Sequence[float] = DEFAULT_QUANTILES,
        lead_hours: Sequence[int] = LEAD_HOURS,
        median_weight: float = 0.10,
        uniform_lead_weight_blend: float = 0.0,
        basin_normalized_mse_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.quantiles = tuple(float(value) for value in quantiles)
        self.median_index = self.quantiles.index(0.5)
        self.median_weight = float(median_weight)
        configured_lead_weights = blended_lead_weights(
            lead_hours,
            uniform_blend=uniform_lead_weight_blend,
        )
        self.uniform_lead_weight_blend = float(uniform_lead_weight_blend)
        self.basin_normalized_mse_weight = float(basin_normalized_mse_weight)
        for name, value in (
            ("median_weight", self.median_weight),
            ("basin_normalized_mse_weight", self.basin_normalized_mse_weight),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative.")
        self.register_buffer(
            "lead_weights",
            configured_lead_weights,
        )

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        target_mask: Tensor | None = None,
        basin_target_std: Tensor | None = None,
    ) -> Tensor:
        quantile = pinball_loss(
            prediction,
            target,
            self.quantiles,
            target_mask=target_mask,
            lead_weights=self.lead_weights,
        )
        valid = torch.isfinite(target)
        if target_mask is not None:
            valid &= target_mask.bool()
        clean_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        median_error = F.smooth_l1_loss(
            prediction[..., self.median_index], clean_target, reduction="none"
        )
        weights = valid.to(prediction.dtype) * self.lead_weights.unsqueeze(0)
        denominator = weights.sum().clamp_min(torch.finfo(prediction.dtype).eps)
        median = (median_error * weights).sum() / denominator
        total = quantile + self.median_weight * median
        if self.basin_normalized_mse_weight == 0.0:
            return total
        if basin_target_std is None:
            raise KeyError(
                "basin_target_std is required when "
                "basin_normalized_mse_weight is positive."
            )
        basin_normalized = basin_normalized_median_mse(
            prediction[..., self.median_index],
            target,
            basin_target_std,
            target_mask=target_mask,
        )
        return total + self.basin_normalized_mse_weight * basin_normalized


def apply_gauge_dropout(
    gauge_available: Tensor,
    probability: float,
    *,
    training: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Randomly hide the entire observed-flow branch for selected examples."""

    if not 0 <= probability <= 1:
        raise ValueError("probability must be in [0, 1].")
    available = gauge_available.bool()
    if not training or probability == 0:
        return available
    keep = torch.rand(available.shape, device=available.device, generator=generator) >= probability
    return available & keep


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    return value


def run_epoch(
    model: nn.Module,
    batches: Iterable[Mapping[str, Any]],
    loss_function: nn.Module,
    *,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    gauge_dropout_probability: float = 0.5,
    gradient_clip_norm: float = 1.0,
) -> float:
    """Run one memory-efficient training or validation epoch.

    A batch must contain the model arguments plus ``target`` and optionally
    ``target_mask``. Gauge dropout is applied only in training. Keeping this
    loop in ``src`` lets the notebook focus on experiment configuration.
    """

    training = optimizer is not None
    model.train(training)
    device = torch.device(device)
    loss_total = 0.0
    batch_count = 0
    model_keys = {
        "history_by_frequency",
        "future_forcing",
        "static_attributes",
        "flow_history",
        "flow_mask",
        "gauge_available",
        "history_masks",
        "future_mask",
        "nwm_forecast",
    }
    for raw_batch in batches:
        batch = _move_to_device(raw_batch, device)
        arguments = {key: batch[key] for key in model_keys if key in batch}
        arguments["gauge_available"] = apply_gauge_dropout(
            arguments["gauge_available"],
            gauge_dropout_probability,
            training=training,
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(**arguments)
            loss = loss_function(prediction, batch["target"], batch.get("target_mask"))
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss encountered.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        loss_total += float(loss.detach())
        batch_count += 1
    if batch_count == 0:
        raise ValueError("batches is empty.")
    return loss_total / batch_count


def preferred_device() -> torch.device:
    """Select CUDA, Apple MPS, or CPU in that order."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def approximate_crps(
    prediction: Tensor,
    target: Tensor,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> Tensor:
    """Approximate CRPS via numerical integration of the quantile score."""

    q = torch.as_tensor(tuple(quantiles), dtype=prediction.dtype, device=prediction.device)
    error = target.unsqueeze(-1) - prediction
    score = torch.maximum(q * error, (q - 1.0) * error)
    return 2.0 * torch.trapezoid(score, q, dim=-1)


def interval_diagnostics(
    lower: Tensor,
    upper: Tensor,
    target: Tensor,
    *,
    nominal_coverage: float,
) -> dict[str, float]:
    """Return empirical coverage, mean width, and interval score."""

    valid = torch.isfinite(target) & torch.isfinite(lower) & torch.isfinite(upper)
    if not valid.any():
        return {"coverage": float("nan"), "mean_width": float("nan"), "interval_score": float("nan")}
    lower = lower[valid]
    upper = upper[valid]
    target = target[valid]
    alpha = 1.0 - nominal_coverage
    width = upper - lower
    penalty = (2.0 / alpha) * ((lower - target).clamp_min(0) + (target - upper).clamp_min(0))
    return {
        "coverage": ((target >= lower) & (target <= upper)).float().mean().item(),
        "mean_width": width.mean().item(),
        "interval_score": (width + penalty).mean().item(),
    }


@dataclass
class ConformalIntervalCalibrator:
    """Split-conformal, horizon-specific correction for one central interval."""

    lower_index: int
    upper_index: int
    alpha: float
    corrections: Tensor | None = None

    @classmethod
    def from_quantiles(
        cls,
        quantiles: Sequence[float],
        *,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.95,
    ) -> "ConformalIntervalCalibrator":
        values = tuple(float(value) for value in quantiles)
        if lower_quantile not in values or upper_quantile not in values:
            raise ValueError("requested interval endpoints are absent from quantiles.")
        alpha = 1.0 - (upper_quantile - lower_quantile)
        return cls(values.index(lower_quantile), values.index(upper_quantile), alpha)

    def fit(self, prediction: Tensor, target: Tensor) -> "ConformalIntervalCalibrator":
        if prediction.ndim != 3 or target.shape != prediction.shape[:2]:
            raise ValueError("prediction and target shapes are incompatible.")
        lower = prediction[..., self.lower_index]
        upper = prediction[..., self.upper_index]
        scores = torch.maximum(lower - target, target - upper).clamp_min(0)
        values: list[Tensor] = []
        for lead in range(scores.shape[1]):
            sample = scores[:, lead]
            sample = sample[torch.isfinite(sample)]
            if len(sample) == 0:
                values.append(torch.tensor(float("nan"), device=scores.device, dtype=scores.dtype))
                continue
            probability = min(1.0, np.ceil((len(sample) + 1) * (1.0 - self.alpha)) / len(sample))
            values.append(torch.quantile(sample, probability, interpolation="higher"))
        self.corrections = torch.stack(values)
        return self

    def predict_interval(self, prediction: Tensor) -> tuple[Tensor, Tensor]:
        if self.corrections is None:
            raise RuntimeError("fit must be called before predict_interval.")
        correction = self.corrections.to(device=prediction.device, dtype=prediction.dtype)
        if correction.shape != (prediction.shape[1],):
            raise ValueError("calibration horizons do not match prediction horizons.")
        return (
            prediction[..., self.lower_index] - correction.unsqueeze(0),
            prediction[..., self.upper_index] + correction.unsqueeze(0),
        )


def deterministic_metrics(observed: np.ndarray, simulated: np.ndarray) -> dict[str, float]:
    """Compute deterministic metrics on the common finite support."""

    observed = np.asarray(observed, dtype=np.float64)
    simulated = np.asarray(simulated, dtype=np.float64)
    valid = np.isfinite(observed) & np.isfinite(simulated)
    observed, simulated = observed[valid], simulated[valid]
    if len(observed) < 2:
        return {"n": float(len(observed)), "nse": np.nan, "kge": np.nan, "rmse": np.nan, "mae": np.nan}
    error = simulated - observed
    denominator = np.sum((observed - observed.mean()) ** 2)
    nse = 1.0 - np.sum(error**2) / denominator if denominator > 0 else np.nan
    obs_std, sim_std = observed.std(ddof=1), simulated.std(ddof=1)
    if obs_std > 0 and observed.mean() != 0:
        correlation = np.corrcoef(observed, simulated)[0, 1]
        alpha = sim_std / obs_std
        beta = simulated.mean() / observed.mean()
        kge = 1.0 - np.sqrt((correlation - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    else:
        kge = np.nan
    return {
        "n": float(len(observed)),
        "nse": float(nse),
        "kge": float(kge),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
    }
