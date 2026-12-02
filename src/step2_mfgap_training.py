"""Training utilities for separate gauged and ungauged MFGAP-X models.

The two experiments deliberately use independent weights.  Gauge availability
is fixed for an entire fit rather than randomly dropped within batches: the
gauged model always receives its causal discharge history, while the ungauged
model receives zero discharge values and a false mask.  This makes comparison
with the two separately trained HESS-style LSTMs unambiguous.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
import inspect
import os
from pathlib import Path
import random
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .step2_model import HydroModelConfig, MFGAPX
from .step2_training import HydroForecastLoss


GaugeMode = Literal["gauged", "ungauged"]

_MODEL_INPUTS = (
    "history_by_frequency",
    "future_forcing",
    "static_attributes",
    "flow_history",
    "flow_mask",
    "gauge_available",
    "history_masks",
    "future_mask",
    "nwm_forecast",
)


@dataclass(frozen=True, slots=True)
class MFGAPTrainingConfig:
    """Optimization settings for one independently trained MFGAP-X member.

    The default epoch count, learning-rate schedule, validation cadence, and
    gradient clipping match the active LSTM development experiment.  A sample
    cap can be used for basin-balanced development runs without changing the
    batch factory's complete endpoint index.
    """

    epochs: int = 30
    train_batch_size: int = 256
    evaluation_batch_size: int = 256
    gradient_clip_norm: float = 1.0
    validation_every: int = 4
    samples_per_epoch: int | None = None
    seed: int = 110
    weight_decay: float = 0.0
    median_loss_weight: float = 0.10
    uniform_lead_weight_blend: float = 0.0
    basin_normalized_mse_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if self.train_batch_size <= 0 or self.evaluation_batch_size <= 0:
            raise ValueError("batch sizes must be positive.")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive.")
        if self.validation_every <= 0:
            raise ValueError("validation_every must be positive.")
        if self.samples_per_epoch is not None and self.samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive or None.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not np.isfinite(self.median_loss_weight) or self.median_loss_weight < 0:
            raise ValueError("median_loss_weight must be finite and non-negative.")
        if (
            not np.isfinite(self.uniform_lead_weight_blend)
            or not 0.0 <= self.uniform_lead_weight_blend <= 1.0
        ):
            raise ValueError("uniform_lead_weight_blend must be finite and in [0, 1].")
        if (
            not np.isfinite(self.basin_normalized_mse_weight)
            or self.basin_normalized_mse_weight < 0
        ):
            raise ValueError(
                "basin_normalized_mse_weight must be finite and non-negative."
            )


@dataclass(frozen=True, slots=True)
class MFGAPFitResult:
    """A fitted model together with its auditable training artifacts."""

    model: MFGAPX
    history: pd.DataFrame
    output_directory: Path

    @property
    def best_checkpoint(self) -> Path:
        return self.output_directory / "best.pt"

    @property
    def last_checkpoint(self) -> Path:
        return self.output_directory / "last.pt"


def mfgap_learning_rate(epoch: int) -> float:
    """Return the shared 30-epoch development learning-rate schedule."""

    if epoch <= 0:
        raise ValueError("epoch must be 1-indexed and positive.")
    if epoch <= 10:
        return 5e-4
    if epoch <= 25:
        return 1e-4
    return 1e-5


def set_mfgap_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before constructing the model."""

    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    return value


def prepare_mfgap_inputs(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    gauge_mode: GaugeMode,
    device: torch.device | str,
) -> dict[str, Any]:
    """Select model inputs and impose one gauge condition for the whole fit.

    In ungauged mode, both the streamflow values and mask are overwritten.  A
    malformed or accidentally gauged batch therefore cannot leak observations
    through the flow encoder.  No stochastic gauge dropout is used.
    """

    if gauge_mode not in ("gauged", "ungauged"):
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    if "target" not in batch:
        raise KeyError("batch is missing 'target'.")
    target = batch["target"]
    if not isinstance(target, Tensor) or target.ndim < 1:
        raise TypeError("batch target must be a tensor with a batch dimension.")
    batch_size = int(target.shape[0])
    accepted = set(inspect.signature(model.forward).parameters)
    arguments = {
        key: _move_to_device(batch[key], torch.device(device))
        for key in _MODEL_INPUTS
        if key in batch and key in accepted
    }
    required = {
        "history_by_frequency",
        "future_forcing",
        "static_attributes",
        "flow_history",
        "flow_mask",
        "gauge_available",
    }.intersection(accepted)
    missing = sorted(required.difference(arguments))
    if missing:
        raise KeyError(f"batch is missing model inputs: {missing}")

    reference = arguments.get("future_forcing")
    if not isinstance(reference, Tensor) or reference.shape[0] != batch_size:
        raise ValueError("future_forcing must be a tensor with the target batch size.")
    if "gauge_available" in accepted:
        arguments["gauge_available"] = torch.full(
            (batch_size,),
            gauge_mode == "gauged",
            dtype=torch.bool,
            device=reference.device,
        )
    if gauge_mode == "ungauged":
        flow = arguments.get("flow_history")
        mask = arguments.get("flow_mask")
        if isinstance(flow, Tensor):
            arguments["flow_history"] = torch.zeros_like(flow)
        if isinstance(mask, Tensor):
            arguments["flow_mask"] = torch.zeros_like(mask, dtype=torch.bool)
    return arguments


def _validate_factory_mode(factory: Any, gauge_mode: GaugeMode) -> None:
    mode = getattr(factory, "mode", gauge_mode)
    if mode != gauge_mode:
        raise ValueError(
            f"batch factory mode {mode!r} does not match gauge_mode {gauge_mode!r}."
        )


def run_mfgap_epoch(
    model: nn.Module,
    batches: Iterable[Mapping[str, Any]],
    loss_function: nn.Module,
    *,
    gauge_mode: GaugeMode,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip_norm: float = 1.0,
    maximum_samples: int | None = None,
) -> tuple[float, int]:
    """Run one direct 39-lead MFGAP-X training or validation epoch."""

    if gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive.")
    if maximum_samples is not None and maximum_samples <= 0:
        raise ValueError("maximum_samples must be positive or None.")
    training = optimizer is not None
    model.train(training)
    device = torch.device(device)
    weighted_loss = 0.0
    examples = 0
    for raw_batch in batches:
        if "target" not in raw_batch:
            raise KeyError("each batch requires target.")
        target = _move_to_device(raw_batch["target"], device)
        target_mask = _move_to_device(raw_batch.get("target_mask"), device)
        basin_target_std = _move_to_device(
            raw_batch.get("basin_target_std"), device
        )
        if not isinstance(target, Tensor) or target.ndim != 2:
            raise ValueError("target must have shape [batch, lead].")
        if target_mask is not None:
            if not isinstance(target_mask, Tensor) or target_mask.shape != target.shape:
                raise ValueError("target_mask must match target shape.")
            valid = target_mask.bool() & torch.isfinite(target)
        else:
            valid = torch.isfinite(target)
        if not valid.any():
            raise ValueError("a batch contains no finite target values.")
        arguments = prepare_mfgap_inputs(
            model, raw_batch, gauge_mode=gauge_mode, device=device
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(**arguments)
            loss = loss_function(
                prediction,
                target,
                target_mask,
                basin_target_std=basin_target_std,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite MFGAP-X loss encountered.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        batch_size = int(target.shape[0])
        weighted_loss += float(loss.detach()) * batch_size
        examples += batch_size
        if maximum_samples is not None and examples >= maximum_samples:
            break
    if examples == 0:
        raise ValueError("batches is empty.")
    return weighted_loss / examples, examples


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def _atomic_history_save(history: list[dict[str, float | int]], destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    pd.DataFrame(history).to_csv(temporary, index=False)
    os.replace(temporary, destination)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(checkpoint: Mapping[str, Any]) -> None:
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.random.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])


def _validate_resume_objective_config(
    checkpoint: Mapping[str, Any],
    requested: MFGAPTrainingConfig,
) -> None:
    """Reject a resumed fit whose loss objective differs from its checkpoint.

    Checkpoints created before the optional objective fields existed remain
    compatible with their zero-valued defaults.
    """

    recorded = checkpoint.get("training_config")
    if not isinstance(recorded, Mapping):
        return
    defaults = MFGAPTrainingConfig()
    objective_fields = (
        "median_loss_weight",
        "uniform_lead_weight_blend",
        "basin_normalized_mse_weight",
    )
    mismatches: list[str] = []
    for name in objective_fields:
        recorded_value = float(recorded.get(name, getattr(defaults, name)))
        requested_value = float(getattr(requested, name))
        if recorded_value != requested_value:
            mismatches.append(
                f"{name}={recorded_value:g} (checkpoint) versus "
                f"{requested_value:g} (requested)"
            )
    if mismatches:
        raise ValueError(
            "checkpoint training objective does not match training_config: "
            + "; ".join(mismatches)
        )


def _checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    gauge_mode: GaugeMode,
    model_config: HydroModelConfig,
    training_config: MFGAPTrainingConfig,
    best_validation_loss: float,
    validation_loss: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_class": type(model).__name__,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "gauge_mode": gauge_mode,
        "epoch": epoch,
        "best_validation_loss": best_validation_loss,
        **_rng_state(),
    }
    if validation_loss is not None:
        payload["validation_loss"] = validation_loss
    return payload


def fit_mfgapx(
    model_config: HydroModelConfig,
    train_batches: Callable[[int], Iterable[Mapping[str, Any]]],
    validation_batches: Callable[[], Iterable[Mapping[str, Any]]],
    *,
    gauge_mode: GaugeMode,
    output_directory: str | Path,
    device: torch.device | str,
    training_config: MFGAPTrainingConfig = MFGAPTrainingConfig(),
    resume: bool = False,
    verbose: bool = False,
) -> MFGAPFitResult:
    """Construct and fit one MFGAP-X model with atomic last/best checkpoints.

    Construction occurs only after seeding.  Calling this function separately
    for gauged and ungauged jobs therefore creates independent reproducible
    initializations and never shares trained weights between conditions.
    """

    if gauge_mode not in ("gauged", "ungauged"):
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    _validate_factory_mode(train_batches, gauge_mode)
    _validate_factory_mode(validation_batches, gauge_mode)
    set_mfgap_seed(training_config.seed)
    model = MFGAPX(model_config)
    device = torch.device(device)
    model.to(device)
    loss_function = HydroForecastLoss(
        quantiles=model_config.quantiles,
        lead_hours=model_config.lead_hours,
        median_weight=training_config.median_loss_weight,
        uniform_lead_weight_blend=training_config.uniform_lead_weight_blend,
        basin_normalized_mse_weight=training_config.basin_normalized_mse_weight,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=mfgap_learning_rate(1),
        weight_decay=training_config.weight_decay,
    )

    output = Path(output_directory).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    history_path = output / "history.csv"
    last_path = output / "last.pt"
    history: list[dict[str, float | int]] = []
    best_validation = float("inf")
    first_epoch = 1
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("model_class") != type(model).__name__:
            raise ValueError("checkpoint model class does not match MFGAP-X.")
        if checkpoint.get("gauge_mode") != gauge_mode:
            raise ValueError("checkpoint gauge mode does not match this fit.")
        if checkpoint.get("model_config") != asdict(model_config):
            raise ValueError("checkpoint architecture does not match model_config.")
        _validate_resume_objective_config(checkpoint, training_config)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        first_epoch = int(checkpoint["epoch"]) + 1
        best_validation = float(checkpoint.get("best_validation_loss", float("inf")))
        if history_path.is_file():
            history = pd.read_csv(history_path).to_dict(orient="records")
        _restore_rng_state(checkpoint)
        if verbose:
            print(f"  resume at epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, training_config.epochs + 1):
        learning_rate = mfgap_learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        train_loss, train_examples = run_mfgap_epoch(
            model,
            train_batches(epoch),
            loss_function,
            gauge_mode=gauge_mode,
            device=device,
            optimizer=optimizer,
            gradient_clip_norm=training_config.gradient_clip_norm,
            maximum_samples=training_config.samples_per_epoch,
        )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_examples": train_examples,
        }
        validation_loss: float | None = None
        validate = epoch % training_config.validation_every == 0
        validate |= epoch == training_config.epochs
        if validate:
            validation_loss, validation_examples = run_mfgap_epoch(
                model,
                validation_batches(),
                loss_function,
                gauge_mode=gauge_mode,
                device=device,
            )
            row["validation_loss"] = validation_loss
            row["validation_examples"] = validation_examples
            if validation_loss < best_validation:
                best_validation = validation_loss
                _atomic_torch_save(
                    _checkpoint_payload(
                        model,
                        optimizer,
                        epoch=epoch,
                        gauge_mode=gauge_mode,
                        model_config=model_config,
                        training_config=training_config,
                        best_validation_loss=best_validation,
                        validation_loss=validation_loss,
                    ),
                    output / "best.pt",
                )
        history.append(row)
        _atomic_history_save(history, history_path)
        _atomic_torch_save(
            _checkpoint_payload(
                model,
                optimizer,
                epoch=epoch,
                gauge_mode=gauge_mode,
                model_config=model_config,
                training_config=training_config,
                best_validation_loss=best_validation,
                validation_loss=validation_loss,
            ),
            last_path,
        )
        if verbose:
            validation_text = (
                f", validation={validation_loss:.6g}"
                if validation_loss is not None
                else ""
            )
            print(
                f"  epoch {epoch:02d}/{training_config.epochs}: "
                f"train={train_loss:.6g}{validation_text}",
                flush=True,
            )

    return MFGAPFitResult(model, pd.DataFrame(history), output)


__all__ = [
    "GaugeMode",
    "MFGAPFitResult",
    "MFGAPTrainingConfig",
    "fit_mfgapx",
    "mfgap_learning_rate",
    "prepare_mfgap_inputs",
    "run_mfgap_epoch",
    "set_mfgap_seed",
]
