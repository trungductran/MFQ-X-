"""Training utilities for the two HESS-style Step-2 LSTM baselines.

The cited MF-LSTM is a deterministic regional simulation model.  This module
keeps its optimization recipe separate from the gauge-adaptive model training
code in :mod:`src.step2_training` so that gauge dropout, multi-horizon loss
weights, or other proposed-model choices cannot leak into the baseline.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import inspect
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn


PAPER_ENSEMBLE_SIZE = 10
"""The published HESS results use the median of ten independent members."""


@dataclass(frozen=True)
class HESSLSTMTrainingConfig:
    """Optimization defaults copied from the HESS MF-LSTM experiment.

    ``samples_per_epoch`` is intentionally optional.  ``None`` requests a
    complete pass through the supplied training iterable.  A positive cap is
    useful for a basin-balanced development run on the roughly 58 million
    possible hourly CAMELS-H training endpoints, but it is then a documented
    project adaptation rather than an exact full-data epoch.
    """

    epochs: int = 30
    train_batch_size: int = 256
    evaluation_batch_size: int = 1024
    gradient_clip_norm: float = 1.0
    validation_every: int = 4
    samples_per_epoch: int | None = None
    seed: int = 110
    weight_decay: float = 0.0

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
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")


def paper_learning_rate(epoch: int) -> float:
    """Return the effective 1-indexed learning rate in the released notebook.

    The author code changes the rate after an epoch.  Consequently epochs
    1--10 use 5e-4, epochs 11--25 use 1e-4, and epochs 26--30 use 1e-5.
    """

    if epoch <= 0:
        raise ValueError("epoch must be 1-indexed and positive.")
    if epoch <= 10:
        return 5e-4
    if epoch <= 25:
        return 1e-4
    return 1e-5


def basin_averaged_nse_loss(
    prediction: Tensor,
    target: Tensor,
    basin_target_std: Tensor,
    target_mask: Tensor | None = None,
) -> Tensor:
    """Paper-faithful basin-normalized squared-error objective.

    ``basin_target_std`` is calculated on unstandardized training-period
    specific discharge separately for each basin.  Predictions and targets
    themselves are globally standardized, matching the released code.
    """

    if prediction.shape != target.shape:
        if prediction.ndim == target.ndim + 1 and prediction.shape[-1] == 1:
            prediction = prediction.squeeze(-1)
        elif target.ndim == prediction.ndim + 1 and target.shape[-1] == 1:
            target = target.squeeze(-1)
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape.")

    valid = torch.isfinite(target) & torch.isfinite(prediction)
    if target_mask is not None:
        if target_mask.shape != target.shape:
            raise ValueError("target_mask must match target shape.")
        valid &= target_mask.bool()
    if not valid.any():
        raise ValueError("the batch contains no finite target values.")

    basin_std = torch.as_tensor(
        basin_target_std, dtype=prediction.dtype, device=prediction.device
    )
    while basin_std.ndim < prediction.ndim:
        basin_std = basin_std.unsqueeze(-1)
    try:
        basin_std = torch.broadcast_to(basin_std, prediction.shape)
    except RuntimeError as error:
        raise ValueError("basin_target_std is not broadcastable to target.") from error
    valid &= torch.isfinite(basin_std)
    if not valid.any():
        raise ValueError("the batch contains no finite basin standard deviation.")

    error = prediction[valid] - target[valid]
    weights = 1.0 / (basin_std[valid] + 0.1).square()
    return (weights * error.square()).mean()


@dataclass(frozen=True)
class HESSScaler:
    """Fold-local global standardization statistics used by the paper."""

    forcing_mean: np.ndarray
    forcing_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    target_mean: float
    target_std: float
    basin_target_std: Mapping[str, float]

    def __post_init__(self) -> None:
        forcing_mean = np.asarray(self.forcing_mean, dtype=np.float32)
        forcing_std = np.asarray(self.forcing_std, dtype=np.float32)
        static_mean = np.asarray(self.static_mean, dtype=np.float32)
        static_std = np.asarray(self.static_std, dtype=np.float32)
        if forcing_mean.ndim != 1 or forcing_mean.shape != forcing_std.shape:
            raise ValueError("forcing mean/std must be equally sized vectors.")
        if static_mean.ndim != 1 or static_mean.shape != static_std.shape:
            raise ValueError("static mean/std must be equally sized vectors.")
        if np.any(~np.isfinite(forcing_mean)) or np.any(forcing_std <= 0):
            raise ValueError("forcing statistics must be finite with positive std.")
        if np.any(~np.isfinite(static_mean)) or np.any(static_std <= 0):
            raise ValueError("static statistics must be finite with positive std.")
        if not np.isfinite(self.target_mean) or not np.isfinite(self.target_std):
            raise ValueError("target statistics must be finite.")
        if self.target_std <= 0:
            raise ValueError("target_std must be positive.")

    def transform_forcing(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, dtype=np.float32) - self.forcing_mean)
            / self.forcing_std
        ).astype(np.float32)

    def transform_static(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, dtype=np.float32) - self.static_mean)
            / self.static_std
        ).astype(np.float32)

    def transform_target(self, values: np.ndarray) -> np.ndarray:
        return (
            (np.asarray(values, dtype=np.float32) - np.float32(self.target_mean))
            / np.float32(self.target_std)
        ).astype(np.float32)

    def inverse_target(self, values: np.ndarray) -> np.ndarray:
        return (
            np.asarray(values, dtype=np.float32) * np.float32(self.target_std)
            + np.float32(self.target_mean)
        ).astype(np.float32)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "forcing_mean": np.asarray(self.forcing_mean).tolist(),
            "forcing_std": np.asarray(self.forcing_std).tolist(),
            "static_mean": np.asarray(self.static_mean).tolist(),
            "static_std": np.asarray(self.static_std).tolist(),
            "target_mean": float(self.target_mean),
            "target_std": float(self.target_std),
            "basin_target_std": {
                str(key).zfill(8): float(value)
                for key, value in self.basin_target_std.items()
            },
        }

    def save_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_json_dict(), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> HESSScaler:
        """Restore fold-local statistics saved by :meth:`save_json`."""

        source = Path(path)
        payload = json.loads(source.read_text())
        required = {
            "forcing_mean",
            "forcing_std",
            "static_mean",
            "static_std",
            "target_mean",
            "target_std",
            "basin_target_std",
        }
        missing = required.difference(payload)
        if missing:
            raise KeyError(f"scaler JSON is missing fields: {sorted(missing)}")
        return cls(
            forcing_mean=np.asarray(payload["forcing_mean"], dtype=np.float32),
            forcing_std=np.asarray(payload["forcing_std"], dtype=np.float32),
            static_mean=np.asarray(payload["static_mean"], dtype=np.float32),
            static_std=np.asarray(payload["static_std"], dtype=np.float32),
            target_mean=float(payload["target_mean"]),
            target_std=float(payload["target_std"]),
            basin_target_std={
                str(key).zfill(8): float(value)
                for key, value in payload["basin_target_std"].items()
            },
        )


def _finite_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    clean = np.where(finite, array, 0.0)
    return finite.sum(axis=0), clean.sum(axis=0), np.square(clean).sum(axis=0)


def fit_hess_scaler(
    records: Iterable[tuple[str, np.ndarray, np.ndarray]],
    static_attributes: pd.DataFrame,
) -> HESSScaler:
    """Fit paper-style statistics from training basins and dates only.

    Each record is ``(station_id, forcing[time, feature], target[time])`` and
    must already be restricted to 1980--2005 and expressed as specific
    discharge in mm h-1.  The implementation streams basin arrays and never
    materializes a cross-basin time matrix.
    """

    forcing_count: np.ndarray | None = None
    forcing_sum: np.ndarray | None = None
    forcing_sumsq: np.ndarray | None = None
    target_count = 0
    target_sum = 0.0
    target_sumsq = 0.0
    basin_std: dict[str, float] = {}
    seen: list[str] = []

    for raw_station, forcing, target in records:
        station = str(raw_station).zfill(8)
        forcing = np.asarray(forcing)
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if forcing.ndim != 2 or len(forcing) != len(target):
            raise ValueError(f"invalid forcing/target shapes for basin {station}.")
        count, total, total_sq = _finite_moments(forcing)
        if forcing_count is None:
            forcing_count = np.zeros_like(count, dtype=np.int64)
            forcing_sum = np.zeros_like(total)
            forcing_sumsq = np.zeros_like(total_sq)
        if count.shape != forcing_count.shape:
            raise ValueError("all records must contain the same forcing features.")
        forcing_count += count
        forcing_sum += total
        forcing_sumsq += total_sq

        valid_target = target[np.isfinite(target) & (target >= 0)]
        if valid_target.size:
            target_count += int(valid_target.size)
            target_sum += float(valid_target.sum(dtype=np.float64))
            target_sumsq += float(np.square(valid_target).sum(dtype=np.float64))
            basin_std[station] = float(np.std(valid_target, ddof=0))
        seen.append(station)

    if forcing_count is None or forcing_sum is None or forcing_sumsq is None:
        raise ValueError("records is empty.")
    if np.any(forcing_count == 0) or target_count == 0:
        raise ValueError("at least one forcing or target feature has no finite values.")
    if not basin_std:
        raise ValueError("no basin has finite non-negative training target values.")

    forcing_mean = forcing_sum / forcing_count
    forcing_variance = np.maximum(forcing_sumsq / forcing_count - forcing_mean**2, 0.0)
    forcing_std = np.sqrt(forcing_variance)
    forcing_std[forcing_std <= 1e-5] = 1.0
    target_mean = target_sum / target_count
    target_variance = max(target_sumsq / target_count - target_mean**2, 0.0)
    target_std = float(np.sqrt(target_variance))
    if target_std <= 1e-5:
        target_std = 1.0

    stations = pd.Index(seen, dtype="object")
    missing_static = stations.difference(static_attributes.index.astype(str).str.zfill(8))
    if len(missing_static):
        raise KeyError(f"static attributes missing for basins: {missing_static.tolist()[:5]}")
    static = static_attributes.copy()
    static.index = static.index.astype(str).str.zfill(8)
    static_values = static.loc[stations].to_numpy(dtype=np.float64)
    if not np.isfinite(static_values).all():
        raise ValueError("training static attributes contain missing/non-finite values.")
    static_mean = static_values.mean(axis=0)
    # pandas uses the sample standard deviation (ddof=1) in the released code.
    static_std = static_values.std(axis=0, ddof=1)
    static_std[(~np.isfinite(static_std)) | (static_std <= 1e-5)] = 1.0

    return HESSScaler(
        forcing_mean=forcing_mean.astype(np.float32),
        forcing_std=forcing_std.astype(np.float32),
        static_mean=static_mean.astype(np.float32),
        static_std=static_std.astype(np.float32),
        target_mean=float(target_mean),
        target_std=target_std,
        basin_target_std=basin_std,
    )


def set_reproducible_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch without forcing slow deterministic kernels."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=True)
    return value


def _forward_arguments(model: nn.Module, batch: Mapping[str, Any]) -> dict[str, Any]:
    accepted = set(inspect.signature(model.forward).parameters)
    return {key: value for key, value in batch.items() if key in accepted}


def run_hess_lstm_epoch(
    model: nn.Module,
    batches: Iterable[Mapping[str, Any]],
    *,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip_norm: float = 1.0,
    maximum_samples: int | None = None,
) -> tuple[float, int]:
    """Run one deterministic HESS-loss epoch for either LSTM version."""

    training = optimizer is not None
    model.train(training)
    device = torch.device(device)
    loss_sum = 0.0
    valid_batches = 0
    examples = 0
    for raw_batch in batches:
        batch = {key: _to_device(value, device) for key, value in raw_batch.items()}
        if "target" not in batch or "basin_target_std" not in batch:
            raise KeyError("each batch requires target and basin_target_std.")
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            prediction = model(**_forward_arguments(model, batch))
            loss = basin_averaged_nse_loss(
                prediction,
                batch["target"],
                batch["basin_target_std"],
                batch.get("target_mask"),
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite HESS LSTM loss encountered.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        batch_size = int(batch["target"].shape[0])
        loss_sum += float(loss.detach()) * batch_size
        examples += batch_size
        valid_batches += 1
        if maximum_samples is not None and examples >= maximum_samples:
            break
    if valid_batches == 0:
        raise ValueError("batches is empty.")
    return loss_sum / examples, examples


def _atomic_torch_save(payload: Mapping[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(dict(payload), temporary)
    os.replace(temporary, destination)


def fit_hess_lstm(
    model: nn.Module,
    train_batches: Callable[[int], Iterable[Mapping[str, Any]]],
    validation_batches: Callable[[], Iterable[Mapping[str, Any]]],
    *,
    output_directory: str | Path,
    device: torch.device | str,
    config: HESSLSTMTrainingConfig = HESSLSTMTrainingConfig(),
    resume: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Train one model/member and save the best validation checkpoint.

    Callable batch factories prevent accidental exhaustion of generators and
    let a large CAMELS-H sampler redraw basin-balanced endpoints each epoch.
    """

    set_reproducible_seed(config.seed)
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=paper_learning_rate(1), weight_decay=config.weight_decay
    )
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_validation = float("inf")
    first_epoch = 1
    last_path = output / "last.pt"
    history_path = output / "history.csv"
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        first_epoch = int(checkpoint["epoch"]) + 1
        if history_path.is_file():
            history = pd.read_csv(history_path).to_dict(orient="records")
            validation_values = [
                float(row["validation_loss"])
                for row in history
                if "validation_loss" in row and pd.notna(row["validation_loss"])
            ]
            if validation_values:
                best_validation = min(validation_values)
        if verbose:
            print(f"  resume at epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, config.epochs + 1):
        learning_rate = paper_learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        train_loss, train_examples = run_hess_lstm_epoch(
            model,
            train_batches(epoch),
            device=device,
            optimizer=optimizer,
            gradient_clip_norm=config.gradient_clip_norm,
            maximum_samples=config.samples_per_epoch,
        )
        row: dict[str, float | int] = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "train_examples": train_examples,
        }
        validate = epoch % config.validation_every == 0 or epoch == config.epochs
        if validate:
            validation_loss, validation_examples = run_hess_lstm_epoch(
                model, validation_batches(), device=device
            )
            row["validation_loss"] = validation_loss
            row["validation_examples"] = validation_examples
            if validation_loss < best_validation:
                best_validation = validation_loss
                _atomic_torch_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch,
                        "validation_loss": validation_loss,
                        "training_config": asdict(config),
                        "model_class": type(model).__name__,
                    },
                    output / "best.pt",
                )
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        _atomic_torch_save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "training_config": asdict(config),
                "model_class": type(model).__name__,
            },
            last_path,
        )
        if verbose:
            validation_text = (
                f", validation={float(row['validation_loss']):.6g}"
                if "validation_loss" in row
                else ""
            )
            print(
                f"  epoch {epoch:02d}/{config.epochs}: "
                f"train={train_loss:.6g}{validation_text}",
                flush=True,
            )

    return pd.DataFrame(history)


def make_lstm_job_table(
    spatial_folds: pd.DataFrame,
    *,
    seeds: Sequence[int] = (110,),
    fold_column: str = "spatial_fold",
) -> pd.DataFrame:
    """List one gauged fit and ten ungauged outer-fold fits per seed."""

    if fold_column not in spatial_folds:
        raise KeyError(f"spatial_folds is missing {fold_column!r}.")
    fold_ids = sorted(pd.to_numeric(spatial_folds[fold_column], errors="raise").unique())
    if fold_ids != list(range(10)):
        raise ValueError("the ungauged experiment requires folds numbered 0 through 9.")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be non-empty and unique.")
    rows: list[dict[str, Any]] = []
    for seed in seed_values:
        rows.append(
            {
                "gauge_mode": "gauged",
                "held_out_fold": pd.NA,
                "seed": seed,
                "checkpoint_group": f"gauged/seed_{seed}",
            }
        )
        for fold in fold_ids:
            rows.append(
                {
                    "gauge_mode": "ungauged",
                    "held_out_fold": int(fold),
                    "seed": seed,
                    "checkpoint_group": f"ungauged/fold_{fold}/seed_{seed}",
                }
            )
    return pd.DataFrame(rows)
