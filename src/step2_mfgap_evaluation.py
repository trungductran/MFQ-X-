"""Direct multi-lead evaluation for gauged and ungauged MFGAP-X models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .step2_lstm_evaluation import per_basin_metrics, summarize_basin_metrics
from .step2_lstm_training import HESSScaler
from .step2_mfgap_training import GaugeMode, prepare_mfgap_inputs
from .step2_model import DEFAULT_QUANTILES, LEAD_HOURS


@dataclass(frozen=True, slots=True)
class MFGAPEvaluationTables:
    """Point and probabilistic evaluation tables for one MFGAP-X result."""

    predictions: pd.DataFrame
    per_basin: pd.DataFrame
    summary: pd.DataFrame
    probabilistic_per_basin: pd.DataFrame
    probabilistic_summary: pd.DataFrame
    quantiles: tuple[float, ...]


def load_mfgap_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    gauge_mode: GaugeMode | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load one MFGAP-X checkpoint and return its non-state metadata."""

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    map_location = torch.device(device)
    try:
        checkpoint = torch.load(source, map_location=map_location, weights_only=True)
    except (TypeError, RuntimeError, pickle.UnpicklingError):
        checkpoint = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, Mapping) or "model_state_dict" not in checkpoint:
        raise ValueError("checkpoint does not contain model_state_dict.")
    recorded_class = checkpoint.get("model_class")
    if recorded_class is not None and recorded_class != type(model).__name__:
        raise ValueError(
            f"checkpoint model_class is {recorded_class!r}, not {type(model).__name__!r}."
        )
    recorded_mode = checkpoint.get("gauge_mode")
    if gauge_mode is not None and recorded_mode != gauge_mode:
        raise ValueError(
            f"checkpoint gauge_mode is {recorded_mode!r}, not {gauge_mode!r}."
        )
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    model.to(map_location)
    return {
        str(key): value
        for key, value in checkpoint.items()
        if key
        not in {
            "model_state_dict",
            "optimizer_state_dict",
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
            "cuda_rng_state_all",
        }
    }


def _validate_factory(
    batch_factory: Any,
    *,
    gauge_mode: GaugeMode,
    require_complete: bool,
) -> None:
    if getattr(batch_factory, "mode", None) != gauge_mode:
        raise ValueError(
            f"expected a {gauge_mode!r} batch factory, got "
            f"{getattr(batch_factory, 'mode', None)!r}."
        )
    if getattr(batch_factory, "shuffle", None) is not False:
        raise ValueError("evaluation requires shuffle=False for deterministic provenance.")
    if getattr(batch_factory, "drop_last", None) is not False:
        raise ValueError("evaluation requires drop_last=False.")
    required = ("store", "endpoint_indices", "available_samples", "epoch_samples")
    missing = [name for name in required if not hasattr(batch_factory, name)]
    if missing:
        raise TypeError(f"batch_factory is missing attributes: {missing}")
    if require_complete and batch_factory.epoch_samples != batch_factory.available_samples:
        raise ValueError(
            "evaluation factory is capped by samples_per_epoch; use the complete split "
            "or explicitly set require_complete=False for a diagnostic subset."
        )


def _batch_provenance(
    batch: Mapping[str, Any],
    batch_factory: Any,
) -> tuple[np.ndarray, np.ndarray]:
    required = ("station_index", "endpoint_index", "endpoint_time_ns")
    missing = [name for name in required if name not in batch]
    if missing:
        raise KeyError(f"batch is missing provenance fields: {missing}")
    values: list[np.ndarray] = []
    for name in required:
        value = batch[name]
        if not isinstance(value, Tensor):
            raise TypeError(f"batch provenance field {name!r} must be a tensor.")
        values.append(value.detach().cpu().numpy().astype(np.int64))
    station_positions, endpoints, endpoint_time_ns = values
    if not (
        station_positions.ndim == endpoints.ndim == endpoint_time_ns.ndim == 1
        and len(station_positions) == len(endpoints) == len(endpoint_time_ns)
    ):
        raise ValueError("batch provenance fields must be equally sized vectors.")

    station_lookup = tuple(batch_factory.store)
    if np.any(station_positions < 0) or np.any(station_positions >= len(station_lookup)):
        raise IndexError("station_index is outside the station store.")
    stations = np.asarray(station_lookup, dtype=object)[station_positions]
    for station, endpoint, encoded_time in zip(
        stations, endpoints, endpoint_time_ns, strict=True
    ):
        record = batch_factory.store[str(station)]
        if endpoint < 0 or endpoint >= len(record.time):
            raise IndexError("endpoint_index is outside its station record.")
        actual_time = record.time[int(endpoint)].astype("datetime64[ns]").astype(np.int64)
        if int(actual_time) != int(encoded_time):
            raise ValueError("endpoint_time_ns does not match station/endpoint provenance.")
    return stations, endpoints


def _quantile_output(
    model: nn.Module,
    output: Tensor,
    target_shape: tuple[int, ...],
) -> tuple[np.ndarray, tuple[float, ...]]:
    if not isinstance(output, Tensor) or output.ndim != 3:
        raise ValueError("MFGAP-X output must have shape [batch, lead, quantile].")
    if tuple(output.shape[:2]) != target_shape:
        raise ValueError(
            f"model output shape {tuple(output.shape)} is incompatible with target "
            f"shape {target_shape}."
        )
    quantiles = tuple(getattr(getattr(model, "config", None), "quantiles", ()))
    if (
        len(quantiles) != output.shape[-1]
        or tuple(sorted(set(float(value) for value in quantiles))) != quantiles
        or sum(np.isclose(quantiles, 0.5, rtol=0.0, atol=1e-8)) != 1
    ):
        raise ValueError(
            "model.config.quantiles must be strictly increasing and contain one median."
        )
    values = output.detach().cpu().to(torch.float32).numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("model produced non-finite quantile predictions.")
    if np.any(np.diff(values, axis=-1) < -1e-6):
        raise ValueError("model produced crossing quantiles.")
    return values, quantiles


def quantile_prediction_column(quantile: float) -> str:
    """Return a stable physical-unit prediction column for one quantile."""

    value = float(quantile)
    if not 0.0 < value < 1.0:
        raise ValueError("quantile must lie strictly between zero and one.")
    label = np.format_float_positional(value, trim="-").replace(".", "p")
    return f"prediction_q_{label}_mm_h"


def predict_mfgapx_direct(
    model: nn.Module,
    batch_factory: Any,
    scaler: HESSScaler,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None = None,
    device: torch.device | str = "cpu",
    require_complete: bool = True,
) -> pd.DataFrame:
    """Return one physical-unit prediction row per issue time and lead.

    Both gauge modes remain true direct multi-lead experiments.  In particular,
    ungauged MFGAP-X outputs are not repeated from a one-step observed-forcing
    simulation and can vary with lead time.
    """

    if not isinstance(scaler, HESSScaler):
        raise TypeError("scaler must be an HESSScaler instance.")
    if gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged evaluation requires held_out_fold 0 through 9.")
    elif gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged evaluation must not set held_out_fold.")
    else:
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    _validate_factory(
        batch_factory, gauge_mode=gauge_mode, require_complete=require_complete
    )
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module instance.")
    leads = np.asarray(tuple(getattr(model.config, "lead_hours", ())), dtype=np.int64)
    if tuple(leads.tolist()) != LEAD_HOURS:
        raise ValueError("MFGAP-X evaluation requires the configured 39-lead schedule.")

    device = torch.device(device)
    previous_training = model.training
    model.to(device)
    model.eval()
    frames: list[pd.DataFrame] = []
    try:
        with torch.inference_mode():
            for batch in batch_factory():
                target_value = batch.get("target")
                target_mask_value = batch.get("target_mask")
                if not isinstance(target_value, Tensor) or not isinstance(
                    target_mask_value, Tensor
                ):
                    raise TypeError("batch target and target_mask must be tensors.")
                target = target_value.detach().cpu().numpy()
                target_mask = target_mask_value.detach().cpu().numpy().astype(bool)
                if target.shape != target_mask.shape or target.shape[1:] != (len(leads),):
                    raise ValueError("target and mask must have shape [batch, 39].")
                output = model(
                    **prepare_mfgap_inputs(
                        model, batch, gauge_mode=gauge_mode, device=device
                    )
                )
                standardized_quantiles, quantiles = _quantile_output(
                    model, output, tuple(target.shape)
                )
                physical_quantiles = scaler.inverse_target(standardized_quantiles)
                if np.any(np.diff(physical_quantiles, axis=-1) < -1e-6):
                    raise ValueError(
                        "inverse scaling changed quantile order; target scale must be positive."
                    )
                median_index = next(
                    index
                    for index, value in enumerate(quantiles)
                    if np.isclose(value, 0.5, rtol=0.0, atol=1e-8)
                )
                prediction = physical_quantiles[..., median_index]
                observation = scaler.inverse_target(target)
                target_available = target_mask & np.isfinite(target)
                observation[~target_available] = np.nan
                stations, endpoints = _batch_provenance(batch, batch_factory)

                issue_times = np.empty(len(stations), dtype="datetime64[ns]")
                verification_times = np.empty(
                    (len(stations), len(leads)), dtype="datetime64[ns]"
                )
                for row, (station, endpoint) in enumerate(
                    zip(stations, endpoints, strict=True)
                ):
                    record = batch_factory.store[str(station)]
                    issue_times[row] = record.time[int(endpoint)]
                    positions = int(endpoint) + leads
                    if positions[-1] >= len(record.time):
                        raise IndexError("a target lead is outside its station record.")
                    verification_times[row] = record.time[positions]

                experiment = f"mfgapx_{gauge_mode}_direct_multilead"
                columns: dict[str, Any] = {
                    "experiment": experiment,
                    "gauge_mode": gauge_mode,
                    "held_out_fold": held_out_fold,
                    "station_id": np.repeat(stations, len(leads)),
                    "issue_time": np.repeat(issue_times, len(leads)),
                    "verification_time": verification_times.reshape(-1),
                    "lead_hours": np.tile(leads, len(stations)),
                    "prediction_mm_h": prediction.reshape(-1),
                    "observation_mm_h": observation.reshape(-1),
                    "target_available": target_available.reshape(-1),
                    "valid_pair": (
                        target_available & np.isfinite(prediction)
                    ).reshape(-1),
                }
                for index, quantile in enumerate(quantiles):
                    columns[quantile_prediction_column(quantile)] = (
                        physical_quantiles[..., index].reshape(-1)
                    )
                frames.append(pd.DataFrame(columns))
    finally:
        model.train(previous_training)

    if not frames:
        raise ValueError("batch_factory yielded no MFGAP-X batches.")
    result = pd.concat(frames, ignore_index=True)
    keys = ["station_id", "issue_time", "lead_hours"]
    if result.duplicated(keys).any():
        raise ValueError("evaluation produced duplicate basin/issue/lead rows.")
    result = result.sort_values(keys, kind="stable").reset_index(drop=True)
    result.attrs["quantiles"] = tuple(float(value) for value in model.config.quantiles)
    return result


def _quantile_index(quantiles: Sequence[float], value: float) -> int:
    matches = [
        index
        for index, quantile in enumerate(quantiles)
        if np.isclose(float(quantile), value, rtol=0.0, atol=1e-8)
    ]
    if len(matches) != 1:
        raise ValueError(f"quantiles must contain exactly one {value:g} value.")
    return matches[0]


def probabilistic_per_basin_metrics(
    predictions: pd.DataFrame,
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Calculate physical-unit probabilistic metrics by basin and lead.

    CRPS is approximated by twice the trapezoidal integral of pinball loss
    over the available quantile levels. ``mean_quantile_score_mm_h`` is the
    unweighted arithmetic mean of the same quantile-specific pinball scores.
    """

    levels = tuple(float(value) for value in quantiles)
    if (
        not levels
        or tuple(sorted(set(levels))) != levels
        or any(not 0.0 < value < 1.0 for value in levels)
    ):
        raise ValueError("quantiles must be strictly increasing inside (0, 1).")
    interval_indices = {
        "90": (_quantile_index(levels, 0.05), _quantile_index(levels, 0.95)),
        "50": (_quantile_index(levels, 0.25), _quantile_index(levels, 0.75)),
    }
    quantile_columns = [quantile_prediction_column(value) for value in levels]
    required = {
        "experiment",
        "station_id",
        "lead_hours",
        "observation_mm_h",
        "target_available",
        "valid_pair",
        *quantile_columns,
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise KeyError(f"predictions is missing columns: {sorted(missing)}")

    level_array = np.asarray(levels, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    grouped = predictions.groupby(
        ["experiment", "station_id", "lead_hours"],
        sort=True,
        observed=True,
        dropna=False,
    )
    for (experiment, station, lead), frame in grouped:
        observation = frame["observation_mm_h"].to_numpy(dtype=np.float64)
        forecast = frame[quantile_columns].to_numpy(dtype=np.float64)
        if np.any(np.diff(forecast, axis=1) < -1e-6):
            raise ValueError("physical-unit prediction table contains crossing quantiles.")
        valid = (
            frame["target_available"].to_numpy(dtype=bool)
            & frame["valid_pair"].to_numpy(dtype=bool)
            & np.isfinite(observation)
            & np.isfinite(forecast).all(axis=1)
        )
        observed = observation[valid]
        predicted = forecast[valid]
        row: dict[str, Any] = {
            "experiment": experiment,
            "station_id": str(station).zfill(8),
            "lead_hours": int(lead),
            "n": int(valid.sum()),
            "mean_quantile_score_mm_h": np.nan,
            "mean_crps_mm_h": np.nan,
            "coverage_90": np.nan,
            "mean_width_90_mm_h": np.nan,
            "coverage_50": np.nan,
            "mean_width_50_mm_h": np.nan,
        }
        if len(observed):
            error = observed[:, None] - predicted
            pinball = np.maximum(
                level_array[None, :] * error,
                (level_array[None, :] - 1.0) * error,
            )
            row["mean_quantile_score_mm_h"] = float(pinball.mean())
            row["mean_crps_mm_h"] = float(
                (2.0 * np.trapezoid(pinball, level_array, axis=1)).mean()
            )
            for label, (lower_index, upper_index) in interval_indices.items():
                lower = predicted[:, lower_index]
                upper = predicted[:, upper_index]
                row[f"coverage_{label}"] = float(
                    np.mean((observed >= lower) & (observed <= upper))
                )
                row[f"mean_width_{label}_mm_h"] = float(np.mean(upper - lower))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["experiment", "station_id", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _finite_statistic(values: pd.Series, operation: str) -> float:
    array = values.to_numpy(dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return np.nan
    if operation == "median":
        return float(np.median(array))
    if operation == "q25":
        return float(np.quantile(array, 0.25))
    if operation == "q75":
        return float(np.quantile(array, 0.75))
    return float(np.mean(array))


def summarize_probabilistic_metrics(per_basin: pd.DataFrame) -> pd.DataFrame:
    """Return basin-weighted probabilistic summaries at every forecast lead."""

    metric_columns = (
        "mean_quantile_score_mm_h",
        "mean_crps_mm_h",
        "coverage_90",
        "mean_width_90_mm_h",
        "coverage_50",
        "mean_width_50_mm_h",
    )
    required = {"experiment", "station_id", "lead_hours", "n", *metric_columns}
    missing = required.difference(per_basin.columns)
    if missing:
        raise KeyError(f"per_basin is missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for (experiment, lead), frame in per_basin.groupby(
        ["experiment", "lead_hours"], sort=True, observed=True, dropna=False
    ):
        row: dict[str, Any] = {
            "experiment": experiment,
            "lead_hours": int(lead),
            "n_basins": int(len(frame)),
            "n_basins_scored": int((frame["n"] > 0).sum()),
            "n_observations": int(frame["n"].sum()),
        }
        for metric in metric_columns:
            for operation in ("median", "mean", "q25", "q75"):
                row[f"{operation}_{metric}"] = _finite_statistic(
                    frame[metric], operation
                )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["experiment", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _tables_from_predictions(
    predictions: pd.DataFrame,
    quantiles: Sequence[float],
) -> MFGAPEvaluationTables:
    basin = per_basin_metrics(predictions)
    metadata = predictions[["gauge_mode", "held_out_fold"]].drop_duplicates()
    if len(metadata) != 1:
        raise ValueError("predictions mix gauge modes or outer folds.")
    gauge_mode = str(metadata.iloc[0]["gauge_mode"])
    held_out_fold = metadata.iloc[0]["held_out_fold"]
    basin.insert(1, "gauge_mode", gauge_mode)
    basin.insert(2, "held_out_fold", held_out_fold)
    summary = summarize_basin_metrics(basin)
    summary.insert(1, "gauge_mode", gauge_mode)
    summary.insert(2, "held_out_fold", held_out_fold)
    probabilistic_basin = probabilistic_per_basin_metrics(
        predictions, quantiles=quantiles
    )
    probabilistic_basin.insert(1, "gauge_mode", gauge_mode)
    probabilistic_basin.insert(2, "held_out_fold", held_out_fold)
    probabilistic_summary = summarize_probabilistic_metrics(probabilistic_basin)
    probabilistic_summary.insert(1, "gauge_mode", gauge_mode)
    probabilistic_summary.insert(2, "held_out_fold", held_out_fold)
    return MFGAPEvaluationTables(
        predictions,
        basin,
        summary,
        probabilistic_basin,
        probabilistic_summary,
        tuple(float(value) for value in quantiles),
    )


def evaluate_gauged_mfgapx(
    model: nn.Module,
    batch_factory: Any,
    scaler: HESSScaler,
    *,
    device: torch.device | str = "cpu",
    require_complete: bool = True,
) -> MFGAPEvaluationTables:
    """Evaluate the independently trained gauged 39-lead MFGAP-X model."""

    predictions = predict_mfgapx_direct(
        model,
        batch_factory,
        scaler,
        gauge_mode="gauged",
        device=device,
        require_complete=require_complete,
    )
    return _tables_from_predictions(predictions, model.config.quantiles)


def evaluate_ungauged_mfgapx(
    model: nn.Module,
    batch_factory: Any,
    scaler: HESSScaler,
    *,
    held_out_fold: int,
    device: torch.device | str = "cpu",
    require_complete: bool = True,
) -> MFGAPEvaluationTables:
    """Evaluate one spatially held-out, direct 39-lead MFGAP-X fold."""

    predictions = predict_mfgapx_direct(
        model,
        batch_factory,
        scaler,
        gauge_mode="ungauged",
        held_out_fold=held_out_fold,
        device=device,
        require_complete=require_complete,
    )
    return _tables_from_predictions(predictions, model.config.quantiles)


def pool_ungauged_mfgapx_folds(
    fold_results: Sequence[MFGAPEvaluationTables],
    *,
    require_all_folds: bool = True,
) -> MFGAPEvaluationTables:
    """Pool non-overlapping out-of-fold predictions and recompute metrics."""

    if not fold_results:
        raise ValueError("fold_results must not be empty.")
    quantiles = fold_results[0].quantiles
    if any(result.quantiles != quantiles for result in fold_results[1:]):
        raise ValueError("all pooled folds must use the same quantiles.")
    predictions = pd.concat(
        [result.predictions for result in fold_results], ignore_index=True
    )
    if set(predictions["gauge_mode"]) != {"ungauged"}:
        raise ValueError("all pooled predictions must be ungauged.")
    folds = sorted(pd.to_numeric(predictions["held_out_fold"], errors="raise").unique())
    if require_all_folds and folds != list(range(10)):
        raise ValueError("pooled ungauged results require folds 0 through 9.")
    station_fold_count = predictions.groupby("station_id")["held_out_fold"].nunique()
    if (station_fold_count > 1).any():
        raise ValueError("a station occurs in more than one held-out fold.")
    keys = ["station_id", "issue_time", "lead_hours"]
    if predictions.duplicated(keys).any():
        raise ValueError("pooled folds contain duplicate basin/issue/lead rows.")

    basin = per_basin_metrics(predictions)
    fold_lookup = predictions[["station_id", "held_out_fold"]].drop_duplicates()
    basin = basin.merge(fold_lookup, on="station_id", how="left", validate="many_to_one")
    basin.insert(1, "gauge_mode", "ungauged")
    summary = summarize_basin_metrics(basin)
    summary.insert(1, "gauge_mode", "ungauged")
    summary.insert(2, "held_out_fold", "pooled_oof")
    probabilistic_basin = probabilistic_per_basin_metrics(
        predictions, quantiles=quantiles
    )
    probabilistic_basin = probabilistic_basin.merge(
        fold_lookup, on="station_id", how="left", validate="many_to_one"
    )
    probabilistic_basin.insert(1, "gauge_mode", "ungauged")
    probabilistic_summary = summarize_probabilistic_metrics(probabilistic_basin)
    probabilistic_summary.insert(1, "gauge_mode", "ungauged")
    probabilistic_summary.insert(2, "held_out_fold", "pooled_oof")
    return MFGAPEvaluationTables(
        predictions.sort_values(keys, kind="stable").reset_index(drop=True),
        basin.sort_values(["station_id", "lead_hours"], kind="stable").reset_index(
            drop=True
        ),
        summary,
        probabilistic_basin.sort_values(
            ["station_id", "lead_hours"], kind="stable"
        ).reset_index(drop=True),
        probabilistic_summary,
        quantiles,
    )


__all__ = [
    "MFGAPEvaluationTables",
    "evaluate_gauged_mfgapx",
    "evaluate_ungauged_mfgapx",
    "load_mfgap_checkpoint",
    "pool_ungauged_mfgapx_folds",
    "probabilistic_per_basin_metrics",
    "predict_mfgapx_direct",
    "quantile_prediction_column",
    "summarize_probabilistic_metrics",
]
