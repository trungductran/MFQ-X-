"""Leakage-safe evaluation for the Step-2 HESS MF-LSTM baselines.

The functions in this module operate on deterministic, non-shuffled
:class:`~src.step2_lstm_batches.HESSBatchFactory` objects.  Predictions are
converted from the fold-local standardized target back to specific discharge
in mm h-1 before any metric is calculated.

The two baseline experiments deliberately have different prediction tables:

* The gauged model produces one row per basin, issue time, and requested lead.
* The ungauged model produces a continuous observed-forcing simulation.  Its
  24-output windows overlap, so duplicate estimates for a basin/verification
  time are averaged while streaming.  That unique time series is stored once;
  lead-invariant metric rows can then be reported for all requested lead
  labels on exactly the same verification support.

Targets and ``basin_target_std`` are never supplied to a model.  The latter is
allowed to be NaN for spatially held-out basins because it is a training-loss
quantity, not an inference input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from .step2_lstm import FORECAST_LEAD_HOURS
from .step2_lstm_batches import HESSBatchFactory
from .step2_lstm_data import HESS_TEMPORAL_SPLITS
from .step2_lstm_training import HESSScaler


_UNGAUGED_OUTPUTS = 24
_MODEL_INPUTS: Mapping[str, tuple[str, ...]] = {
    "ungauged": (
        "daily_forcing",
        "hourly_forcing",
        "static_attributes",
    ),
    "gauged": (
        "daily_forcing",
        "hourly_forcing",
        "static_attributes",
        "flow_history",
        "flow_mask",
        "future_forcing",
    ),
}
_PREDICTION_COLUMNS = (
    "experiment",
    "station_id",
    "verification_time",
    "prediction_mm_h",
    "observation_mm_h",
    "target_available",
    "valid_pair",
)


@dataclass(frozen=True, slots=True)
class HESSEvaluationTables:
    """Prediction, per-basin, and basin-summary tables from one evaluation.

    For an ungauged evaluation, ``predictions`` contains one row per unique
    basin/verification time rather than 39 physically duplicated lead rows.
    ``per_basin`` and ``summary`` contain the requested lead labels and are
    identical along that axis by construction.
    """

    predictions: pd.DataFrame
    per_basin: pd.DataFrame
    summary: pd.DataFrame


def load_hess_scaler(path: str | Path) -> HESSScaler:
    """Load an :class:`HESSScaler` previously written by ``save_json``.

    Empty or incomplete ``basin_target_std`` mappings are accepted because a
    held-out inference store must not estimate basin discharge variability
    from its test observations.
    """

    source = Path(path).expanduser()
    payload = json.loads(source.read_text())
    if not isinstance(payload, Mapping):
        raise TypeError("scaler JSON must contain an object at its top level.")
    required = {
        "forcing_mean",
        "forcing_std",
        "static_mean",
        "static_std",
        "target_mean",
        "target_std",
        "basin_target_std",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise KeyError(f"scaler JSON is missing fields: {missing}")
    basin_std = payload["basin_target_std"]
    if not isinstance(basin_std, Mapping):
        raise TypeError("basin_target_std must be a station-to-value object.")
    return HESSScaler(
        forcing_mean=np.asarray(payload["forcing_mean"], dtype=np.float32),
        forcing_std=np.asarray(payload["forcing_std"], dtype=np.float32),
        static_mean=np.asarray(payload["static_mean"], dtype=np.float32),
        static_std=np.asarray(payload["static_std"], dtype=np.float32),
        target_mean=float(payload["target_mean"]),
        target_std=float(payload["target_std"]),
        basin_target_std={str(key).zfill(8): float(value) for key, value in basin_std.items()},
    )


def load_hess_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load a ``fit_hess_lstm`` checkpoint and return its small metadata.

    The checkpoint's recorded model class is checked when present.  Optimizer
    state is intentionally not restored for evaluation.
    """

    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module instance.")
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    map_location = torch.device(device)
    try:
        payload = torch.load(source, map_location=map_location, weights_only=True)
    except TypeError:  # pragma: no cover - compatibility with older PyTorch
        payload = torch.load(source, map_location=map_location)
    if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
        raise ValueError("checkpoint does not contain model_state_dict.")
    recorded_class = payload.get("model_class")
    if recorded_class is not None and recorded_class != type(model).__name__:
        raise ValueError(
            f"checkpoint model_class is {recorded_class!r}, not {type(model).__name__!r}."
        )
    model.load_state_dict(payload["model_state_dict"], strict=strict)
    model.to(map_location)
    return {
        str(key): value
        for key, value in payload.items()
        if key not in {"model_state_dict", "optimizer_state_dict"}
    }


def point_metrics(
    observation_mm_h: np.ndarray | Sequence[float],
    prediction_mm_h: np.ndarray | Sequence[float],
) -> dict[str, float | int]:
    """Calculate point metrics on the common finite support in raw mm h-1.

    KGE is the original correlation/variability/bias-ratio formulation.  NSE
    and KGE are undefined for a constant observed series; error metrics and
    signed bias remain defined whenever at least one pair is available.
    """

    observed = np.asarray(observation_mm_h, dtype=np.float64).reshape(-1)
    predicted = np.asarray(prediction_mm_h, dtype=np.float64).reshape(-1)
    if observed.shape != predicted.shape:
        raise ValueError("observation and prediction must have the same shape.")
    valid = np.isfinite(observed) & np.isfinite(predicted)
    observed = observed[valid]
    predicted = predicted[valid]
    count = int(len(observed))
    result: dict[str, float | int] = {
        "n": count,
        "nse": np.nan,
        "kge": np.nan,
        "rmse_mm_h": np.nan,
        "mae_mm_h": np.nan,
        "bias_mm_h": np.nan,
    }
    if count == 0:
        return result

    error = predicted - observed
    result.update(
        {
            "rmse_mm_h": float(np.sqrt(np.mean(np.square(error)))),
            "mae_mm_h": float(np.mean(np.abs(error))),
            "bias_mm_h": float(np.mean(error)),
        }
    )
    if count < 2:
        return result

    observed_anomaly = observed - observed.mean()
    denominator = float(np.dot(observed_anomaly, observed_anomaly))
    if denominator > 0.0:
        result["nse"] = float(1.0 - np.dot(error, error) / denominator)

    observed_std = float(observed.std(ddof=1))
    predicted_std = float(predicted.std(ddof=1))
    observed_mean = float(observed.mean())
    if observed_std > 0.0 and predicted_std > 0.0 and observed_mean != 0.0:
        correlation = float(np.corrcoef(observed, predicted)[0, 1])
        alpha = predicted_std / observed_std
        beta = float(predicted.mean()) / observed_mean
        result["kge"] = float(
            1.0 - np.sqrt((correlation - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
        )
    return result


def _validate_evaluation_factory(
    factory: HESSBatchFactory,
    *,
    mode: str,
    require_complete: bool,
) -> None:
    if not isinstance(factory, HESSBatchFactory):
        raise TypeError("batch_factory must be a HESSBatchFactory instance.")
    if factory.mode != mode:
        raise ValueError(f"expected a {mode!r} batch factory, got {factory.mode!r}.")
    if factory.shuffle:
        raise ValueError("evaluation requires shuffle=False for deterministic provenance.")
    if factory.drop_last:
        raise ValueError("evaluation requires drop_last=False.")
    if require_complete and factory.epoch_samples != factory.available_samples:
        raise ValueError(
            "evaluation factory is capped by samples_per_epoch; use the complete split "
            "or explicitly set require_complete=False for a diagnostic subset."
        )


def _model_inputs(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    mode: str,
    device: torch.device,
) -> dict[str, Tensor]:
    """Move only sanctioned predictors to device, never targets/provenance."""

    accepted = set(inspect.signature(model.forward).parameters)
    names = tuple(name for name in _MODEL_INPUTS[mode] if name in accepted)
    missing = [name for name in names if name not in batch]
    if missing:
        raise KeyError(f"batch is missing model inputs: {missing}")
    arguments = {
        name: batch[name].to(device, non_blocking=True)
        for name in names
    }
    if not arguments:
        raise ValueError("model.forward accepts none of the sanctioned HESS inputs.")
    return arguments


def _point_output(
    output: Tensor,
    target_shape: tuple[int, ...],
    model: nn.Module,
    *,
    point_quantile: float,
) -> np.ndarray:
    if not isinstance(output, Tensor):
        raise TypeError("model output must be a torch.Tensor.")
    if tuple(output.shape) == target_shape:
        selected = output
    elif tuple(output.shape[:-1]) == target_shape:
        if output.shape[-1] == 1:
            selected = output[..., 0]
        else:
            quantiles = tuple(getattr(getattr(model, "config", None), "quantiles", ()))
            matching = [
                index
                for index, value in enumerate(quantiles)
                if np.isclose(float(value), point_quantile, rtol=0.0, atol=1e-8)
            ]
            if len(quantiles) != output.shape[-1] or len(matching) != 1:
                raise ValueError(
                    "probabilistic output requires point_quantile to match exactly one "
                    "model.config.quantiles value."
                )
            selected = output[..., matching[0]]
    else:
        raise ValueError(
            f"model output shape {tuple(output.shape)} is incompatible with target "
            f"shape {target_shape}."
        )
    values = selected.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("model produced a non-finite point prediction.")
    return values


def _batch_provenance(
    batch: Mapping[str, Any],
    factory: HESSBatchFactory,
) -> tuple[np.ndarray, np.ndarray]:
    required = ("station_index", "endpoint_index", "endpoint_time_ns")
    missing = [name for name in required if name not in batch]
    if missing:
        raise KeyError(f"batch is missing provenance fields: {missing}")
    station_positions = batch["station_index"].detach().cpu().numpy().astype(np.int64)
    endpoints = batch["endpoint_index"].detach().cpu().numpy().astype(np.int64)
    endpoint_time_ns = batch["endpoint_time_ns"].detach().cpu().numpy().astype(np.int64)
    if not (
        station_positions.ndim == endpoints.ndim == endpoint_time_ns.ndim == 1
        and len(station_positions) == len(endpoints) == len(endpoint_time_ns)
    ):
        raise ValueError("batch provenance fields must be equally sized vectors.")

    station_lookup = tuple(factory.store)
    if np.any(station_positions < 0) or np.any(station_positions >= len(station_lookup)):
        raise IndexError("station_index is outside the station store.")
    stations = np.asarray(station_lookup, dtype=object)[station_positions]
    for station, endpoint, encoded_time in zip(
        stations, endpoints, endpoint_time_ns, strict=True
    ):
        record = factory.store[str(station)]
        if endpoint < 0 or endpoint >= len(record.time):
            raise IndexError("endpoint_index is outside its station record.")
        actual_time = record.time[int(endpoint)].astype("datetime64[ns]").astype(np.int64)
        if int(actual_time) != int(encoded_time):
            raise ValueError("endpoint_time_ns does not match station/endpoint provenance.")
    return stations, endpoints


def predict_gauged_lstm(
    model: nn.Module,
    batch_factory: HESSBatchFactory,
    scaler: HESSScaler,
    *,
    device: torch.device | str = "cpu",
    point_quantile: float = 0.5,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Run direct gauged inference and return one row per issue/lead pair."""

    _validate_evaluation_factory(
        batch_factory, mode="gauged", require_complete=require_complete
    )
    if not isinstance(scaler, HESSScaler):
        raise TypeError("scaler must be an HESSScaler instance.")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module instance.")
    device = torch.device(device)
    previous_training = model.training
    model.to(device)
    model.eval()
    frames: list[pd.DataFrame] = []
    leads = np.asarray(FORECAST_LEAD_HOURS, dtype=np.int64)
    try:
        with torch.inference_mode():
            for batch in batch_factory():
                target = batch["target"].detach().cpu().numpy()
                target_mask = batch["target_mask"].detach().cpu().numpy().astype(bool)
                if target.shape != target_mask.shape or target.shape[1:] != (len(leads),):
                    raise ValueError("gauged target and mask must have shape [batch, 39].")
                output = model(
                    **_model_inputs(model, batch, mode="gauged", device=device)
                )
                standardized_prediction = _point_output(
                    output,
                    tuple(target.shape),
                    model,
                    point_quantile=point_quantile,
                )
                prediction = scaler.inverse_target(standardized_prediction)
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
                    target_positions = int(endpoint) + leads
                    if target_positions[-1] >= len(record.time):
                        raise IndexError("a gauged target lead is outside the station record.")
                    verification_times[row] = record.time[target_positions]

                valid_pair = target_available & np.isfinite(prediction)
                frames.append(
                    pd.DataFrame(
                        {
                            "experiment": "gauged_direct_multilead",
                            "station_id": np.repeat(stations, len(leads)),
                            "issue_time": np.repeat(issue_times, len(leads)),
                            "verification_time": verification_times.reshape(-1),
                            "lead_hours": np.tile(leads, len(stations)),
                            "prediction_mm_h": prediction.reshape(-1),
                            "observation_mm_h": observation.reshape(-1),
                            "target_available": target_available.reshape(-1),
                            "valid_pair": valid_pair.reshape(-1),
                        }
                    )
                )
    finally:
        model.train(previous_training)

    if not frames:
        raise ValueError("batch_factory yielded no gauged batches.")
    result = pd.concat(frames, ignore_index=True)
    keys = ["station_id", "issue_time", "lead_hours"]
    if result.duplicated(keys).any():
        raise ValueError("gauged evaluation produced duplicate basin/issue/lead rows.")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def predict_ungauged_lstm(
    model: nn.Module,
    batch_factory: HESSBatchFactory,
    scaler: HESSScaler,
    *,
    device: torch.device | str = "cpu",
    point_quantile: float = 0.5,
    require_complete: bool = True,
) -> pd.DataFrame:
    """Run observed-forcing inference and store one estimate per valid time.

    Predictions from overlapping 24-output windows are accumulated directly
    into compact station-time arrays, then averaged.  The function therefore
    never creates the potentially 24-times-larger unaggregated prediction
    table.
    """

    _validate_evaluation_factory(
        batch_factory, mode="ungauged", require_complete=require_complete
    )
    if not isinstance(scaler, HESSScaler):
        raise TypeError("scaler must be an HESSScaler instance.")
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module instance.")

    accumulators: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
    for station, endpoints in batch_factory.endpoint_indices.items():
        first = int(np.min(endpoints)) - _UNGAUGED_OUTPUTS + 1
        final = int(np.max(endpoints))
        size = final - first + 1
        accumulators[station] = (
            first,
            np.zeros(size, dtype=np.float64),
            np.zeros(size, dtype=np.int32),
        )

    device = torch.device(device)
    previous_training = model.training
    model.to(device)
    model.eval()
    try:
        with torch.inference_mode():
            for batch in batch_factory():
                target = batch["target"].detach().cpu().numpy()
                if target.ndim != 2 or target.shape[1] != _UNGAUGED_OUTPUTS:
                    raise ValueError("ungauged target must have shape [batch, 24].")
                output = model(
                    **_model_inputs(model, batch, mode="ungauged", device=device)
                )
                standardized_prediction = _point_output(
                    output,
                    tuple(target.shape),
                    model,
                    point_quantile=point_quantile,
                )
                prediction = scaler.inverse_target(standardized_prediction).astype(
                    np.float64
                )
                stations, endpoints = _batch_provenance(batch, batch_factory)
                offsets = np.arange(-_UNGAUGED_OUTPUTS + 1, 1, dtype=np.int64)
                for row, (station_value, endpoint) in enumerate(
                    zip(stations, endpoints, strict=True)
                ):
                    station = str(station_value)
                    first, total, count = accumulators[station]
                    positions = int(endpoint) + offsets - first
                    if positions[0] < 0 or positions[-1] >= len(total):
                        raise IndexError("ungauged output is outside its accumulation span.")
                    np.add.at(total, positions, prediction[row])
                    np.add.at(count, positions, 1)
    finally:
        model.train(previous_training)

    frames: list[pd.DataFrame] = []
    for station, (first, total, count) in accumulators.items():
        local_positions = np.flatnonzero(count > 0)
        if not len(local_positions):
            continue
        record_positions = first + local_positions
        record = batch_factory.store[station]
        standardized_observation = record.target[record_positions]
        target_available = (
            record.target_mask[record_positions]
            & np.isfinite(standardized_observation)
        )
        observation = scaler.inverse_target(standardized_observation)
        observation[~target_available] = np.nan
        prediction = total[local_positions] / count[local_positions]
        if not np.isfinite(prediction).all():
            raise FloatingPointError("non-finite aggregated ungauged prediction.")
        frames.append(
            pd.DataFrame(
                {
                    "experiment": "ungauged_observed_forcing",
                    "station_id": station,
                    "verification_time": record.time[record_positions],
                    "prediction_mm_h": prediction,
                    "observation_mm_h": observation,
                    "target_available": target_available,
                    "valid_pair": target_available & np.isfinite(prediction),
                    "contributing_windows": count[local_positions],
                }
            )
        )
    if not frames:
        raise ValueError("batch_factory yielded no ungauged predictions.")
    result = pd.concat(frames, ignore_index=True)
    keys = ["station_id", "verification_time"]
    if result.duplicated(keys).any():
        raise RuntimeError("ungauged window aggregation left duplicate valid times.")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def select_common_ungauged_support(
    predictions: pd.DataFrame,
    *,
    split: str | None = None,
    start: str | np.datetime64 | pd.Timestamp | None = None,
    end: str | np.datetime64 | pd.Timestamp | None = None,
    maximum_lead_hours: int = max(FORECAST_LEAD_HOURS),
) -> pd.DataFrame:
    """Select one verification-time support reused at every lead label.

    When a split start is supplied, the first ``maximum_lead_hours`` are
    removed so that every nominal issue time (verification minus lead) also
    lies inside the split.  No lead-specific filtering is performed.
    """

    missing = set(_PREDICTION_COLUMNS).difference(predictions.columns)
    if missing:
        raise KeyError(f"predictions is missing columns: {sorted(missing)}")
    if split is not None:
        if start is not None or end is not None:
            raise ValueError("provide split or explicit start/end, not both.")
        if split not in HESS_TEMPORAL_SPLITS:
            raise KeyError(f"unknown HESS split {split!r}.")
        start, end = HESS_TEMPORAL_SPLITS[split]
    if (
        isinstance(maximum_lead_hours, bool)
        or not isinstance(maximum_lead_hours, int)
        or maximum_lead_hours < 0
    ):
        raise ValueError("maximum_lead_hours must be a non-negative integer.")

    times = pd.to_datetime(predictions["verification_time"], errors="raise")
    keep = np.ones(len(predictions), dtype=bool)
    if start is not None:
        lower = pd.Timestamp(start) + pd.Timedelta(hours=maximum_lead_hours)
        keep &= times >= lower
    if end is not None:
        keep &= times <= pd.Timestamp(end)
    return predictions.loc[keep].reset_index(drop=True)


def expand_ungauged_lead_invariant(
    predictions: pd.DataFrame,
    *,
    lead_hours: Sequence[int] = FORECAST_LEAD_HOURS,
) -> pd.DataFrame:
    """Explicitly repeat unique ungauged predictions over nominal lead labels.

    This is mainly an export helper.  Metric calculation uses the compact
    unique table directly and repeats only the much smaller metric tables.
    """

    leads = _validate_leads(lead_hours)
    missing = set(_PREDICTION_COLUMNS).difference(predictions.columns)
    if missing:
        raise KeyError(f"predictions is missing columns: {sorted(missing)}")
    frames = []
    for lead in leads:
        frame = predictions.copy()
        frame["lead_hours"] = lead
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["station_id", "verification_time", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _validate_leads(lead_hours: Sequence[int]) -> tuple[int, ...]:
    leads = tuple(lead_hours)
    if (
        not leads
        or any(isinstance(lead, bool) or not isinstance(lead, (int, np.integer)) for lead in leads)
        or any(int(lead) <= 0 for lead in leads)
        or tuple(sorted(set(int(lead) for lead in leads))) != tuple(int(lead) for lead in leads)
    ):
        raise ValueError("lead_hours must be positive, unique, and strictly increasing.")
    return tuple(int(lead) for lead in leads)


def per_basin_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate raw-unit point metrics for each basin and lead."""

    required = set(_PREDICTION_COLUMNS) | {"lead_hours"}
    missing = required.difference(predictions.columns)
    if missing:
        raise KeyError(f"predictions is missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    grouped = predictions.groupby(
        ["experiment", "station_id", "lead_hours"],
        sort=True,
        observed=True,
        dropna=False,
    )
    for (experiment, station, lead), frame in grouped:
        strict_mask = (
            frame["target_available"].to_numpy(dtype=bool)
            & frame["valid_pair"].to_numpy(dtype=bool)
            & np.isfinite(frame["observation_mm_h"].to_numpy(dtype=np.float64))
            & np.isfinite(frame["prediction_mm_h"].to_numpy(dtype=np.float64))
        )
        metrics = point_metrics(
            frame.loc[strict_mask, "observation_mm_h"].to_numpy(),
            frame.loc[strict_mask, "prediction_mm_h"].to_numpy(),
        )
        rows.append(
            {
                "experiment": experiment,
                "station_id": str(station).zfill(8),
                "lead_hours": int(lead),
                **metrics,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["experiment", "station_id", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _finite_summary(values: pd.Series, operation: str) -> float:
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


def summarize_basin_metrics(per_basin: pd.DataFrame) -> pd.DataFrame:
    """Summarize basin-weighted performance separately at every lead."""

    metric_columns = ("nse", "kge", "rmse_mm_h", "mae_mm_h", "bias_mm_h")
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
            row[f"median_{metric}"] = _finite_summary(frame[metric], "median")
            row[f"mean_{metric}"] = _finite_summary(frame[metric], "mean")
            row[f"q25_{metric}"] = _finite_summary(frame[metric], "q25")
            row[f"q75_{metric}"] = _finite_summary(frame[metric], "q75")
        finite_nse = frame["nse"].to_numpy(dtype=np.float64)
        finite_nse = finite_nse[np.isfinite(finite_nse)]
        row["fraction_nse_positive"] = (
            float(np.mean(finite_nse > 0)) if len(finite_nse) else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["experiment", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def evaluate_gauged_lstm(
    model: nn.Module,
    batch_factory: HESSBatchFactory,
    scaler: HESSScaler,
    *,
    device: torch.device | str = "cpu",
    point_quantile: float = 0.5,
    require_complete: bool = True,
) -> HESSEvaluationTables:
    """Predict and evaluate the gauged direct multi-lead baseline."""

    predictions = predict_gauged_lstm(
        model,
        batch_factory,
        scaler,
        device=device,
        point_quantile=point_quantile,
        require_complete=require_complete,
    )
    basin = per_basin_metrics(predictions)
    return HESSEvaluationTables(predictions, basin, summarize_basin_metrics(basin))


def evaluate_ungauged_lstm(
    model: nn.Module,
    batch_factory: HESSBatchFactory,
    scaler: HESSScaler,
    *,
    device: torch.device | str = "cpu",
    point_quantile: float = 0.5,
    require_complete: bool = True,
    lead_hours: Sequence[int] = FORECAST_LEAD_HOURS,
    split: str | None = None,
    start: str | np.datetime64 | pd.Timestamp | None = None,
    end: str | np.datetime64 | pd.Timestamp | None = None,
) -> HESSEvaluationTables:
    """Predict once and report lead-invariant ungauged performance."""

    leads = _validate_leads(lead_hours)
    predictions = predict_ungauged_lstm(
        model,
        batch_factory,
        scaler,
        device=device,
        point_quantile=point_quantile,
        require_complete=require_complete,
    )
    predictions = select_common_ungauged_support(
        predictions,
        split=split,
        start=start,
        end=end,
        maximum_lead_hours=max(leads),
    )
    if predictions.empty:
        raise ValueError("no ungauged predictions remain on the common verification support.")

    # Compute expensive time-series metrics once, then repeat only the compact
    # basin rows.  This guarantees exact lead invariance rather than relying on
    # floating-point recomputation over a physically duplicated prediction table.
    one_label = predictions.copy()
    one_label["lead_hours"] = leads[0]
    base_basin = per_basin_metrics(one_label)
    basin_frames = []
    for lead in leads:
        frame = base_basin.copy()
        frame["lead_hours"] = lead
        basin_frames.append(frame)
    basin = pd.concat(basin_frames, ignore_index=True).sort_values(
        ["experiment", "station_id", "lead_hours"], kind="stable"
    ).reset_index(drop=True)
    return HESSEvaluationTables(predictions, basin, summarize_basin_metrics(basin))


__all__ = [
    "HESSEvaluationTables",
    "evaluate_gauged_lstm",
    "evaluate_ungauged_lstm",
    "expand_ungauged_lead_invariant",
    "load_hess_checkpoint",
    "load_hess_scaler",
    "per_basin_metrics",
    "point_metrics",
    "predict_gauged_lstm",
    "predict_ungauged_lstm",
    "select_common_ungauged_support",
    "summarize_basin_metrics",
]
