"""Fit frozen MFGAP-X quantile calibrators on validation data only.

For each selected checkpoint, this runner evaluates every validation endpoint
at the configured issue stride without a sample cap.  The default global
affine coefficients are fitted through 2010 and selected on 2011--2014.  An
explicit gauged-only station-bias mode instead chooses shrinkage on 2011--2012
and reserves 2013--2014 for audit only.  Both paths freeze before any
2015--2025 test evaluation.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_data import HESS_STATIC_ATTRIBUTES, load_camels_v2_attributes
from .step2_lstm_evaluation import point_metrics
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_calibration import (
    DEFAULT_CALIBRATION_FIT_END,
    DEFAULT_CALIBRATION_SCORE_START,
    DEFAULT_STATION_CALIBRATION_AUDIT_START,
    DEFAULT_STATION_CALIBRATION_SELECTION_END,
    FIXED_CALIBRATION_CANDIDATES,
    STATION_BIAS_SHRINKAGES,
    CalibrationCandidatePool,
    CalibrationMode,
    CalibrationWeighting,
    StationLeadOffsetQuantileCalibrator,
    blocked_validation_masks,
    fit_select_blocked_validation_calibrator,
    fit_select_station_lead_bias_calibrator,
    station_calibration_masks,
)
from .step2_mfgap_evaluate_run import (
    DEFAULT_CAMELS_H_ROOT,
    DEFAULT_ISSUE_STRIDE_HOURS,
    DEFAULT_STATION_CHUNK_SIZE,
    _checkpoint_directory,
    _chunks,
    _load_checkpoint_model,
    _load_manifest,
    _release_device_cache,
    _resolve_device,
)
from .step2_mfgap_evaluation import (
    MFGAPEvaluationTables,
    evaluate_gauged_mfgapx,
    evaluate_ungauged_mfgapx,
    quantile_prediction_column,
)
from .step2_mfgap_paths import (
    DEFAULT_MFGAP_CHECKPOINT_ROOT,
    resolve_mfgap_checkpoint_root,
)
from .step2_mfgap_training import GaugeMode
from .step2_model import DEFAULT_QUANTILES, LEAD_HOURS


DEFAULT_CALIBRATION_ROOT = Path("Results/step2_mfgap_calibration")
DEFAULT_CALIBRATION_MINIMUM_PAIRS = 20


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def calibration_job_directory(
    calibration_root: str | Path,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
) -> Path:
    """Return the stable per-checkpoint calibration artifact directory."""

    root = Path(calibration_root).expanduser().resolve()
    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged calibration must not set held_out_fold.")
        return root / "gauged" / f"seed_{seed}"
    if gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged calibration requires held_out_fold 0 through 9.")
        return root / "ungauged" / f"fold_{held_out_fold}" / f"seed_{seed}"
    raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")


def _validate_calibration_destination(
    output_directory: Path,
    checkpoint_directory: Path,
    *,
    calibration_mode: CalibrationMode = "global_affine",
) -> None:
    """Refuse to replace a calibrator tied to another objective variant."""

    metadata_path = output_directory / "calibration_metadata.json"
    if not metadata_path.is_file():
        return
    metadata = json.loads(metadata_path.read_text())
    recorded = metadata.get("checkpoint")
    if not recorded:
        raise ValueError(
            "existing calibration metadata lacks checkpoint identity; use a "
            "different calibration_root."
        )
    expected = (checkpoint_directory / "best.pt").resolve()
    if Path(str(recorded)).expanduser().resolve() != expected:
        raise ValueError(
            "calibration destination belongs to a different checkpoint; use a "
            "distinct calibration_root for this MFGAP-X objective variant."
        )
    recorded_mode = metadata.get("calibration_mode", "global_affine")
    if recorded_mode != calibration_mode:
        raise ValueError(
            "calibration destination belongs to a different calibration mode; "
            "use a distinct calibration_root."
        )


def _calibration_station_ids(
    manifest: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
) -> list[str]:
    """Return only development basins available to one checkpoint."""

    eligible = manifest["training_eligible"].astype(bool)
    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged calibration must not set held_out_fold.")
        keep = eligible
    elif gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged calibration requires held_out_fold 0 through 9.")
        keep = eligible & (manifest["spatial_fold"].astype(int) != held_out_fold)
    else:  # pragma: no cover - GaugeMode constrains callers
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    stations = manifest.loc[keep, "station_id"].astype(str).str.zfill(8).tolist()
    if not stations:
        raise ValueError("no development basins remain for calibration.")
    return stations


def _validation_arrays_from_predictions(
    predictions: pd.DataFrame,
    scaler,
    *,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert one station chunk from long physical rows to compact arrays."""

    quantile_columns = [quantile_prediction_column(value) for value in quantiles]
    required = {
        "station_id",
        "issue_time",
        "verification_time",
        "lead_hours",
        "observation_mm_h",
        "target_available",
        *quantile_columns,
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise KeyError(f"validation predictions are missing columns: {sorted(missing)}")
    keys = ["station_id", "issue_time", "lead_hours"]
    if predictions.duplicated(keys).any():
        raise ValueError("validation predictions duplicate a station/issue/lead row.")
    ordered = predictions.sort_values(keys, kind="stable").reset_index(drop=True)
    if len(ordered) % len(LEAD_HOURS):
        raise ValueError("validation rows do not contain complete lead blocks.")
    n_issues = len(ordered) // len(LEAD_HOURS)
    leads = ordered["lead_hours"].to_numpy(dtype=np.int64).reshape(
        n_issues, len(LEAD_HOURS)
    )
    expected = np.asarray(LEAD_HOURS, dtype=np.int64)
    if not np.equal(leads, expected[None, :]).all():
        raise ValueError("each validation issue must contain the exact 39-lead schedule.")
    stations = ordered["station_id"].astype(str).str.zfill(8).to_numpy()
    stations = stations.reshape(n_issues, len(LEAD_HOURS))
    if not np.equal(stations, stations[:, :1]).all():
        raise ValueError("station identity changes inside a validation issue block.")
    physical_quantiles = ordered[quantile_columns].to_numpy(dtype=np.float32)
    physical_quantiles = physical_quantiles.reshape(
        n_issues, len(LEAD_HOURS), len(quantiles)
    )
    predictions_standardized = (
        physical_quantiles - np.float32(scaler.target_mean)
    ) / np.float32(scaler.target_std)
    physical_observations = ordered["observation_mm_h"].to_numpy(dtype=np.float32)
    observations_standardized = (
        physical_observations - np.float32(scaler.target_mean)
    ) / np.float32(scaler.target_std)
    observations_standardized = observations_standardized.reshape(
        n_issues, len(LEAD_HOURS)
    )
    target_mask = ordered["target_available"].to_numpy(dtype=bool).reshape(
        n_issues, len(LEAD_HOURS)
    )
    verification_times = pd.to_datetime(
        ordered["verification_time"], errors="raise"
    ).to_numpy(dtype="datetime64[ns]")
    verification_times = verification_times.reshape(n_issues, len(LEAD_HOURS))
    return (
        predictions_standardized.astype(np.float32, copy=False),
        observations_standardized.astype(np.float32, copy=False),
        stations[:, 0],
        verification_times,
        target_mask,
    )


def _probabilistic_metrics(
    quantile_prediction: np.ndarray,
    observation: np.ndarray,
    quantiles: tuple[float, ...],
) -> dict[str, float]:
    if not len(observation):
        return {
            "mean_quantile_score_mm_h": np.nan,
            "mean_crps_mm_h": np.nan,
            "coverage_90": np.nan,
            "mean_width_90_mm_h": np.nan,
            "coverage_50": np.nan,
            "mean_width_50_mm_h": np.nan,
        }
    levels = np.asarray(quantiles, dtype=np.float64)
    error = observation[:, None] - quantile_prediction
    pinball = np.maximum(
        levels[None, :] * error,
        (levels[None, :] - 1.0) * error,
    )
    result = {
        "mean_quantile_score_mm_h": float(pinball.mean()),
        "mean_crps_mm_h": float(
            (2.0 * np.trapezoid(pinball, levels, axis=1)).mean()
        ),
    }
    for label, lower_value, upper_value in (
        ("90", 0.05, 0.95),
        ("50", 0.25, 0.75),
    ):
        lower_index = quantiles.index(lower_value)
        upper_index = quantiles.index(upper_value)
        lower = quantile_prediction[:, lower_index]
        upper = quantile_prediction[:, upper_index]
        result[f"coverage_{label}"] = float(
            np.mean((observation >= lower) & (observation <= upper))
        )
        result[f"mean_width_{label}_mm_h"] = float(np.mean(upper - lower))
    return result


def _validation_per_basin_metrics(
    predictions_standardized: np.ndarray,
    observations_standardized: np.ndarray,
    station_ids: np.ndarray,
    verification_times: np.ndarray,
    target_mask: np.ndarray,
    calibrator,
    scaler,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Calculate raw and calibrated metrics for each validation time block."""

    if isinstance(calibrator, StationLeadOffsetQuantileCalibrator):
        calibrated = calibrator.transform_standardized(
            predictions_standardized, station_ids
        )
        early, selection, audit = station_calibration_masks(verification_times)
        blocks = {
            "early_fit_2006_2010": early,
            "selection_2011_2012": selection,
            "audit_2013_2014": audit,
            "full_validation_2006_2014": np.ones(target_mask.shape, dtype=bool),
        }
    else:
        calibrated = calibrator.transform_standardized(predictions_standardized)
        early, later = blocked_validation_masks(verification_times)
        blocks = {
            "early_fit_2006_2010": early,
            "later_selection_2011_2014": later,
            "full_validation_2006_2014": np.ones(target_mask.shape, dtype=bool),
        }
    median_index = quantiles.index(0.5)
    station_groups = [
        (station, np.flatnonzero(station_ids == station))
        for station in np.unique(station_ids)
    ]
    rows: list[dict[str, Any]] = []
    for block, block_mask in blocks.items():
        for variant, forecasts in (
            ("raw", predictions_standardized),
            ("calibrated", calibrated),
        ):
            for station, station_rows in station_groups:
                for lead_index, lead in enumerate(LEAD_HOURS):
                    local_valid = (
                        block_mask[station_rows, lead_index]
                        & target_mask[station_rows, lead_index]
                        & np.isfinite(
                            observations_standardized[station_rows, lead_index]
                        )
                        & np.isfinite(
                            forecasts[station_rows, lead_index]
                        ).all(axis=-1)
                    )
                    selected_rows = station_rows[local_valid]
                    observation = (
                        observations_standardized[selected_rows, lead_index]
                        * scaler.target_std
                        + scaler.target_mean
                    )
                    quantile_prediction = (
                        forecasts[selected_rows, lead_index] * scaler.target_std
                        + scaler.target_mean
                    )
                    point = point_metrics(
                        observation,
                        quantile_prediction[:, median_index]
                        if len(quantile_prediction)
                        else np.empty(0),
                    )
                    rows.append(
                        {
                            "gauge_mode": gauge_mode,
                            "held_out_fold": held_out_fold,
                            "block": block,
                            "variant": variant,
                            "station_id": str(station).zfill(8),
                            "lead_hours": lead,
                            **point,
                            **_probabilistic_metrics(
                                quantile_prediction, observation, quantiles
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def _finite_summary(values: pd.Series, operation: str) -> float:
    array = values.to_numpy(dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return np.nan
    if operation == "median":
        return float(np.median(array))
    return float(np.mean(array))


def _validation_summary(
    per_basin: pd.DataFrame,
    *,
    minimum_pairs_per_basin: int,
) -> pd.DataFrame:
    metrics = (
        "nse",
        "kge",
        "rmse_mm_h",
        "mae_mm_h",
        "bias_mm_h",
        "mean_quantile_score_mm_h",
        "mean_crps_mm_h",
        "coverage_90",
        "mean_width_90_mm_h",
        "coverage_50",
        "mean_width_50_mm_h",
    )
    reportable = per_basin.loc[per_basin["n"] >= minimum_pairs_per_basin]
    rows: list[dict[str, Any]] = []
    grouping = ["gauge_mode", "held_out_fold", "block", "variant", "lead_hours"]
    for keys, frame in reportable.groupby(grouping, sort=True, dropna=False):
        mode, fold, block, variant, lead = keys
        row: dict[str, Any] = {
            "gauge_mode": mode,
            "held_out_fold": fold,
            "block": block,
            "variant": variant,
            "lead_hours": int(lead),
            "n_basins": int(len(frame)),
            "n_observations": int(frame["n"].sum()),
        }
        for metric in metrics:
            row[f"median_{metric}"] = _finite_summary(frame[metric], "median")
            row[f"mean_{metric}"] = _finite_summary(frame[metric], "mean")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["gauge_mode", "held_out_fold", "block", "variant", "lead_hours"],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)


def run_validation_calibration_job(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    calibration_root: str | Path,
    checkpoint_root: str | Path | None = None,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int = 110,
    device: str | None = None,
    issue_stride_hours: int = DEFAULT_ISSUE_STRIDE_HOURS,
    evaluation_batch_size: int = 256,
    station_chunk_size: int = DEFAULT_STATION_CHUNK_SIZE,
    weighting: CalibrationWeighting = "basin_balanced",
    minimum_samples: int = 100,
    minimum_basins: int = 3,
    minimum_pairs_per_basin: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    calibration_mode: CalibrationMode = "global_affine",
    candidate_pool: CalibrationCandidatePool = "fixed",
    station_bias_shrinkages: tuple[float, ...] = STATION_BIAS_SHRINKAGES,
    moment_minimum_basin_samples: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    point_skill_guard: bool = True,
    point_guard_minimum_pairs: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    minimum_kge_improvement: float = 0.0,
    nse_noninferiority_tolerance: float = 0.0,
    rmse_noninferiority_tolerance_mm_h: float = 0.0,
    mae_noninferiority_tolerance_mm_h: float = 0.0,
    pinball_noninferiority_tolerance: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and save one frozen validation-only calibrator and audit summary."""

    for name, value in (
        ("issue_stride_hours", issue_stride_hours),
        ("evaluation_batch_size", evaluation_batch_size),
        ("station_chunk_size", station_chunk_size),
        ("minimum_samples", minimum_samples),
        ("minimum_basins", minimum_basins),
        ("minimum_pairs_per_basin", minimum_pairs_per_basin),
        ("moment_minimum_basin_samples", moment_minimum_basin_samples),
        ("point_guard_minimum_pairs", point_guard_minimum_pairs),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if not isinstance(point_skill_guard, bool):
        raise ValueError("point_skill_guard must be a boolean.")
    if calibration_mode not in ("global_affine", "gauged_station_bias"):
        raise ValueError(
            "calibration_mode must be 'global_affine' or 'gauged_station_bias'."
        )
    if calibration_mode == "gauged_station_bias" and gauge_mode != "gauged":
        raise ValueError(
            "gauged_station_bias calibration is invalid for ungauged experiments."
        )
    if calibration_mode == "gauged_station_bias" and not point_skill_guard:
        raise ValueError(
            "gauged_station_bias requires the point-skill guard to remain enabled."
        )
    if candidate_pool not in ("fixed", "positive_ols_only"):
        raise ValueError("candidate_pool must be 'fixed' or 'positive_ols_only'.")
    if moment_minimum_basin_samples <= 1:
        raise ValueError("moment_minimum_basin_samples must be greater than one.")
    for name, value in (
        ("minimum_kge_improvement", minimum_kge_improvement),
        ("nse_noninferiority_tolerance", nse_noninferiority_tolerance),
        (
            "rmse_noninferiority_tolerance_mm_h",
            rmse_noninferiority_tolerance_mm_h,
        ),
        ("mae_noninferiority_tolerance_mm_h", mae_noninferiority_tolerance_mm_h),
        ("pinball_noninferiority_tolerance", pinball_noninferiority_tolerance),
    ):
        if isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    checkpoints = resolve_mfgap_checkpoint_root(project, checkpoint_root)
    manifest = _load_manifest(project)
    attributes = load_camels_v2_attributes(camels, manifest["station_id"])
    if attributes.shape != (len(manifest), len(HESS_STATIC_ATTRIBUTES)):
        raise ValueError("calibration attribute profile differs from training.")
    runtime_device = _resolve_device(device)
    checkpoint_directory = _checkpoint_directory(
        checkpoints,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    output = calibration_job_directory(
        calibration_root,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    _validate_calibration_destination(
        output,
        checkpoint_directory,
        calibration_mode=calibration_mode,
    )
    model, scaler, run, checkpoint = _load_checkpoint_model(
        checkpoint_directory,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        device=runtime_device,
    )
    stations = _calibration_station_ids(
        manifest, gauge_mode=gauge_mode, held_out_fold=held_out_fold
    )
    minimum_history = (
        float(
            run.get("development_run", {}).get(
                "minimum_gauged_history_fraction", 0.80
            )
        )
        if gauge_mode == "gauged"
        else 0.0
    )
    prediction_parts: list[np.ndarray] = []
    observation_parts: list[np.ndarray] = []
    station_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    for chunk_number, station_chunk in enumerate(
        _chunks(stations, station_chunk_size), start=1
    ):
        print(
            f"  validation chunk {chunk_number}: "
            f"{station_chunk[0]}..{station_chunk[-1]}",
            flush=True,
        )
        store = HESSStationStore.from_camels_h(
            camels,
            station_chunk,
            scaler=scaler,
            static_attributes=attributes,
        )
        batches = MFGAPBatchFactory(
            store,
            mode=gauge_mode,
            start=TEMPORAL_SPLITS["validation"][0],
            end=TEMPORAL_SPLITS["validation"][1],
            batch_size=evaluation_batch_size,
            seed=seed,
            shuffle=False,
            samples_per_epoch=None,
            stride_hours=issue_stride_hours,
            minimum_flow_history_fraction=minimum_history,
            allow_observed_future_forcing=True,
            require_basin_target_std=True,
        )
        tables: MFGAPEvaluationTables
        if gauge_mode == "gauged":
            tables = evaluate_gauged_mfgapx(
                model, batches, scaler, device=runtime_device
            )
        else:
            if held_out_fold is None:  # pragma: no cover - validated above
                raise RuntimeError("ungauged calibration job lacks held_out_fold.")
            tables = evaluate_ungauged_mfgapx(
                model,
                batches,
                scaler,
                held_out_fold=held_out_fold,
                device=runtime_device,
            )
        arrays = _validation_arrays_from_predictions(
            tables.predictions, scaler, quantiles=tuple(model.config.quantiles)
        )
        for destination, values in zip(
            (
                prediction_parts,
                observation_parts,
                station_parts,
                time_parts,
                mask_parts,
            ),
            arrays,
            strict=True,
        ):
            destination.append(values)
        del arrays, tables, batches, store
        _release_device_cache(runtime_device)

    predictions = np.concatenate(prediction_parts, axis=0)
    observations = np.concatenate(observation_parts, axis=0)
    station_values = np.concatenate(station_parts)
    verification_times = np.concatenate(time_parts, axis=0)
    target_mask = np.concatenate(mask_parts, axis=0)
    del prediction_parts, observation_parts, station_parts, time_parts, mask_parts
    common_selection_args = {
        "lead_hours": model.config.lead_hours,
        "quantiles": model.config.quantiles,
        "target_mask": target_mask,
        "weighting": weighting,
        "basin_target_std": (
            scaler.basin_target_std if weighting == "basin_balanced_nse" else None
        ),
        "minimum_basins": minimum_basins,
        "point_target_mean": scaler.target_mean,
        "point_target_std": scaler.target_std,
        "point_guard_minimum_pairs": point_guard_minimum_pairs,
        "minimum_kge_improvement": minimum_kge_improvement,
        "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
        "rmse_noninferiority_tolerance_mm_h": (
            rmse_noninferiority_tolerance_mm_h
        ),
        "mae_noninferiority_tolerance_mm_h": mae_noninferiority_tolerance_mm_h,
        "pinball_noninferiority_tolerance": pinball_noninferiority_tolerance,
    }
    if calibration_mode == "gauged_station_bias":
        selection = fit_select_station_lead_bias_calibrator(
            predictions,
            observations,
            station_values,
            verification_times,
            shrinkages=station_bias_shrinkages,
            fit_end=DEFAULT_CALIBRATION_FIT_END,
            selection_start=DEFAULT_CALIBRATION_SCORE_START,
            selection_end=DEFAULT_STATION_CALIBRATION_SELECTION_END,
            audit_start=DEFAULT_STATION_CALIBRATION_AUDIT_START,
            minimum_station_fit_samples=moment_minimum_basin_samples,
            minimum_selection_samples=minimum_samples,
            **common_selection_args,
        )
    else:
        selection = fit_select_blocked_validation_calibrator(
            predictions,
            observations,
            station_values,
            verification_times,
            fit_end=DEFAULT_CALIBRATION_FIT_END,
            score_start=DEFAULT_CALIBRATION_SCORE_START,
            minimum_samples=minimum_samples,
            candidate_pool=candidate_pool,
            moment_minimum_basin_samples=moment_minimum_basin_samples,
            point_skill_guard=point_skill_guard,
            **common_selection_args,
        )
    output.mkdir(parents=True, exist_ok=True)
    calibrator_path = output / "calibrator.json"
    selection.calibrator.save_json(calibrator_path)
    diagnostics_path = output / "selection_diagnostics.csv"
    selection.diagnostics.to_csv(diagnostics_path, index=False)
    candidate_diagnostics_path = output / "candidate_diagnostics.csv"
    selection.candidate_diagnostics.to_csv(candidate_diagnostics_path, index=False)
    audit_diagnostics_path: Path | None = None
    if calibration_mode == "gauged_station_bias":
        audit_diagnostics_path = output / "audit_2013_2014_diagnostics.csv"
        selection.audit_diagnostics.to_csv(audit_diagnostics_path, index=False)

    per_basin = _validation_per_basin_metrics(
        predictions,
        observations,
        station_values,
        verification_times,
        target_mask,
        selection.calibrator,
        scaler,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        quantiles=tuple(model.config.quantiles),
    )
    summary = _validation_summary(
        per_basin, minimum_pairs_per_basin=minimum_pairs_per_basin
    )
    per_basin_path = output / "validation_per_basin_metrics.csv"
    summary_path = output / "validation_summary.csv"
    per_basin.to_csv(per_basin_path, index=False)
    summary.to_csv(summary_path, index=False)
    metadata_path = output / "calibration_metadata.json"
    station_mode = calibration_mode == "gauged_station_bias"
    selection_policy = (
        {
            "candidate_pool": "gauged_station_bias_shrinkage",
            "candidate_names": [
                *(f"station_bias_shrink_{value:g}" for value in station_bias_shrinkages),
                "identity",
            ],
            "shrinkages": list(station_bias_shrinkages),
            "selection_objective": (
                "maximum paired-basin KGE improvement among guard-passing candidates"
            ),
            "tie_break_policy": "fixed_candidate_order_for_isclose_rank",
            "point_skill_guard": True,
            "point_guard_minimum_pairs": point_guard_minimum_pairs,
            "minimum_kge_improvement_strict": minimum_kge_improvement,
            "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
            "rmse_noninferiority_tolerance_mm_h": (
                rmse_noninferiority_tolerance_mm_h
            ),
            "mae_noninferiority_tolerance_mm_h": (
                mae_noninferiority_tolerance_mm_h
            ),
            "pinball_noninferiority_tolerance": pinball_noninferiority_tolerance,
            "audit_used_for_selection": False,
        }
        if station_mode
        else {
            "candidate_pool": candidate_pool,
            "candidate_names": (
                list(FIXED_CALIBRATION_CANDIDATES)
                if candidate_pool == "fixed"
                else ["positive_ols"]
            ),
            "moment_minimum_basin_samples": moment_minimum_basin_samples,
            "selection_objective": (
                "maximum median-basin KGE improvement among guard-passing candidates"
                if point_skill_guard
                else "maximum basin-balanced pinball improvement"
            ),
            "tie_break_policy": "fixed_candidate_order_for_isclose_rank",
            "point_skill_guard": point_skill_guard,
            "point_guard_minimum_pairs": point_guard_minimum_pairs,
            "minimum_kge_improvement_strict": minimum_kge_improvement,
            "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
            "rmse_noninferiority_tolerance_mm_h": (
                rmse_noninferiority_tolerance_mm_h
            ),
            "mae_noninferiority_tolerance_mm_h": (
                mae_noninferiority_tolerance_mm_h
            ),
            "pinball_noninferiority_tolerance": pinball_noninferiority_tolerance,
        }
    )
    metadata = {
        "status": "frozen_validation_only",
        "calibration_mode": calibration_mode,
        "gauge_mode": gauge_mode,
        "held_out_fold": held_out_fold,
        "seed": seed,
        "checkpoint_root": str(checkpoints),
        "checkpoint": str(checkpoint_directory / "best.pt"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "validation_period": list(TEMPORAL_SPLITS["validation"]),
        "fit_through": DEFAULT_CALIBRATION_FIT_END,
        "selection_from": DEFAULT_CALIBRATION_SCORE_START,
        "selection_through": (
            DEFAULT_STATION_CALIBRATION_SELECTION_END
            if station_mode
            else TEMPORAL_SPLITS["validation"][1]
        ),
        "audit_from": (
            DEFAULT_STATION_CALIBRATION_AUDIT_START if station_mode else None
        ),
        "audit_through": TEMPORAL_SPLITS["validation"][1] if station_mode else None,
        "audit_used_for_selection": False if station_mode else None,
        "maximum_input_time": np.datetime_as_string(
            verification_times.max(), unit="h"
        ),
        "issue_stride_hours": issue_stride_hours,
        "complete_at_configured_stride": True,
        "sample_cap": None,
        "development_basins": len(stations),
        "issue_samples": len(station_values),
        "weighting": weighting,
        "minimum_samples": minimum_samples,
        "minimum_basins": minimum_basins,
        "selection_policy": selection_policy,
        "selected_leads": [
            lead
            for lead, selected in zip(
                selection.calibrator.lead_hours,
                selection.calibrator.calibrated_by_lead,
                strict=True,
            )
            if selected
        ],
        "selected_candidate_by_lead": {
            str(int(row.lead_hours)): str(row.selected_candidate)
            for row in selection.diagnostics.itertuples(index=False)
        },
        "calibrator": str(calibrator_path),
        "outputs": {
            "selection_diagnostics": str(diagnostics_path),
            "candidate_diagnostics": str(candidate_diagnostics_path),
            "audit_diagnostics": (
                None
                if audit_diagnostics_path is None
                else str(audit_diagnostics_path)
            ),
            "validation_per_basin": str(per_basin_path),
            "validation_summary": str(summary_path),
        },
    }
    _write_json(metadata_path, metadata)
    del model, scaler, predictions, observations, verification_times, target_mask
    gc.collect()
    _release_device_cache(runtime_device)
    return per_basin, summary


def run_validation_calibration_suite(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    calibration_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
    modes: tuple[GaugeMode, ...] = ("gauged", "ungauged"),
    folds: tuple[int, ...] = tuple(range(10)),
    seed: int = 110,
    device: str | None = None,
    issue_stride_hours: int = DEFAULT_ISSUE_STRIDE_HOURS,
    evaluation_batch_size: int = 256,
    station_chunk_size: int = DEFAULT_STATION_CHUNK_SIZE,
    weighting: CalibrationWeighting = "basin_balanced",
    minimum_samples: int = 100,
    minimum_basins: int = 3,
    minimum_pairs_per_basin: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    calibration_mode: CalibrationMode = "global_affine",
    candidate_pool: CalibrationCandidatePool = "fixed",
    station_bias_shrinkages: tuple[float, ...] = STATION_BIAS_SHRINKAGES,
    moment_minimum_basin_samples: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    point_skill_guard: bool = True,
    point_guard_minimum_pairs: int = DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    minimum_kge_improvement: float = 0.0,
    nse_noninferiority_tolerance: float = 0.0,
    rmse_noninferiority_tolerance_mm_h: float = 0.0,
    mae_noninferiority_tolerance_mm_h: float = 0.0,
    pinball_noninferiority_tolerance: float = 0.0,
) -> pd.DataFrame:
    """Fit selected jobs sequentially and write one combined validation summary."""

    unknown = sorted(set(modes).difference({"gauged", "ungauged"}))
    if unknown or not modes:
        raise ValueError(f"invalid calibration modes: {unknown}")
    if calibration_mode == "gauged_station_bias" and modes != ("gauged",):
        raise ValueError(
            "gauged_station_bias calibration requires modes=('gauged',) only."
        )
    if len(folds) != len(set(folds)) or any(
        isinstance(fold, bool) or fold not in range(10) for fold in folds
    ):
        raise ValueError("folds must be unique integers from 0 through 9.")
    project = Path(project_root).expanduser().resolve()
    resolved_checkpoint_root = resolve_mfgap_checkpoint_root(
        project, checkpoint_root
    )
    root = (
        project / DEFAULT_CALIBRATION_ROOT
        if calibration_root is None
        else Path(calibration_root).expanduser().resolve()
    )
    jobs: list[tuple[GaugeMode, int | None]] = []
    if "gauged" in modes:
        jobs.append(("gauged", None))
    if "ungauged" in modes:
        jobs.extend(("ungauged", fold) for fold in folds)
    summaries: list[pd.DataFrame] = []
    for mode, fold in jobs:
        print(
            f"CALIBRATION {mode}"
            + ("" if fold is None else f" fold {fold}"),
            flush=True,
        )
        _, summary = run_validation_calibration_job(
            project_root=project,
            camels_root=camels_root,
            calibration_root=root,
            checkpoint_root=resolved_checkpoint_root,
            gauge_mode=mode,
            held_out_fold=fold,
            seed=seed,
            device=device,
            issue_stride_hours=issue_stride_hours,
            evaluation_batch_size=evaluation_batch_size,
            station_chunk_size=station_chunk_size,
            weighting=weighting,
            minimum_samples=minimum_samples,
            minimum_basins=minimum_basins,
            minimum_pairs_per_basin=minimum_pairs_per_basin,
            calibration_mode=calibration_mode,
            candidate_pool=candidate_pool,
            station_bias_shrinkages=station_bias_shrinkages,
            moment_minimum_basin_samples=moment_minimum_basin_samples,
            point_skill_guard=point_skill_guard,
            point_guard_minimum_pairs=point_guard_minimum_pairs,
            minimum_kge_improvement=minimum_kge_improvement,
            nse_noninferiority_tolerance=nse_noninferiority_tolerance,
            rmse_noninferiority_tolerance_mm_h=(
                rmse_noninferiority_tolerance_mm_h
            ),
            mae_noninferiority_tolerance_mm_h=(
                mae_noninferiority_tolerance_mm_h
            ),
            pinball_noninferiority_tolerance=(
                pinball_noninferiority_tolerance
            ),
        )
        summaries.append(summary)
        combined = pd.concat(summaries, ignore_index=True)
        root.mkdir(parents=True, exist_ok=True)
        combined.to_csv(root / "validation_summary_all_jobs.csv", index=False)
    return pd.concat(summaries, ignore_index=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--camels-root", type=Path, default=DEFAULT_CAMELS_H_ROOT)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_MFGAP_CHECKPOINT_ROOT,
        help=(
            "MFGAP-X checkpoint root. Relative paths are resolved from "
            "--project-root."
        ),
    )
    parser.add_argument("--calibration-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("both", "gauged", "ungauged"), default="both")
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument(
        "--issue-stride-hours", type=int, default=DEFAULT_ISSUE_STRIDE_HOURS
    )
    parser.add_argument("--evaluation-batch-size", type=int, default=256)
    parser.add_argument(
        "--station-chunk-size", type=int, default=DEFAULT_STATION_CHUNK_SIZE
    )
    parser.add_argument(
        "--weighting",
        choices=("basin_balanced", "basin_balanced_nse"),
        default="basin_balanced",
    )
    parser.add_argument("--minimum-samples", type=int, default=100)
    parser.add_argument("--minimum-basins", type=int, default=3)
    parser.add_argument(
        "--minimum-pairs-per-basin",
        type=int,
        default=DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    )
    parser.add_argument(
        "--calibration-mode",
        choices=("global_affine", "gauged_station_bias"),
        default="global_affine",
        help=(
            "Keep the legacy global affine pool (default), or explicitly fit "
            "gauged-only station-by-lead bias offsets with a held-back "
            "2013--2014 audit."
        ),
    )
    parser.add_argument(
        "--candidate-pool",
        choices=("fixed", "positive_ols_only"),
        default="fixed",
        help=(
            "Fixed preregistered OLS/bias/moment candidate pool (default), "
            "or the legacy positive-OLS candidate alone."
        ),
    )
    parser.add_argument(
        "--moment-minimum-basin-samples",
        type=int,
        default=DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    )
    parser.add_argument(
        "--point-skill-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require better KGE and non-inferior NSE/RMSE/MAE/pinball on the "
            "selection block: 2011--2014 for global affine or 2011--2012 "
            "for gauged station bias (enabled by default)."
        ),
    )
    parser.add_argument(
        "--point-guard-minimum-pairs",
        type=int,
        default=DEFAULT_CALIBRATION_MINIMUM_PAIRS,
    )
    parser.add_argument("--minimum-kge-improvement", type=float, default=0.0)
    parser.add_argument("--nse-noninferiority-tolerance", type=float, default=0.0)
    parser.add_argument(
        "--rmse-noninferiority-tolerance-mm-h", type=float, default=0.0
    )
    parser.add_argument(
        "--mae-noninferiority-tolerance-mm-h", type=float, default=0.0
    )
    parser.add_argument(
        "--pinball-noninferiority-tolerance", type=float, default=0.0
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    modes: tuple[GaugeMode, ...] = (
        ("gauged", "ungauged")
        if args.mode == "both"
        else (args.mode,)
    )
    summary = run_validation_calibration_suite(
        project_root=args.project_root,
        camels_root=args.camels_root,
        calibration_root=args.calibration_root,
        checkpoint_root=args.checkpoint_root,
        modes=modes,
        folds=tuple(args.folds),
        seed=args.seed,
        device=args.device,
        issue_stride_hours=args.issue_stride_hours,
        evaluation_batch_size=args.evaluation_batch_size,
        station_chunk_size=args.station_chunk_size,
        weighting=args.weighting,
        minimum_samples=args.minimum_samples,
        minimum_basins=args.minimum_basins,
        minimum_pairs_per_basin=args.minimum_pairs_per_basin,
        calibration_mode=args.calibration_mode,
        candidate_pool=args.candidate_pool,
        moment_minimum_basin_samples=args.moment_minimum_basin_samples,
        point_skill_guard=args.point_skill_guard,
        point_guard_minimum_pairs=args.point_guard_minimum_pairs,
        minimum_kge_improvement=args.minimum_kge_improvement,
        nse_noninferiority_tolerance=args.nse_noninferiority_tolerance,
        rmse_noninferiority_tolerance_mm_h=(
            args.rmse_noninferiority_tolerance_mm_h
        ),
        mae_noninferiority_tolerance_mm_h=(
            args.mae_noninferiority_tolerance_mm_h
        ),
        pinball_noninferiority_tolerance=(
            args.pinball_noninferiority_tolerance
        ),
    )
    columns = [
        "gauge_mode",
        "held_out_fold",
        "block",
        "variant",
        "lead_hours",
        "n_basins",
        "median_nse",
        "median_mean_crps_mm_h",
        "median_coverage_90",
    ]
    print(summary.loc[:, columns].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_CALIBRATION_ROOT",
    "calibration_job_directory",
    "run_validation_calibration_job",
    "run_validation_calibration_suite",
]
