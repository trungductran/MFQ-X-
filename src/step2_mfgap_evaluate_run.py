"""Evaluate the completed one-seed MFGAP-X development suite.

The runner evaluates one gauged model and ten spatially held-out ungauged
models over 2015--2025.  Both experiments use a daily (24 h) issue cycle,
the same 39 direct leads, and observed NLDAS future forcing.  The latter is an
oracle/perfect-forcing experiment rather than an operational forecast.

Evaluation is deliberately station-chunked.  Quantile prediction tables are
discarded after each chunk once basin-level point and probabilistic metrics
have been calculated, so pooling ten outer folds never requires retaining the
full CONUS prediction table in memory.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
import gc
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .paths import CAMELSH_ROOT

from .analysis_cohort import analysis_cohort_mask
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_data import HESS_STATIC_ATTRIBUTES, load_camels_v2_attributes
from .step2_lstm_evaluation import (
    per_basin_metrics,
    point_metrics,
    summarize_basin_metrics,
)
from .step2_lstm_training import HESSScaler
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_calibration import (
    DEFAULT_CALIBRATION_FIT_END,
    DEFAULT_CALIBRATION_SCORE_START,
    DEFAULT_STATION_CALIBRATION_AUDIT_START,
    DEFAULT_STATION_CALIBRATION_SELECTION_END,
    FrozenQuantileCalibrator,
    StationLeadOffsetQuantileCalibrator,
    load_quantile_calibrator,
)
from .step2_mfgap_evaluation import (
    MFGAPEvaluationTables,
    evaluate_gauged_mfgapx,
    evaluate_ungauged_mfgapx,
    load_mfgap_checkpoint,
    probabilistic_per_basin_metrics,
    quantile_prediction_column,
    summarize_probabilistic_metrics,
)
from .step2_mfgap_paths import (
    DEFAULT_MFGAP_CHECKPOINT_ROOT,
    resolve_mfgap_checkpoint_root,
)
from .step2_mfgap_training import GaugeMode
from .step2_model import HydroModelConfig, LEAD_HOURS, MFGAPX


DEFAULT_CAMELS_H_ROOT = CAMELSH_ROOT
DEFAULT_ISSUE_STRIDE_HOURS = 24
DEFAULT_MINIMUM_PAIRS = 365
DEFAULT_STATION_CHUNK_SIZE = 16


def _boolean_series(values: pd.Series, *, name: str) -> pd.Series:
    """Parse a manifest Boolean column without treating ``"False"`` as true."""

    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "1": True, "false": False, "0": False}
    invalid = normalized[~normalized.isin(mapping)].drop_duplicates().tolist()
    if invalid:
        raise ValueError(f"{name} contains invalid Boolean values: {invalid[:10]}")
    return normalized.map(mapping).astype(bool)


def _load_manifest(project: Path) -> pd.DataFrame:
    path = project / "Results" / "step2_spatial_folds.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"station_id": "string"})
    required = {
        "station_id",
        "spatial_fold",
        "training_eligible",
        "test_reportable",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    frame["station_id"] = frame["station_id"].str.strip().str.zfill(8)
    if frame["station_id"].isna().any() or frame["station_id"].duplicated().any():
        raise ValueError("fold manifest station IDs must be present and unique.")
    frame["spatial_fold"] = pd.to_numeric(
        frame["spatial_fold"], errors="raise"
    ).astype(int)
    if sorted(frame["spatial_fold"].unique().tolist()) != list(range(10)):
        raise ValueError("spatial folds must be numbered 0 through 9.")
    frame["training_eligible"] = _boolean_series(
        frame["training_eligible"], name="training_eligible"
    )
    frame["test_reportable"] = _boolean_series(
        frame["test_reportable"], name="test_reportable"
    )
    return frame


def _test_station_ids(
    manifest: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
) -> list[str]:
    """Return only manifest-approved test basins for one checkpoint."""

    common_cohort = analysis_cohort_mask(manifest)
    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged evaluation must not set held_out_fold.")
        keep = common_cohort
    elif gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged evaluation requires held_out_fold 0 through 9.")
        keep = common_cohort & (manifest["spatial_fold"] == held_out_fold)
    else:  # pragma: no cover - GaugeMode constrains callers
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    stations = manifest.loc[keep, "station_id"].tolist()
    if not stations:
        raise ValueError("no reportable test basins remain for this checkpoint.")
    return stations


def _chunks(values: Sequence[str], size: int) -> Iterator[list[str]]:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("station_chunk_size must be a positive integer.")
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


def _restore_model_config(payload: dict[str, Any]) -> HydroModelConfig:
    """Restore tuple-valued dataclass fields serialized to JSON arrays."""

    values = dict(payload)
    for name in ("lead_hours", "quantiles"):
        if name in values:
            values[name] = tuple(values[name])
    if "frequency_steps" in values:
        values["frequency_steps"] = tuple(
            (str(name), int(step)) for name, step in values["frequency_steps"]
        )
    config = HydroModelConfig(**values)
    if tuple(config.lead_hours) != LEAD_HOURS:
        raise ValueError("checkpoint does not use the required 39-lead schedule.")
    if config.static_dim != len(HESS_STATIC_ATTRIBUTES):
        raise ValueError("checkpoint static dimension differs from the active profile.")
    if config.use_nwm_prior:
        raise ValueError("development checkpoints must not enable the unavailable NWM prior.")
    return config


def _checkpoint_directory(
    checkpoints: Path,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
) -> Path:
    if gauge_mode == "gauged":
        return checkpoints / "gauged" / f"seed_{seed}"
    return checkpoints / "ungauged" / f"fold_{held_out_fold}" / f"seed_{seed}"


def _calibration_directory(
    calibration_root: Path,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
) -> Path:
    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged calibration must not set held_out_fold.")
        return calibration_root / "gauged" / f"seed_{seed}"
    if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
        raise ValueError("ungauged calibration requires held_out_fold 0 through 9.")
    return calibration_root / "ungauged" / f"fold_{held_out_fold}" / f"seed_{seed}"


def _load_frozen_calibrator(
    calibration_root: Path,
    checkpoint_directory: Path,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
) -> tuple[FrozenQuantileCalibrator, dict[str, Any], Path]:
    """Load and audit one calibrator before any test predictions are used."""

    directory = _calibration_directory(
        calibration_root,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    calibrator_path = directory / "calibrator.json"
    metadata_path = directory / "calibration_metadata.json"
    missing = [
        str(path) for path in (calibrator_path, metadata_path) if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"frozen calibration artifacts are missing: {missing}")
    calibrator = load_quantile_calibrator(calibrator_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("status") != "frozen_validation_only":
        raise ValueError("calibration metadata is not frozen validation-only.")
    calibration_mode = metadata.get("calibration_mode", "global_affine")
    expected = {
        "gauge_mode": gauge_mode,
        "held_out_fold": held_out_fold,
        "seed": seed,
        "fit_through": DEFAULT_CALIBRATION_FIT_END,
        "selection_from": DEFAULT_CALIBRATION_SCORE_START,
    }
    mismatched = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatched:
        raise ValueError(f"calibration metadata does not match test job: {mismatched}")
    if metadata.get("validation_period") != list(TEMPORAL_SPLITS["validation"]):
        raise ValueError("calibration metadata does not use the project validation period.")
    if isinstance(calibrator, StationLeadOffsetQuantileCalibrator):
        if calibration_mode != "gauged_station_bias" or gauge_mode != "gauged":
            raise ValueError(
                "station offset calibration is valid only for an explicitly "
                "gauged_station_bias gauged job."
            )
        station_expected = {
            "selection_through": DEFAULT_STATION_CALIBRATION_SELECTION_END,
            "audit_from": DEFAULT_STATION_CALIBRATION_AUDIT_START,
            "audit_through": TEMPORAL_SPLITS["validation"][1],
            "audit_used_for_selection": False,
        }
        station_mismatch = {
            key: (metadata.get(key), value)
            for key, value in station_expected.items()
            if metadata.get(key) != value
        }
        if station_mismatch:
            raise ValueError(
                "station calibration metadata violates the reserved audit split: "
                f"{station_mismatch}"
            )
    elif calibration_mode != "global_affine":
        raise ValueError("global calibrator metadata has an incompatible mode.")
    maximum_input = pd.Timestamp(metadata.get("maximum_input_time"))
    selection_through = pd.Timestamp(metadata.get("selection_through"))
    validation_end = pd.Timestamp(TEMPORAL_SPLITS["validation"][1])
    if (
        pd.isna(maximum_input)
        or pd.isna(selection_through)
        or maximum_input > validation_end
        or selection_through > validation_end
    ):
        raise ValueError("frozen calibration metadata contains post-2014 data.")
    if calibrator.fit_end is not None and pd.Timestamp(
        calibrator.fit_end
    ) > pd.Timestamp(DEFAULT_CALIBRATION_FIT_END):
        raise ValueError("calibrator coefficients were fitted after 2010.")
    if calibrator.lead_hours != LEAD_HOURS:
        raise ValueError("calibrator does not use the required 39-lead schedule.")
    recorded_checkpoint = Path(str(metadata.get("checkpoint", ""))).expanduser()
    if recorded_checkpoint.resolve() != (checkpoint_directory / "best.pt").resolve():
        raise ValueError("calibrator was frozen for a different checkpoint.")
    return calibrator, metadata, directory


def _apply_frozen_calibrator(
    predictions: pd.DataFrame,
    calibrator: FrozenQuantileCalibrator,
    scaler: HESSScaler,
    *,
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """Return a calibrated physical-unit copy without mutating raw predictions."""

    levels = tuple(float(value) for value in quantiles)
    quantile_columns = [quantile_prediction_column(value) for value in levels]
    required = {"experiment", "lead_hours", "prediction_mm_h", *quantile_columns}
    if isinstance(calibrator, StationLeadOffsetQuantileCalibrator):
        required.add("station_id")
    missing = required.difference(predictions.columns)
    if missing:
        raise KeyError(f"prediction table is missing calibration fields: {sorted(missing)}")
    result = predictions.copy(deep=True)
    leads = pd.to_numeric(result["lead_hours"], errors="raise").to_numpy(dtype=int)
    position = {lead: index for index, lead in enumerate(calibrator.lead_hours)}
    unknown = sorted(set(leads).difference(position))
    if unknown:
        raise ValueError(f"prediction table contains unconfigured leads: {unknown}")
    indices = np.asarray([position[int(lead)] for lead in leads], dtype=np.int64)
    physical = result[quantile_columns].to_numpy(dtype=np.float64)
    standardized = (physical - scaler.target_mean) / scaler.target_std
    if isinstance(calibrator, StationLeadOffsetQuantileCalibrator):
        station_lookup = {
            station: index for index, station in enumerate(calibrator.station_ids)
        }
        stations = result["station_id"].astype(str).str.zfill(8).to_numpy()
        row_offsets = np.zeros(len(result), dtype=np.float64)
        known = np.asarray([station in station_lookup for station in stations])
        if known.any():
            station_indices = np.asarray(
                [station_lookup[station] for station in stations[known]],
                dtype=np.int64,
            )
            all_offsets = np.asarray(calibrator.offset, dtype=np.float64)
            row_offsets[known] = all_offsets[station_indices, indices[known]]
        transformed_standardized = standardized + row_offsets[:, None]
        suffix = "_station_bias_calibrated"
        calibration_label = "frozen_gauged_station_bias"
    else:
        scale = np.asarray(calibrator.scale, dtype=np.float64)[indices, None]
        offset = np.asarray(calibrator.offset, dtype=np.float64)[indices, None]
        transformed_standardized = scale * standardized + offset
        suffix = "_affine_calibrated"
        calibration_label = "frozen_validation_affine"
    transformed = transformed_standardized * scaler.target_std
    transformed += scaler.target_mean
    if np.any(np.diff(transformed, axis=1) < -1e-8):
        raise RuntimeError("frozen calibration produced crossing quantiles.")
    # Calibration is evaluated in float64. Promote the destination columns
    # before assignment so pandas does not silently coerce into their original
    # float32 dtype (and so future pandas releases do not reject the write).
    result[quantile_columns] = result[quantile_columns].astype(np.float64)
    result.loc[:, quantile_columns] = transformed
    median_index = next(
        index
        for index, value in enumerate(levels)
        if np.isclose(value, 0.5, rtol=0.0, atol=1e-8)
    )
    result["prediction_mm_h"] = transformed[:, median_index]
    result["experiment"] = result["experiment"].astype(str) + suffix
    result["calibration"] = calibration_label
    return result


def _load_checkpoint_model(
    directory: Path,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    device: torch.device,
) -> tuple[MFGAPX, HESSScaler, dict[str, Any], dict[str, Any]]:
    """Load and cross-check one completed model, scaler, and run manifest."""

    required = ("best.pt", "completion.json", "run_config.json", "scaler.json")
    absent = [name for name in required if not (directory / name).is_file()]
    if absent:
        raise FileNotFoundError(
            f"incomplete MFGAP-X checkpoint {directory}: missing {absent}"
        )
    run = json.loads((directory / "run_config.json").read_text())
    completion = json.loads((directory / "completion.json").read_text())
    if run.get("mode") != gauge_mode or completion.get("gauge_mode") != gauge_mode:
        raise ValueError(f"checkpoint gauge mode metadata is inconsistent in {directory}.")
    if run.get("held_out_fold") != held_out_fold or completion.get(
        "held_out_fold"
    ) != held_out_fold:
        raise ValueError(f"checkpoint outer-fold metadata is inconsistent in {directory}.")
    if completion.get("status") != "complete":
        raise ValueError(f"checkpoint is not marked complete in {directory}.")
    development = run.get("development_run", {})
    expected_epochs = int(development.get("epochs", 30))
    if int(completion.get("final_epoch", -1)) < expected_epochs:
        raise ValueError(f"checkpoint did not finish {expected_epochs} epochs: {directory}.")
    if tuple(run.get("static_attributes", ())) != tuple(HESS_STATIC_ATTRIBUTES):
        raise ValueError("checkpoint static attributes differ from the active profile.")
    config = _restore_model_config(run["architecture"])
    model = MFGAPX(config)
    checkpoint = load_mfgap_checkpoint(
        model,
        directory / "best.pt",
        gauge_mode=gauge_mode,
        device=device,
    )
    scaler = HESSScaler.from_json(directory / "scaler.json")
    if len(scaler.static_mean) != len(HESS_STATIC_ATTRIBUTES):
        raise ValueError("checkpoint scaler differs from the active static profile.")
    return model, scaler, run, {**completion, **checkpoint}


def _validate_completed_suite(checkpoints: Path, *, seed: int) -> None:
    """Fail before inference unless every requested checkpoint artifact exists."""

    missing: list[str] = []
    jobs: list[tuple[GaugeMode, int | None]] = [("gauged", None)]
    jobs.extend(("ungauged", fold) for fold in range(10))
    for mode, fold in jobs:
        directory = _checkpoint_directory(
            checkpoints,
            gauge_mode=mode,
            held_out_fold=fold,
            seed=seed,
        )
        for filename in ("best.pt", "completion.json", "run_config.json", "scaler.json"):
            if not (directory / filename).is_file():
                missing.append(str(directory / filename))
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:20])
        suffix = f"\n  ... and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise FileNotFoundError(
            "MFGAP-X evaluation requires the completed 11-job suite; missing:\n"
            f"{preview}{suffix}"
        )


def _release_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _mode_lstm_predictions(
    predictions: pd.DataFrame,
    gauge_mode: GaugeMode,
) -> pd.DataFrame:
    """Select one LSTM experiment from an optional combined prediction table."""

    frame = predictions
    if "gauge_mode" in frame:
        frame = frame.loc[frame["gauge_mode"].astype(str) == gauge_mode]
    elif "experiment" in frame:
        expected = (
            "gauged_direct_multilead"
            if gauge_mode == "gauged"
            else "ungauged_observed_forcing"
        )
        frame = frame.loc[frame["experiment"].astype(str) == expected]
    if frame.empty:
        raise ValueError(f"LSTM predictions contain no {gauge_mode} rows.")
    return frame.copy()


def join_lstm_mfgap_common_support(
    mfgap_predictions: pd.DataFrame,
    lstm_predictions: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
) -> pd.DataFrame:
    """Join the two models on exact issue/verification support.

    Gauged direct forecasts are joined on station, issue, verification time,
    and lead.  The ungauged LSTM is a compact lead-invariant simulation, so it
    is joined on station and verification time while retaining the MFGAP-X
    issue and lead labels.
    """

    required_mfgap = {
        "station_id",
        "issue_time",
        "verification_time",
        "lead_hours",
        "prediction_mm_h",
        "observation_mm_h",
        "valid_pair",
    }
    missing = required_mfgap.difference(mfgap_predictions.columns)
    if missing:
        raise KeyError(f"MFGAP-X predictions are missing columns: {sorted(missing)}")
    lstm = _mode_lstm_predictions(lstm_predictions, gauge_mode)
    required_lstm = {
        "station_id",
        "verification_time",
        "prediction_mm_h",
        "observation_mm_h",
        "valid_pair",
    }
    missing = required_lstm.difference(lstm.columns)
    if missing:
        raise KeyError(f"LSTM predictions are missing columns: {sorted(missing)}")

    left = mfgap_predictions.copy()
    left["station_id"] = left["station_id"].astype(str).str.zfill(8)
    lstm["station_id"] = lstm["station_id"].astype(str).str.zfill(8)
    for column in ("issue_time", "verification_time"):
        left[column] = pd.to_datetime(left[column], errors="raise")
        if column in lstm:
            lstm[column] = pd.to_datetime(lstm[column], errors="raise")

    direct_keys = ["station_id", "issue_time", "verification_time", "lead_hours"]
    if left.duplicated(direct_keys).any():
        raise ValueError("MFGAP-X direct prediction keys are not unique.")

    if gauge_mode == "gauged":
        required_direct = {"issue_time", "lead_hours"}
        missing = required_direct.difference(lstm.columns)
        if missing:
            raise KeyError(
                f"gauged LSTM predictions are missing columns: {sorted(missing)}"
            )
        keys = direct_keys
    elif gauge_mode == "ungauged":
        keys = ["station_id", "verification_time"]
    else:  # pragma: no cover - GaugeMode constrains callers
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    if lstm.duplicated(keys).any():
        raise ValueError(
            f"{gauge_mode} LSTM prediction keys are not unique on {keys}."
        )

    left_columns = [
        *keys,
        *(["issue_time", "lead_hours"] if gauge_mode == "ungauged" else []),
        "prediction_mm_h",
        "observation_mm_h",
        "valid_pair",
    ]
    joined = left.loc[:, left_columns].merge(
        lstm.loc[
            :,
            [*keys, "prediction_mm_h", "observation_mm_h", "valid_pair"],
        ],
        on=keys,
        how="inner",
        validate="one_to_one" if gauge_mode == "gauged" else "many_to_one",
        suffixes=("_mfgap", "_lstm"),
    )
    if joined.empty:
        raise ValueError("LSTM and MFGAP-X prediction supports do not overlap.")
    both_observed = (
        np.isfinite(joined["observation_mm_h_mfgap"])
        & np.isfinite(joined["observation_mm_h_lstm"])
    )
    if both_observed.any() and not np.allclose(
        joined.loc[both_observed, "observation_mm_h_mfgap"],
        joined.loc[both_observed, "observation_mm_h_lstm"],
        rtol=1e-5,
        atol=1e-7,
    ):
        raise ValueError("joined LSTM and MFGAP-X observations disagree.")
    joined["observation_mm_h"] = joined["observation_mm_h_mfgap"]
    joined["both_valid"] = (
        joined["valid_pair_mfgap"].astype(bool)
        & joined["valid_pair_lstm"].astype(bool)
        & both_observed
        & np.isfinite(joined["prediction_mm_h_mfgap"])
        & np.isfinite(joined["prediction_mm_h_lstm"])
    )
    joined.insert(0, "gauge_mode", gauge_mode)
    return joined


def paired_support_per_basin_metrics(joined: pd.DataFrame) -> pd.DataFrame:
    """Calculate both point forecasts on exactly the same valid pairs."""

    required = {
        "gauge_mode",
        "station_id",
        "lead_hours",
        "observation_mm_h",
        "prediction_mm_h_mfgap",
        "prediction_mm_h_lstm",
        "both_valid",
    }
    missing = required.difference(joined.columns)
    if missing:
        raise KeyError(f"joined predictions are missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    grouped = joined.groupby(
        ["gauge_mode", "station_id", "lead_hours"],
        sort=True,
        observed=True,
    )
    for (mode, station, lead), frame in grouped:
        keep = frame["both_valid"].to_numpy(dtype=bool)
        observed = frame.loc[keep, "observation_mm_h"].to_numpy(dtype=np.float64)
        mfgap = point_metrics(
            observed,
            frame.loc[keep, "prediction_mm_h_mfgap"].to_numpy(dtype=np.float64),
        )
        lstm = point_metrics(
            observed,
            frame.loc[keep, "prediction_mm_h_lstm"].to_numpy(dtype=np.float64),
        )
        row: dict[str, Any] = {
            "gauge_mode": mode,
            "station_id": str(station).zfill(8),
            "lead_hours": int(lead),
            "n": int(mfgap["n"]),
        }
        for name in ("nse", "kge", "rmse_mm_h", "mae_mm_h", "bias_mm_h"):
            row[f"mfgap_{name}"] = mfgap[name]
            row[f"lstm_{name}"] = lstm[name]
        row["mfgap_minus_lstm_nse"] = mfgap["nse"] - lstm["nse"]
        row["mfgap_minus_lstm_kge"] = mfgap["kge"] - lstm["kge"]
        row["lstm_minus_mfgap_rmse_mm_h"] = (
            lstm["rmse_mm_h"] - mfgap["rmse_mm_h"]
        )
        row["lstm_minus_mfgap_mae_mm_h"] = (
            lstm["mae_mm_h"] - mfgap["mae_mm_h"]
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["gauge_mode", "station_id", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def summarize_paired_support(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize positive-as-MFGAP-better paired basin improvements."""

    improvement_columns = (
        "mfgap_minus_lstm_nse",
        "mfgap_minus_lstm_kge",
        "lstm_minus_mfgap_rmse_mm_h",
        "lstm_minus_mfgap_mae_mm_h",
    )
    required = {"gauge_mode", "lead_hours", "station_id", "n", *improvement_columns}
    missing = required.difference(metrics.columns)
    if missing:
        raise KeyError(f"paired metrics are missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for (mode, lead), frame in metrics.groupby(
        ["gauge_mode", "lead_hours"], sort=True, observed=True
    ):
        row: dict[str, Any] = {
            "gauge_mode": mode,
            "lead_hours": int(lead),
            "n_basins": int(len(frame)),
            "n_observations": int(frame["n"].sum()),
        }
        for name in improvement_columns:
            values = frame[name].to_numpy(dtype=np.float64)
            values = values[np.isfinite(values)]
            row[f"median_{name}"] = float(np.median(values)) if len(values) else np.nan
            row[f"fraction_{name}_positive"] = (
                float(np.mean(values > 0)) if len(values) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["gauge_mode", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _lstm_prediction_columns(gauge_mode: GaugeMode) -> tuple[str, ...]:
    common = (
        "station_id",
        "verification_time",
        "prediction_mm_h",
        "observation_mm_h",
        "valid_pair",
    )
    if gauge_mode == "gauged":
        return (*common, "issue_time", "lead_hours")
    if gauge_mode == "ungauged":
        return common
    raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")


def _prediction_discriminator(columns: Sequence[str]) -> str:
    if "gauge_mode" in columns:
        return "gauge_mode"
    if "experiment" in columns:
        return "experiment"
    raise KeyError(
        "LSTM predictions require a gauge_mode or experiment column so gauged "
        "and ungauged rows cannot be mixed."
    )


def _discriminator_value(column: str, gauge_mode: GaugeMode) -> str:
    if column == "gauge_mode":
        return gauge_mode
    return (
        "gauged_direct_multilead"
        if gauge_mode == "gauged"
        else "ungauged_observed_forcing"
    )


def _read_lstm_parquet_chunk(
    path: Path,
    *,
    gauge_mode: GaugeMode,
    station_ids: Sequence[str],
) -> pd.DataFrame:
    """Push gauge/station filters into PyArrow and read only needed columns."""

    import pyarrow as pa
    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    schema_names = tuple(dataset.schema.names)
    required = _lstm_prediction_columns(gauge_mode)
    missing = sorted(set(required).difference(schema_names))
    if missing:
        raise KeyError(f"LSTM Parquet is missing columns: {missing}")
    discriminator = _prediction_discriminator(schema_names)
    read_columns = list(dict.fromkeys((*required, discriminator)))

    station_type = dataset.schema.field("station_id").type
    normalized = [str(value).zfill(8) for value in station_ids]
    if pa.types.is_integer(station_type):
        station_values: list[str | int] = [int(value) for value in normalized]
    elif (
        pa.types.is_string(station_type)
        or pa.types.is_large_string(station_type)
        or pa.types.is_dictionary(station_type)
    ):
        station_values = normalized
    else:
        raise TypeError(
            "LSTM Parquet station_id must use a string, dictionary, or integer type."
        )
    predicate = ds.field("station_id").isin(station_values)
    predicate &= ds.field(discriminator) == _discriminator_value(
        discriminator, gauge_mode
    )
    table = dataset.to_table(columns=read_columns, filter=predicate)
    frame = table.to_pandas()
    if "gauge_mode" not in frame:
        frame["gauge_mode"] = gauge_mode
    return frame


def _read_lstm_csv_chunk(
    path: Path,
    *,
    gauge_mode: GaugeMode,
    station_ids: Sequence[str],
    rows_per_chunk: int = 250_000,
) -> pd.DataFrame:
    """Bound CSV memory by scanning it in chunks.

    Parquet is strongly preferred for large predictions because its filters
    are pushed down. CSV remains supported without loading the entire table,
    though each requested station chunk requires a sequential file scan.
    """

    header = pd.read_csv(path, nrows=0).columns.tolist()
    required = _lstm_prediction_columns(gauge_mode)
    missing = sorted(set(required).difference(header))
    if missing:
        raise KeyError(f"LSTM CSV is missing columns: {missing}")
    discriminator = _prediction_discriminator(header)
    read_columns = list(dict.fromkeys((*required, discriminator)))
    wanted = {str(value).zfill(8) for value in station_ids}
    expected = _discriminator_value(discriminator, gauge_mode)
    parts: list[pd.DataFrame] = []
    reader = pd.read_csv(
        path,
        usecols=read_columns,
        dtype={"station_id": "string"},
        chunksize=rows_per_chunk,
    )
    for raw in reader:
        station = raw["station_id"].str.strip().str.zfill(8)
        keep = station.isin(wanted) & (raw[discriminator].astype(str) == expected)
        if keep.any():
            selected = raw.loc[keep].copy()
            selected["station_id"] = station.loc[keep]
            parts.append(selected)
    if not parts:
        return pd.DataFrame(columns=[*read_columns, "gauge_mode"])
    frame = pd.concat(parts, ignore_index=True)
    if "gauge_mode" not in frame:
        frame["gauge_mode"] = gauge_mode
    return frame


def read_lstm_prediction_chunk(
    path: str | Path,
    *,
    gauge_mode: GaugeMode,
    station_ids: Sequence[str],
) -> pd.DataFrame:
    """Read only one mode/station chunk from a potentially very large table."""

    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    normalized = tuple(str(value).zfill(8) for value in station_ids)
    if not normalized or len(normalized) != len(set(normalized)):
        raise ValueError("station_ids must be non-empty and unique.")
    if source.is_dir() or source.suffix.lower() == ".parquet":
        return _read_lstm_parquet_chunk(
            source, gauge_mode=gauge_mode, station_ids=normalized
        )
    lower_name = source.name.lower()
    if lower_name.endswith(".csv") or lower_name.endswith(".csv.gz"):
        return _read_lstm_csv_chunk(
            source, gauge_mode=gauge_mode, station_ids=normalized
        )
    raise ValueError("LSTM prediction path must be CSV, CSV.GZ, or Parquet.")


def _find_lstm_predictions(results: Path, explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    candidates = (
        results / "step2_lstm_predictions.parquet",
        results / "step2_lstm_predictions.csv.gz",
        results / "step2_lstm_predictions.csv",
    )
    return next((path for path in candidates if path.exists()), None)


def _annotate_reportability(
    frame: pd.DataFrame,
    *,
    minimum_pairs: int,
    probabilistic: bool,
) -> pd.DataFrame:
    result = frame.copy()
    finite_column = "mean_crps_mm_h" if probabilistic else "nse"
    result["metric_reportable"] = (
        (pd.to_numeric(result["n"], errors="coerce") >= minimum_pairs)
        & np.isfinite(pd.to_numeric(result[finite_column], errors="coerce"))
    )
    return result


def _summarize_point_suite(per_basin: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for mode, frame in per_basin.groupby("gauge_mode", sort=False, observed=True):
        summary = summarize_basin_metrics(frame)
        summary.insert(1, "gauge_mode", mode)
        parts.append(summary)
    if not parts:
        raise ValueError("no reportable point metrics are available to summarize.")
    return pd.concat(parts, ignore_index=True).sort_values(
        ["gauge_mode", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _summarize_probabilistic_suite(per_basin: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for mode, frame in per_basin.groupby("gauge_mode", sort=False, observed=True):
        summary = summarize_probabilistic_metrics(frame)
        summary.insert(1, "gauge_mode", mode)
        parts.append(summary)
    if not parts:
        raise ValueError("no reportable probabilistic metrics are available to summarize.")
    return pd.concat(parts, ignore_index=True).sort_values(
        ["gauge_mode", "lead_hours"], kind="stable"
    ).reset_index(drop=True)


def _save_performance_figure(
    point_summary: pd.DataFrame,
    probabilistic_summary: pd.DataFrame,
    destination: Path,
) -> None:
    colors = {
        "gauged": "#7B3329",
        "ungauged": "#D69A3A",
    }
    labels = {
        "gauged": "Gauged direct",
        "ungauged": "Ungauged direct",
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    panels = (
        (axes[0, 0], point_summary, "nse", "Median basin NSE [-]", None),
        (axes[0, 1], point_summary, "kge", "Median basin KGE [-]", None),
        (
            axes[1, 0],
            probabilistic_summary,
            "mean_crps_mm_h",
            "Median quantile-CRPS approximation [mm h⁻¹]",
            None,
        ),
        (
            axes[1, 1],
            probabilistic_summary,
            "coverage_90",
            "Median 90% interval coverage [-]",
            0.90,
        ),
    )
    for axis, source, metric, title, reference in panels:
        for mode, frame in source.groupby("gauge_mode", sort=False):
            ordered = frame.sort_values("lead_hours")
            x = ordered["lead_hours"].to_numpy()
            median = ordered[f"median_{metric}"].to_numpy(dtype=float)
            lower = ordered[f"q25_{metric}"].to_numpy(dtype=float)
            upper = ordered[f"q75_{metric}"].to_numpy(dtype=float)
            axis.plot(x, median, color=colors[mode], linewidth=2, label=labels[mode])
            axis.fill_between(x, lower, upper, color=colors[mode], alpha=0.15)
        if reference is not None:
            axis.axhline(reference, color="0.35", linewidth=1.0, linestyle="--")
        elif metric in {"nse", "kge"}:
            axis.axhline(0.0, color="0.45", linewidth=0.8, linestyle="--")
        axis.set_title(title)
        axis.set_xlabel("Lead time [h]")
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylabel("NSE [-]")
    axes[0, 1].set_ylabel("KGE [-]")
    axes[1, 0].set_ylabel("CRPS [mm h⁻¹]")
    axes[1, 1].set_ylabel("Coverage [-]")
    axes[0, 0].legend(frameon=False, fontsize=10)
    fig.suptitle("MFQ-X test performance, 2015–2025 (503 basins; daily issues)")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _resolve_device(requested: str | None) -> torch.device:
    if requested is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return device


def evaluate_development_suite(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    seed: int = 110,
    device: str | None = None,
    issue_stride_hours: int = DEFAULT_ISSUE_STRIDE_HOURS,
    evaluation_batch_size: int = 256,
    station_chunk_size: int = DEFAULT_STATION_CHUNK_SIZE,
    minimum_pairs_per_basin: int = DEFAULT_MINIMUM_PAIRS,
    lstm_predictions_path: str | Path | None = None,
    calibration_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate raw models and, optionally, frozen validation calibrators."""

    for name, value in (
        ("issue_stride_hours", issue_stride_hours),
        ("evaluation_batch_size", evaluation_batch_size),
        ("station_chunk_size", station_chunk_size),
        ("minimum_pairs_per_basin", minimum_pairs_per_basin),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    results = project / "Results"
    checkpoints = resolve_mfgap_checkpoint_root(project, checkpoint_root)
    _validate_completed_suite(checkpoints, seed=seed)
    manifest = _load_manifest(project)
    attributes = load_camels_v2_attributes(camels, manifest["station_id"])
    if attributes.shape != (len(manifest), len(HESS_STATIC_ATTRIBUTES)):
        raise ValueError("evaluation attribute profile differs from training.")
    runtime_device = _resolve_device(device)
    optional_lstm_path = _find_lstm_predictions(results, lstm_predictions_path)
    frozen_calibration_root = (
        None
        if calibration_root is None
        else Path(calibration_root).expanduser().resolve()
    )

    point_parts: list[pd.DataFrame] = []
    probabilistic_parts: list[pd.DataFrame] = []
    calibrated_point_parts: list[pd.DataFrame] = []
    calibrated_probabilistic_parts: list[pd.DataFrame] = []
    comparison_parts: list[pd.DataFrame] = []
    calibrated_comparison_parts: list[pd.DataFrame] = []
    checkpoint_metadata: list[dict[str, Any]] = []
    jobs: list[tuple[GaugeMode, int | None]] = [("gauged", None)]
    jobs.extend(("ungauged", fold) for fold in range(10))

    for gauge_mode, held_out_fold in jobs:
        directory = _checkpoint_directory(
            checkpoints,
            gauge_mode=gauge_mode,
            held_out_fold=held_out_fold,
            seed=seed,
        )
        model, scaler, run, checkpoint = _load_checkpoint_model(
            directory,
            gauge_mode=gauge_mode,
            held_out_fold=held_out_fold,
            device=runtime_device,
        )
        calibrator: FrozenQuantileCalibrator | None = None
        calibration_metadata: dict[str, Any] | None = None
        calibration_directory: Path | None = None
        if frozen_calibration_root is not None:
            calibrator, calibration_metadata, calibration_directory = (
                _load_frozen_calibrator(
                    frozen_calibration_root,
                    directory,
                    gauge_mode=gauge_mode,
                    held_out_fold=held_out_fold,
                    seed=seed,
                )
            )
        stations = _test_station_ids(
            manifest, gauge_mode=gauge_mode, held_out_fold=held_out_fold
        )
        checkpoint_metadata.append(
            {
                "gauge_mode": gauge_mode,
                "held_out_fold": held_out_fold,
                "checkpoint": str(directory / "best.pt"),
                "best_epoch": checkpoint.get("epoch"),
                "validation_loss": checkpoint.get("validation_loss"),
                "test_basins": len(stations),
                "calibration": (
                    None
                    if calibration_directory is None
                    else {
                        "directory": str(calibration_directory),
                        "selected_leads": calibration_metadata.get("selected_leads"),
                        "maximum_input_time": calibration_metadata.get(
                            "maximum_input_time"
                        ),
                    }
                ),
            }
        )
        label = "gauged" if gauge_mode == "gauged" else f"ungauged fold {held_out_fold}"
        print(f"{label.upper()}: {len(stations)} reportable test basins", flush=True)
        minimum_history = (
            float(
                run.get("development_run", {}).get(
                    "minimum_gauged_history_fraction", 0.80
                )
            )
            if gauge_mode == "gauged"
            else 0.0
        )

        for chunk_number, station_chunk in enumerate(
            _chunks(stations, station_chunk_size), start=1
        ):
            print(
                f"  chunk {chunk_number}: {station_chunk[0]}..{station_chunk[-1]}",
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
                start=TEMPORAL_SPLITS["test"][0],
                end=TEMPORAL_SPLITS["test"][1],
                batch_size=evaluation_batch_size,
                seed=seed,
                shuffle=False,
                stride_hours=issue_stride_hours,
                minimum_flow_history_fraction=minimum_history,
                allow_observed_future_forcing=True,
                require_basin_target_std=False,
            )
            tables: MFGAPEvaluationTables
            if gauge_mode == "gauged":
                tables = evaluate_gauged_mfgapx(
                    model, batches, scaler, device=runtime_device
                )
            else:
                if held_out_fold is None:  # pragma: no cover - job construction
                    raise RuntimeError("ungauged job lacks held_out_fold.")
                tables = evaluate_ungauged_mfgapx(
                    model,
                    batches,
                    scaler,
                    held_out_fold=held_out_fold,
                    device=runtime_device,
            )
            point_parts.append(tables.per_basin)
            probabilistic_parts.append(tables.probabilistic_per_basin)
            calibrated_predictions: pd.DataFrame | None = None
            if calibrator is not None:
                calibrated_predictions = _apply_frozen_calibrator(
                    tables.predictions,
                    calibrator,
                    scaler,
                    quantiles=tables.quantiles,
                )
                calibrated_point = per_basin_metrics(calibrated_predictions)
                calibrated_point.insert(1, "gauge_mode", gauge_mode)
                calibrated_point.insert(2, "held_out_fold", held_out_fold)
                calibrated_probabilistic = probabilistic_per_basin_metrics(
                    calibrated_predictions, quantiles=tables.quantiles
                )
                calibrated_probabilistic.insert(1, "gauge_mode", gauge_mode)
                calibrated_probabilistic.insert(2, "held_out_fold", held_out_fold)
                calibrated_point_parts.append(calibrated_point)
                calibrated_probabilistic_parts.append(calibrated_probabilistic)
            if optional_lstm_path is not None:
                lstm_predictions = read_lstm_prediction_chunk(
                    optional_lstm_path,
                    gauge_mode=gauge_mode,
                    station_ids=station_chunk,
                )
                joined = join_lstm_mfgap_common_support(
                    tables.predictions,
                    lstm_predictions,
                    gauge_mode=gauge_mode,
                )
                comparison_parts.append(paired_support_per_basin_metrics(joined))
                if calibrated_predictions is not None:
                    calibrated_joined = join_lstm_mfgap_common_support(
                        calibrated_predictions,
                        lstm_predictions,
                        gauge_mode=gauge_mode,
                    )
                    calibrated_comparison_parts.append(
                        paired_support_per_basin_metrics(calibrated_joined)
                    )
                    del calibrated_joined
                del joined, lstm_predictions
            del calibrated_predictions
            del tables, batches, store
            _release_device_cache(runtime_device)
        del model, scaler, calibrator
        _release_device_cache(runtime_device)

    point = pd.concat(point_parts, ignore_index=True)
    probabilistic = pd.concat(probabilistic_parts, ignore_index=True)
    identity = ["gauge_mode", "station_id", "lead_hours"]
    if point.duplicated(identity).any() or probabilistic.duplicated(identity).any():
        raise RuntimeError("suite evaluation produced duplicate basin/lead metrics.")
    point = _annotate_reportability(
        point, minimum_pairs=minimum_pairs_per_basin, probabilistic=False
    )
    probabilistic = _annotate_reportability(
        probabilistic, minimum_pairs=minimum_pairs_per_basin, probabilistic=True
    )
    point_summary = _summarize_point_suite(point.loc[point["metric_reportable"]])
    probabilistic_summary = _summarize_probabilistic_suite(
        probabilistic.loc[probabilistic["metric_reportable"]]
    )
    point = point.sort_values(identity, kind="stable").reset_index(drop=True)
    probabilistic = probabilistic.sort_values(identity, kind="stable").reset_index(
        drop=True
    )

    results.mkdir(parents=True, exist_ok=True)
    point_path = results / "step2_mfgap_per_basin_metrics.csv"
    probabilistic_path = results / "step2_mfgap_per_basin_probabilistic_metrics.csv"
    point_summary_path = results / "step2_mfgap_performance_summary.csv"
    probabilistic_summary_path = results / "step2_mfgap_probabilistic_summary.csv"
    point.to_csv(point_path, index=False)
    probabilistic.to_csv(probabilistic_path, index=False)
    point_summary.to_csv(point_summary_path, index=False)
    probabilistic_summary.to_csv(probabilistic_summary_path, index=False)
    figure_path = results / "figures" / "step2_mfgap_performance.png"
    _save_performance_figure(point_summary, probabilistic_summary, figure_path)

    calibration_status: dict[str, Any]
    if frozen_calibration_root is None:
        calibration_status = {
            "status": "not_applied",
            "raw_outputs_preserved": True,
        }
    else:
        if not calibrated_point_parts or not calibrated_probabilistic_parts:
            raise RuntimeError("calibration was requested but produced no metrics.")
        calibrated_point = pd.concat(calibrated_point_parts, ignore_index=True)
        calibrated_probabilistic = pd.concat(
            calibrated_probabilistic_parts, ignore_index=True
        )
        if calibrated_point.duplicated(identity).any() or calibrated_probabilistic.duplicated(
            identity
        ).any():
            raise RuntimeError("calibrated evaluation produced duplicate basin/lead metrics.")
        calibrated_point = _annotate_reportability(
            calibrated_point,
            minimum_pairs=minimum_pairs_per_basin,
            probabilistic=False,
        )
        calibrated_probabilistic = _annotate_reportability(
            calibrated_probabilistic,
            minimum_pairs=minimum_pairs_per_basin,
            probabilistic=True,
        )
        calibrated_point_summary = _summarize_point_suite(
            calibrated_point.loc[calibrated_point["metric_reportable"]]
        )
        calibrated_probabilistic_summary = _summarize_probabilistic_suite(
            calibrated_probabilistic.loc[
                calibrated_probabilistic["metric_reportable"]
            ]
        )
        calibrated_point = calibrated_point.sort_values(
            identity, kind="stable"
        ).reset_index(drop=True)
        calibrated_probabilistic = calibrated_probabilistic.sort_values(
            identity, kind="stable"
        ).reset_index(drop=True)
        calibrated_point_path = (
            results / "step2_mfgap_calibrated_per_basin_metrics.csv"
        )
        calibrated_probabilistic_path = (
            results / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv"
        )
        calibrated_point_summary_path = (
            results / "step2_mfgap_calibrated_performance_summary.csv"
        )
        calibrated_probabilistic_summary_path = (
            results / "step2_mfgap_calibrated_probabilistic_summary.csv"
        )
        calibrated_point.to_csv(calibrated_point_path, index=False)
        calibrated_probabilistic.to_csv(calibrated_probabilistic_path, index=False)
        calibrated_point_summary.to_csv(calibrated_point_summary_path, index=False)
        calibrated_probabilistic_summary.to_csv(
            calibrated_probabilistic_summary_path, index=False
        )
        calibration_status = {
            "status": "applied_frozen_validation_calibrators",
            "root": str(frozen_calibration_root),
            "raw_outputs_preserved": True,
            "lstm_comparison_policy": (
                "raw and calibrated MFGAP-X comparisons are reported separately"
            ),
            "outputs": {
                "point_per_basin": str(calibrated_point_path),
                "probabilistic_per_basin": str(calibrated_probabilistic_path),
                "point_summary": str(calibrated_point_summary_path),
                "probabilistic_summary": str(
                    calibrated_probabilistic_summary_path
                ),
            },
        }

    comparison_status: dict[str, Any]
    if optional_lstm_path is None:
        comparison_status = {
            "status": "not_run",
            "reason": (
                "No row-level LSTM prediction table is available. Aggregate LSTM "
                "metrics cannot be compared fairly because valid-time support must "
                "be joined before scoring."
            ),
            "expected_default_paths": [
                "Results/step2_lstm_predictions.parquet",
                "Results/step2_lstm_predictions.csv.gz",
                "Results/step2_lstm_predictions.csv",
            ],
            "runner_option": "--lstm-predictions PATH",
            "helper": "join_lstm_mfgap_common_support",
        }
    else:
        paired = pd.concat(comparison_parts, ignore_index=True)
        paired = paired.sort_values(identity, kind="stable").reset_index(drop=True)
        paired["metric_reportable"] = paired["n"] >= minimum_pairs_per_basin
        paired_summary = summarize_paired_support(
            paired.loc[paired["metric_reportable"]]
        )
        paired_path = results / "step2_mfgap_lstm_common_support_metrics.csv"
        paired_summary_path = (
            results / "step2_mfgap_lstm_common_support_summary.csv"
        )
        paired.to_csv(paired_path, index=False)
        paired_summary.to_csv(paired_summary_path, index=False)
        comparison_status = {
            "status": "complete",
            "lstm_predictions": str(optional_lstm_path),
            "per_basin_metrics": str(paired_path),
            "summary": str(paired_summary_path),
            "raw": {
                "per_basin_metrics": str(paired_path),
                "summary": str(paired_summary_path),
            },
            "join_semantics": "station and exact verification support; issue/lead also matched for gauged",
        }
        if frozen_calibration_root is not None:
            if not calibrated_comparison_parts:
                raise RuntimeError(
                    "frozen calibration was applied but produced no calibrated "
                    "LSTM common-support comparisons."
                )
            calibrated_paired = pd.concat(
                calibrated_comparison_parts, ignore_index=True
            )
            calibrated_paired = calibrated_paired.sort_values(
                identity, kind="stable"
            ).reset_index(drop=True)
            calibrated_paired["metric_reportable"] = (
                calibrated_paired["n"] >= minimum_pairs_per_basin
            )
            calibrated_paired_summary = summarize_paired_support(
                calibrated_paired.loc[calibrated_paired["metric_reportable"]]
            )
            calibrated_paired_path = (
                results
                / "step2_mfgap_calibrated_lstm_common_support_metrics.csv"
            )
            calibrated_paired_summary_path = (
                results
                / "step2_mfgap_calibrated_lstm_common_support_summary.csv"
            )
            calibrated_paired.to_csv(calibrated_paired_path, index=False)
            calibrated_paired_summary.to_csv(
                calibrated_paired_summary_path, index=False
            )
            comparison_status["calibrated"] = {
                "per_basin_metrics": str(calibrated_paired_path),
                "summary": str(calibrated_paired_summary_path),
            }
    comparison_status_path = results / "step2_mfgap_lstm_comparison_status.json"
    comparison_status_path.write_text(json.dumps(comparison_status, indent=2) + "\n")

    metadata = {
        "status": "preliminary one-seed development performance",
        "seed": seed,
        "static_attribute_count": len(HESS_STATIC_ATTRIBUTES),
        "test_period": list(TEMPORAL_SPLITS["test"]),
        "issue_stride_hours": issue_stride_hours,
        "lead_hours": list(LEAD_HOURS),
        "minimum_pairs_per_basin_lead": minimum_pairs_per_basin,
        "station_chunk_size": station_chunk_size,
        "evaluation_batch_size": evaluation_batch_size,
        "checkpoint_root": str(checkpoints),
        "forcing_semantics": "observed NLDAS oracle/perfect-forcing hindcast",
        "gauged_semantics": "direct multi-lead with observed discharge only through issue time",
        "ungauged_semantics": "direct multi-lead with target-basin discharge fully hidden",
        "basin_filter": (
            "identical 503-basin cohort in both modes: training_eligible, "
            "validation_eligible, and test_reportable"
        ),
        "prediction_retention": "discarded after station-chunk metric calculation",
        "physical_quantile_policy": "inverse-scaled values are not clipped at zero",
        "crps_definition": (
            "twice the trapezoidal integral of pinball loss over configured "
            "quantiles only; an approximation truncated to the 0.01--0.99 grid"
        ),
        "checkpoint_jobs": checkpoint_metadata,
        "per_basin_point_rows": len(point),
        "per_basin_probabilistic_rows": len(probabilistic),
        "point_reportable_rows": int(point["metric_reportable"].sum()),
        "probabilistic_reportable_rows": int(
            probabilistic["metric_reportable"].sum()
        ),
        "calibration": calibration_status,
        "comparison": comparison_status,
        "outputs": {
            "point_per_basin": str(point_path),
            "probabilistic_per_basin": str(probabilistic_path),
            "point_summary": str(point_summary_path),
            "probabilistic_summary": str(probabilistic_summary_path),
            "figure": str(figure_path),
        },
    }
    (results / "step2_mfgap_performance_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return point, probabilistic, point_summary, probabilistic_summary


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
        "--minimum-pairs-per-basin", type=int, default=DEFAULT_MINIMUM_PAIRS
    )
    parser.add_argument("--lstm-predictions", type=Path, default=None)
    parser.add_argument(
        "--calibration-root",
        type=Path,
        default=None,
        help=(
            "Optional root containing frozen validation-only calibrators. Raw "
            "outputs are always retained and remain the LSTM-comparison basis."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _, _, point_summary, probabilistic_summary = evaluate_development_suite(
        project_root=args.project_root,
        camels_root=args.camels_root,
        seed=args.seed,
        device=args.device,
        issue_stride_hours=args.issue_stride_hours,
        evaluation_batch_size=args.evaluation_batch_size,
        station_chunk_size=args.station_chunk_size,
        minimum_pairs_per_basin=args.minimum_pairs_per_basin,
        lstm_predictions_path=args.lstm_predictions,
        calibration_root=args.calibration_root,
        checkpoint_root=args.checkpoint_root,
    )
    columns = [
        "gauge_mode",
        "lead_hours",
        "n_basins",
        "median_nse",
        "median_kge",
        "median_rmse_mm_h",
    ]
    print(point_summary.loc[:, columns].to_string(index=False), flush=True)
    probabilistic_columns = [
        "gauge_mode",
        "lead_hours",
        "median_mean_crps_mm_h",
        "median_coverage_90",
        "median_mean_width_90_mm_h",
    ]
    print(
        probabilistic_summary.loc[:, probabilistic_columns].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
