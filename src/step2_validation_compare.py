"""Compare completed LSTM and MFGAP-X checkpoints on validation data only.

This runner is intentionally unsuitable for final test reporting.  It reads
only forcing and streamflow from the 365-day warm-up plus the fixed
2006--2014 validation period, uses daily forecast issues, and intersects the
two models' station/issue/verification/lead support before calculating any
metric. For an ungauged outer fold, validation basins also come only from the
nine development folds. The spatially held-out basins and the 2015--2025 test
period are neither loaded nor scored during model selection.

Gauged models are compared on common direct-forecast rows.  For ungauged
models, the LSTM's observed-forcing one-step simulation is paired with each
MFGAP-X direct forecast at the same station and verification time; the MFGAP-X
issue time and lead define the nominal comparison row.  Only explicitly
requested checkpoint groups must be complete.

An optional frozen validation-only calibrator may be audited against its exact
MFGAP-X checkpoint and applied before the common-support join.  Supported
artifacts include the legacy global affine transform and an explicit
gauged-only station-bias transform with a reserved 2013--2014 audit.  Calibrated
files are automatically isolated from the default raw outputs.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr

from .paths import CAMELSH_ROOT

from .analysis_cohort import analysis_cohort_mask
from .step2_data import HourlyStationSeries, normalize_station_id
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm import GaugedMFLSTM, HESSMFLSTMConfig, UngaugedMFLSTM
from .step2_lstm_batches import HESSBatchFactory, HESSStationStore
from .step2_lstm_data import (
    HESS_FORCING_VARIABLES,
    load_camels_v2_attributes,
)
from .step2_lstm_evaluation import (
    load_hess_checkpoint,
    point_metrics,
    predict_gauged_lstm,
    predict_ungauged_lstm,
    select_common_ungauged_support,
)
from .step2_lstm_training import HESSScaler
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_calibration import FrozenQuantileCalibrator
from .step2_mfgap_evaluate_run import (
    _apply_frozen_calibrator,
    _load_frozen_calibrator,
)
from .step2_mfgap_evaluation import load_mfgap_checkpoint, predict_mfgapx_direct
from .step2_mfgap_paths import (
    DEFAULT_MFGAP_CHECKPOINT_ROOT,
    resolve_mfgap_checkpoint_root,
)
from .step2_model import HydroModelConfig, LEAD_HOURS, MFGAPX


GaugeMode = Literal["gauged", "ungauged"]
_VALIDATION_START, _VALIDATION_END = TEMPORAL_SPLITS["validation"]
_MAX_LEAD_HOURS = max(LEAD_HOURS)
_HISTORY_WARMUP_HOURS = 365 * 24
_POINT_METRICS = ("nse", "kge", "rmse_mm_h", "mae_mm_h", "bias_mm_h")
_DEFAULT_OUTPUT_PREFIX = "step2_validation_common_support"


def _parse_boolean(values: pd.Series, *, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "1": True, "false": False, "0": False}
    invalid = normalized[~normalized.isin(mapping)].drop_duplicates().tolist()
    if invalid:
        raise ValueError(f"{name} contains invalid Boolean values: {invalid[:10]}")
    return normalized.map(mapping).astype(bool)


def _load_fold_manifest(project_root: Path) -> pd.DataFrame:
    path = project_root / "Results" / "step2_spatial_folds.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    folds = pd.read_csv(path, dtype={"station_id": "string"})
    required = {
        "station_id",
        "spatial_fold",
        "training_eligible",
        "validation_eligible",
        "test_reportable",
    }
    missing = required.difference(folds.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    folds["station_id"] = folds["station_id"].str.strip().str.zfill(8)
    if folds["station_id"].isna().any() or folds["station_id"].duplicated().any():
        raise ValueError("fold manifest station IDs must be present and unique.")
    folds["spatial_fold"] = pd.to_numeric(
        folds["spatial_fold"], errors="raise"
    ).astype(int)
    folds["training_eligible"] = _parse_boolean(
        folds["training_eligible"], name="training_eligible"
    )
    folds["validation_eligible"] = _parse_boolean(
        folds["validation_eligible"], name="validation_eligible"
    )
    folds["test_reportable"] = _parse_boolean(
        folds["test_reportable"], name="test_reportable"
    )
    return folds


def select_validation_stations(
    folds: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    station_cap: int | None = 64,
    seed: int = 110,
) -> tuple[str, ...]:
    """Select a deterministic validation subset without inspecting outcomes."""

    required = {
        "station_id",
        "spatial_fold",
        "training_eligible",
        "validation_eligible",
        "test_reportable",
    }
    missing = required.difference(folds.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    eligible = analysis_cohort_mask(folds)
    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged validation does not use a held-out fold.")
        keep = eligible
    elif gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged validation requires held_out_fold 0 through 9.")
        # Hyperparameters and checkpoint choice must not use observations from
        # the spatially held-out basins in *any* period.  Validate on the nine
        # development folds, matching the factories used during fitting, and
        # reserve the held-out fold for the single 2015--2025 test evaluation.
        keep = (
            eligible & (folds["spatial_fold"].astype(int) != held_out_fold)
        )
    else:  # pragma: no cover - public type and CLI constrain this
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")

    stations = np.asarray(
        sorted(folds.loc[keep, "station_id"].astype(str).str.zfill(8).tolist()),
        dtype=object,
    )
    if not len(stations):
        raise ValueError("no validation-eligible stations match the requested job.")
    if station_cap is not None:
        if isinstance(station_cap, bool) or not isinstance(station_cap, int):
            raise TypeError("station_cap must be a positive integer or None.")
        if station_cap <= 0:
            raise ValueError("station_cap must be positive or None.")
        if len(stations) > station_cap:
            rng = np.random.default_rng(seed)
            stations = np.sort(rng.choice(stations, size=station_cap, replace=False))
    return tuple(str(value) for value in stations)


def _checkpoint_directory(
    results_root: Path,
    family: Literal["lstm", "mfgap"],
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
    *,
    checkpoint_root: Path | None = None,
) -> Path:
    base = (
        checkpoint_root
        if family == "mfgap" and checkpoint_root is not None
        else results_root / f"step2_{family}_checkpoints"
    )
    if gauge_mode == "gauged":
        return base / "gauged" / f"seed_{seed}"
    return base / "ungauged" / f"fold_{held_out_fold}" / f"seed_{seed}"


def require_completed_checkpoint(directory: str | Path) -> dict[str, Any]:
    """Validate one requested best checkpoint without scanning other jobs."""

    path = Path(directory).expanduser().resolve()
    required = ("best.pt", "history.csv", "run_config.json", "scaler.json")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete checkpoint {path}: missing {missing}")
    run = json.loads((path / "run_config.json").read_text())
    requested_epochs = int(run.get("development_run", {}).get("epochs", 30))
    history = pd.read_csv(path / "history.csv")
    if "epoch" not in history or history.empty:
        raise RuntimeError(f"checkpoint history is empty or malformed: {path}")
    completed_epoch = pd.to_numeric(history["epoch"], errors="coerce").max()
    if not np.isfinite(completed_epoch) or int(completed_epoch) < requested_epochs:
        raise RuntimeError(
            f"checkpoint {path} is still running: epoch {completed_epoch} of "
            f"{requested_epochs}."
        )
    return run


def _load_validation_series(
    camels_root: Path,
    station_ids: Sequence[str],
) -> list[HourlyStationSeries]:
    """Read only warm-up and validation values, never 2015--2025 data values."""

    validation_start = np.datetime64(_VALIDATION_START, "ns")
    validation_end = np.datetime64(_VALIDATION_END, "ns")
    history_start = validation_start - np.timedelta64(_HISTORY_WARMUP_HOURS, "h")
    series: list[HourlyStationSeries] = []
    for position, raw_station in enumerate(station_ids, start=1):
        station = normalize_station_id(raw_station)
        forcing_path = camels_root / "timeseries" / f"{station}.nc"
        discharge_path = camels_root / "Hourly" / f"{station}_hourly.nc"
        if not forcing_path.is_file() or not discharge_path.is_file():
            missing = forcing_path if not forcing_path.is_file() else discharge_path
            raise FileNotFoundError(missing)

        with xr.open_dataset(forcing_path) as dataset:
            absent = sorted(set(HESS_FORCING_VARIABLES).difference(dataset.data_vars))
            if absent:
                raise KeyError(f"{forcing_path.name} is missing forcing: {absent}")
            selected = dataset.loc[
                {
                    "DateTime": slice(history_start, validation_end),
                }
            ]
            time = selected["DateTime"].values.astype("datetime64[ns]", copy=True)
            forcing = np.column_stack(
                [
                    selected[name].values.astype(np.float32, copy=False)
                    for name in HESS_FORCING_VARIABLES
                ]
            )
        if (
            not len(time)
            or time[0] != history_start
            or time[-1] != validation_end
        ):
            raise RuntimeError(
                "validation-only forcing must cover the exact warm-up/validation boundary."
            )

        with xr.open_dataset(discharge_path) as dataset:
            observed = dataset["streamflow"].sel(
                time=slice(history_start, validation_end)
            )
            observed_time = observed["time"].values.astype("datetime64[ns]", copy=False)
            observed_values = observed.values.astype(np.float32, copy=False)
        lookup = pd.Series(observed_values, index=pd.DatetimeIndex(observed_time))
        discharge = lookup.reindex(pd.DatetimeIndex(time)).to_numpy(dtype=np.float32)
        series.append(
            HourlyStationSeries(
                station_id=station,
                time=time,
                forcing=forcing,
                discharge_m3s=discharge,
                forcing_names=HESS_FORCING_VARIABLES,
            )
        )
        if position == 1 or position % 16 == 0 or position == len(station_ids):
            print(
                f"  validation-only data {position:>3}/{len(station_ids)}: {station}",
                flush=True,
            )
    return series


def _hess_config(payload: Mapping[str, Any]) -> HESSMFLSTMConfig:
    values = dict(payload)
    for name in ("lead_hours", "quantiles"):
        if name in values:
            values[name] = tuple(values[name])
    return HESSMFLSTMConfig(**values)


def _mfgap_config(payload: Mapping[str, Any]) -> HydroModelConfig:
    values = dict(payload)
    for name in ("lead_hours", "quantiles"):
        if name in values:
            values[name] = tuple(values[name])
    if "frequency_steps" in values:
        values["frequency_steps"] = tuple(
            (str(name), int(hours)) for name, hours in values["frequency_steps"]
        )
    return HydroModelConfig(**values)


def load_validation_calibrator(
    calibration_root: str | Path,
    checkpoint_directory: str | Path,
    mfgap_run: Mapping[str, Any],
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    seed: int,
) -> tuple[FrozenQuantileCalibrator, dict[str, Any], Path]:
    """Load the frozen calibrator for exactly one validation checkpoint job."""

    checkpoint = Path(checkpoint_directory).expanduser().resolve()
    calibrator, metadata, directory = _load_frozen_calibrator(
        Path(calibration_root).expanduser().resolve(),
        checkpoint,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    expected_leads = tuple(_mfgap_config(mfgap_run["architecture"]).lead_hours)
    if calibrator.lead_hours != expected_leads:
        raise ValueError(
            "calibrator lead order does not match the requested MFGAP-X checkpoint."
        )
    return calibrator, metadata, directory


def apply_validation_calibrator(
    predictions: pd.DataFrame,
    calibrator: FrozenQuantileCalibrator,
    scaler: HESSScaler,
    *,
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """Calibrate every quantile in a validation-only prediction-table copy."""

    assert_validation_only(predictions)
    calibrated = _apply_frozen_calibrator(
        predictions,
        calibrator,
        scaler,
        quantiles=quantiles,
    )
    assert_validation_only(calibrated)
    return calibrated


def _load_lstm(
    directory: Path,
    run: Mapping[str, Any],
    *,
    gauge_mode: GaugeMode,
    device: torch.device,
) -> tuple[torch.nn.Module, HESSScaler]:
    config = _hess_config(run["architecture"])
    model: torch.nn.Module = (
        GaugedMFLSTM(config) if gauge_mode == "gauged" else UngaugedMFLSTM(config)
    )
    load_hess_checkpoint(model, directory / "best.pt", device=device)
    return model, HESSScaler.from_json(directory / "scaler.json")


def _load_mfgap(
    directory: Path,
    run: Mapping[str, Any],
    *,
    gauge_mode: GaugeMode,
    device: torch.device,
) -> tuple[MFGAPX, HESSScaler]:
    model = MFGAPX(_mfgap_config(run["architecture"]))
    load_mfgap_checkpoint(
        model,
        directory / "best.pt",
        gauge_mode=gauge_mode,
        device=device,
    )
    return model, HESSScaler.from_json(directory / "scaler.json")


def assert_validation_only(predictions: pd.DataFrame) -> None:
    """Reject any row whose issue or verification time escapes 2006--2014."""

    if "verification_time" not in predictions:
        raise KeyError("predictions is missing verification_time.")
    start = pd.Timestamp(_VALIDATION_START)
    end = pd.Timestamp(_VALIDATION_END)
    verification = pd.to_datetime(predictions["verification_time"], errors="raise")
    if verification.isna().any() or (verification < start).any() or (verification > end).any():
        raise ValueError("prediction support is not confined to 2006--2014 validation.")
    if "issue_time" in predictions and predictions["issue_time"].notna().any():
        issue = pd.to_datetime(predictions.loc[predictions["issue_time"].notna(), "issue_time"])
        if (issue < start).any() or (issue > end).any():
            raise ValueError("issue support is not confined to 2006--2014 validation.")


def join_common_prediction_support(
    lstm_predictions: pd.DataFrame,
    mfgap_predictions: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
) -> pd.DataFrame:
    """Inner-join both models before scoring and verify identical observations."""

    base_required = {
        "station_id",
        "verification_time",
        "prediction_mm_h",
        "observation_mm_h",
        "target_available",
        "valid_pair",
    }
    for name, frame in (("LSTM", lstm_predictions), ("MFGAP-X", mfgap_predictions)):
        missing = base_required.difference(frame.columns)
        if missing:
            raise KeyError(f"{name} predictions are missing: {sorted(missing)}")
        assert_validation_only(frame)

    mfgap_required = {"issue_time", "lead_hours"}
    missing = mfgap_required.difference(mfgap_predictions.columns)
    if missing:
        raise KeyError(f"MFGAP-X predictions are missing: {sorted(missing)}")
    direct_keys = ["station_id", "issue_time", "verification_time", "lead_hours"]
    if mfgap_predictions.duplicated(direct_keys).any():
        raise ValueError("MFGAP-X direct prediction keys are not unique.")

    mfgap = mfgap_predictions.loc[
        :,
        [
            *direct_keys,
            "prediction_mm_h",
            "observation_mm_h",
            "target_available",
            "valid_pair",
        ],
    ].copy()
    mfgap["station_id"] = mfgap["station_id"].astype(str).str.zfill(8)
    mfgap["issue_time"] = pd.to_datetime(mfgap["issue_time"], errors="raise")
    mfgap["verification_time"] = pd.to_datetime(
        mfgap["verification_time"], errors="raise"
    )
    expected_valid = mfgap["issue_time"] + pd.to_timedelta(
        pd.to_numeric(mfgap["lead_hours"], errors="raise"), unit="h"
    )
    if not expected_valid.equals(mfgap["verification_time"]):
        raise ValueError("MFGAP-X issue/lead and verification times are inconsistent.")

    if gauge_mode == "gauged":
        missing = {"issue_time", "lead_hours"}.difference(lstm_predictions.columns)
        if missing:
            raise KeyError(f"gauged LSTM predictions are missing: {sorted(missing)}")
        if lstm_predictions.duplicated(direct_keys).any():
            raise ValueError("gauged LSTM direct prediction keys are not unique.")
        lstm_keys = direct_keys
    elif gauge_mode == "ungauged":
        lstm_keys = ["station_id", "verification_time"]
        if lstm_predictions.duplicated(lstm_keys).any():
            raise ValueError("ungauged LSTM verification keys are not unique.")
    else:
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")

    lstm = lstm_predictions.loc[
        :,
        [
            *lstm_keys,
            "prediction_mm_h",
            "observation_mm_h",
            "target_available",
            "valid_pair",
        ],
    ].copy()
    lstm["station_id"] = lstm["station_id"].astype(str).str.zfill(8)
    lstm["verification_time"] = pd.to_datetime(
        lstm["verification_time"], errors="raise"
    )
    if "issue_time" in lstm:
        lstm["issue_time"] = pd.to_datetime(lstm["issue_time"], errors="raise")

    joined = mfgap.merge(
        lstm,
        on=lstm_keys,
        how="inner",
        suffixes=("_mfgap", "_lstm"),
        validate="one_to_one" if gauge_mode == "gauged" else "many_to_one",
    )
    if joined.empty:
        raise ValueError("the models have no common validation support.")
    valid = (
        joined["target_available_lstm"].astype(bool)
        & joined["target_available_mfgap"].astype(bool)
        & joined["valid_pair_lstm"].astype(bool)
        & joined["valid_pair_mfgap"].astype(bool)
    )
    for column in (
        "prediction_mm_h_lstm",
        "prediction_mm_h_mfgap",
        "observation_mm_h_lstm",
        "observation_mm_h_mfgap",
    ):
        valid &= np.isfinite(pd.to_numeric(joined[column], errors="coerce"))
    joined = joined.loc[valid].copy()
    if joined.empty:
        raise ValueError("the models have no common finite validation pairs.")
    if not np.allclose(
        joined["observation_mm_h_lstm"].to_numpy(dtype=np.float64),
        joined["observation_mm_h_mfgap"].to_numpy(dtype=np.float64),
        rtol=2e-5,
        atol=1e-7,
    ):
        raise ValueError("the models disagree on observations for common rows.")

    result = pd.DataFrame(
        {
            "station_id": joined["station_id"],
            "issue_time": joined["issue_time"],
            "verification_time": joined["verification_time"],
            "lead_hours": pd.to_numeric(joined["lead_hours"], errors="raise").astype(int),
            "observation_mm_h": joined["observation_mm_h_lstm"].astype(float),
            "lstm_prediction_mm_h": joined["prediction_mm_h_lstm"].astype(float),
            "mfgap_prediction_mm_h": joined["prediction_mm_h_mfgap"].astype(float),
        }
    )
    keys = ["station_id", "issue_time", "verification_time", "lead_hours"]
    if result.duplicated(keys).any():
        raise RuntimeError("common-support join produced duplicate rows.")
    return result.sort_values(keys, kind="stable").reset_index(drop=True)


def common_support_metrics(
    common: pd.DataFrame,
    *,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
) -> pd.DataFrame:
    """Calculate paired basin/lead point metrics from identical row support."""

    required = {
        "station_id",
        "lead_hours",
        "observation_mm_h",
        "lstm_prediction_mm_h",
        "mfgap_prediction_mm_h",
    }
    missing = required.difference(common.columns)
    if missing:
        raise KeyError(f"common support is missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    for (station, lead), frame in common.groupby(
        ["station_id", "lead_hours"], sort=True, observed=True
    ):
        observation = frame["observation_mm_h"].to_numpy(dtype=np.float64)
        lstm = point_metrics(
            observation, frame["lstm_prediction_mm_h"].to_numpy(dtype=np.float64)
        )
        mfgap = point_metrics(
            observation, frame["mfgap_prediction_mm_h"].to_numpy(dtype=np.float64)
        )
        if lstm["n"] != mfgap["n"] or int(lstm["n"]) != len(frame):
            raise RuntimeError("paired metric support diverged after the common join.")
        row: dict[str, Any] = {
            "split": "validation_2006_2014",
            "gauge_mode": gauge_mode,
            "held_out_fold": held_out_fold,
            "station_id": str(station).zfill(8),
            "lead_hours": int(lead),
            "n_common": int(lstm["n"]),
        }
        for metric in _POINT_METRICS:
            lstm_value = float(lstm[metric])
            mfgap_value = float(mfgap[metric])
            row[f"lstm_{metric}"] = lstm_value
            row[f"mfgap_{metric}"] = mfgap_value
            row[f"mfgap_minus_lstm_{metric}"] = mfgap_value - lstm_value
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["gauge_mode", "held_out_fold", "station_id", "lead_hours"],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)


def summarize_common_support(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return basin-weighted medians for each requested mode/fold/lead."""

    required = {"gauge_mode", "held_out_fold", "station_id", "lead_hours", "n_common"}
    missing = required.difference(metrics.columns)
    if missing:
        raise KeyError(f"metrics is missing columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    grouped = metrics.groupby(
        ["gauge_mode", "held_out_fold", "lead_hours"],
        sort=True,
        observed=True,
        dropna=False,
    )
    for (mode, fold, lead), frame in grouped:
        row: dict[str, Any] = {
            "split": "validation_2006_2014",
            "gauge_mode": mode,
            "held_out_fold": fold,
            "lead_hours": int(lead),
            "n_basins": int(frame["station_id"].nunique()),
            "n_common": int(frame["n_common"].sum()),
        }
        for metric in _POINT_METRICS:
            for prefix in ("lstm", "mfgap", "mfgap_minus_lstm"):
                column = f"{prefix}_{metric}"
                values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
                finite = values[np.isfinite(values)]
                row[f"median_{column}"] = (
                    float(np.median(finite)) if len(finite) else float("nan")
                )
        for metric, higher_is_better in (
            ("nse", True),
            ("kge", True),
            ("rmse_mm_h", False),
            ("mae_mm_h", False),
        ):
            proposed = pd.to_numeric(frame[f"mfgap_{metric}"], errors="coerce").to_numpy(float)
            baseline = pd.to_numeric(frame[f"lstm_{metric}"], errors="coerce").to_numpy(float)
            finite = np.isfinite(proposed) & np.isfinite(baseline)
            better = proposed[finite] > baseline[finite] if higher_is_better else proposed[finite] < baseline[finite]
            row[f"fraction_basins_mfgap_better_{metric}"] = (
                float(np.mean(better)) if len(better) else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["gauge_mode", "held_out_fold", "lead_hours"],
        kind="stable",
        na_position="first",
    ).reset_index(drop=True)


def _predict_pair(
    *,
    project_root: Path,
    camels_root: Path,
    folds: pd.DataFrame,
    gauge_mode: GaugeMode,
    held_out_fold: int | None,
    station_cap: int | None,
    station_seed: int,
    checkpoint_seed: int,
    issue_stride_hours: int,
    lstm_batch_size: int,
    mfgap_batch_size: int,
    device: torch.device,
    calibration_root: Path | None,
    mfgap_checkpoint_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load only one requested model pair and return common-support rows."""

    results_root = project_root / "Results"
    lstm_directory = _checkpoint_directory(
        results_root, "lstm", gauge_mode, held_out_fold, checkpoint_seed
    )
    mfgap_directory = _checkpoint_directory(
        results_root,
        "mfgap",
        gauge_mode,
        held_out_fold,
        checkpoint_seed,
        checkpoint_root=mfgap_checkpoint_root,
    )
    lstm_run = require_completed_checkpoint(lstm_directory)
    mfgap_run = require_completed_checkpoint(mfgap_directory)
    calibrator: FrozenQuantileCalibrator | None = None
    frozen_calibration_metadata: dict[str, Any] | None = None
    calibration_directory: Path | None = None
    if calibration_root is not None:
        (
            calibrator,
            frozen_calibration_metadata,
            calibration_directory,
        ) = load_validation_calibrator(
            calibration_root,
            mfgap_directory,
            mfgap_run,
            gauge_mode=gauge_mode,
            held_out_fold=held_out_fold,
            seed=checkpoint_seed,
        )
    stations = select_validation_stations(
        folds,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        station_cap=station_cap,
        seed=station_seed,
    )
    print(
        f"COMPARE {gauge_mode} fold={held_out_fold}: {len(stations)} stations",
        flush=True,
    )
    attributes = load_camels_v2_attributes(camels_root, stations)
    raw_series = _load_validation_series(camels_root, stations)
    lstm_model, lstm_scaler = _load_lstm(
        lstm_directory, lstm_run, gauge_mode=gauge_mode, device=device
    )
    mfgap_model, mfgap_scaler = _load_mfgap(
        mfgap_directory, mfgap_run, gauge_mode=gauge_mode, device=device
    )
    lstm_store = HESSStationStore.from_series(
        raw_series, static_attributes=attributes, scaler=lstm_scaler
    )
    mfgap_store = HESSStationStore.from_series(
        raw_series, static_attributes=attributes, scaler=mfgap_scaler
    )
    del raw_series

    issue_start = (
        pd.Timestamp(_VALIDATION_START)
        + pd.Timedelta(_MAX_LEAD_HOURS, unit="h")
    ).isoformat()
    minimum_history = 0.8 if gauge_mode == "gauged" else 0.0
    mfgap_factory = MFGAPBatchFactory(
        mfgap_store,
        mode=gauge_mode,
        start=issue_start,
        end=_VALIDATION_END,
        batch_size=mfgap_batch_size,
        seed=checkpoint_seed,
        shuffle=False,
        stride_hours=issue_stride_hours,
        minimum_flow_history_fraction=minimum_history,
        allow_observed_future_forcing=True,
        require_basin_target_std=False,
    )
    mfgap_predictions = predict_mfgapx_direct(
        mfgap_model,
        mfgap_factory,
        mfgap_scaler,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        device=device,
    )
    if calibrator is not None:
        mfgap_predictions = apply_validation_calibrator(
            mfgap_predictions,
            calibrator,
            mfgap_scaler,
            quantiles=mfgap_model.config.quantiles,
        )

    if gauge_mode == "gauged":
        lstm_factory = HESSBatchFactory(
            lstm_store,
            mode="gauged",
            start=issue_start,
            end=_VALIDATION_END,
            batch_size=lstm_batch_size,
            seed=checkpoint_seed,
            shuffle=False,
            stride_hours=issue_stride_hours,
            minimum_flow_history_fraction=minimum_history,
            allow_observed_future_forcing=True,
            require_basin_target_std=False,
        )
        lstm_predictions = predict_gauged_lstm(
            lstm_model, lstm_factory, lstm_scaler, device=device
        )
    else:
        lstm_factory = HESSBatchFactory(
            lstm_store,
            mode="ungauged",
            start=_VALIDATION_START,
            end=_VALIDATION_END,
            batch_size=lstm_batch_size,
            seed=checkpoint_seed,
            shuffle=False,
            stride_hours=24,
            require_basin_target_std=False,
        )
        lstm_predictions = predict_ungauged_lstm(
            lstm_model, lstm_factory, lstm_scaler, device=device
        )
        lstm_predictions = select_common_ungauged_support(
            lstm_predictions,
            start=_VALIDATION_START,
            end=_VALIDATION_END,
            maximum_lead_hours=_MAX_LEAD_HOURS,
        )

    common = join_common_prediction_support(
        lstm_predictions,
        mfgap_predictions,
        gauge_mode=gauge_mode,
    )
    metadata = {
        "gauge_mode": gauge_mode,
        "held_out_fold": held_out_fold,
        "stations": list(stations),
        "n_common_rows": len(common),
        "lstm_checkpoint": str(lstm_directory),
        "mfgap_checkpoint": str(mfgap_directory),
        "mfgap_checkpoint_root": str(mfgap_checkpoint_root),
        "mfgap_prediction_variant": (
            "raw"
            if calibrator is None
            else frozen_calibration_metadata.get(
                "calibration_mode", "global_affine"
            )
        ),
        "calibration": (
            None
            if calibration_directory is None
            else {
                "directory": str(calibration_directory),
                "checkpoint": frozen_calibration_metadata.get("checkpoint"),
                "selected_leads": frozen_calibration_metadata.get(
                    "selected_leads"
                ),
                "maximum_input_time": frozen_calibration_metadata.get(
                    "maximum_input_time"
                ),
            }
        ),
    }
    del (
        lstm_model,
        mfgap_model,
        lstm_factory,
        mfgap_factory,
        lstm_store,
        mfgap_store,
        lstm_predictions,
        mfgap_predictions,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return common, metadata


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _resolve_device(value: torch.device | str | None) -> torch.device:
    if value is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return device


def resolve_output_prefix(output_prefix: str, *, calibrated: bool) -> str:
    """Validate an output base and isolate calibrated artifacts by suffix."""

    if (
        not output_prefix
        or Path(output_prefix).name != output_prefix
        or output_prefix in {".", ".."}
    ):
        raise ValueError("output_prefix must be a non-empty filename prefix.")
    if calibrated and not output_prefix.endswith("_calibrated"):
        return f"{output_prefix}_calibrated"
    return output_prefix


def run_validation_comparison(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    modes: tuple[GaugeMode, ...] = ("gauged", "ungauged"),
    folds: tuple[int, ...] = (0,),
    station_cap: int | None = 64,
    station_seed: int = 110,
    checkpoint_seed: int = 110,
    issue_stride_hours: int = 24,
    lstm_batch_size: int = 1024,
    mfgap_batch_size: int = 256,
    device: torch.device | str | None = None,
    output_prefix: str = _DEFAULT_OUTPUT_PREFIX,
    calibration_root: str | Path | None = None,
    checkpoint_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare requested checkpoints on raw or frozen-calibrated validation data."""

    unknown = sorted(set(modes).difference({"gauged", "ungauged"}))
    if unknown or not modes:
        raise ValueError(f"modes must contain gauged/ungauged; received {unknown}")
    if len(folds) != len(set(folds)) or any(
        isinstance(fold, bool) or fold not in range(10) for fold in folds
    ):
        raise ValueError("folds must be unique integers from 0 through 9.")
    for name, value in (
        ("issue_stride_hours", issue_stride_hours),
        ("lstm_batch_size", lstm_batch_size),
        ("mfgap_batch_size", mfgap_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if "ungauged" in modes and not folds:
        raise ValueError("at least one fold is required for ungauged comparison.")
    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    resolved_checkpoint_root = resolve_mfgap_checkpoint_root(
        project, checkpoint_root
    )
    frozen_calibration_root = (
        None
        if calibration_root is None
        else Path(calibration_root).expanduser().resolve()
    )
    resolved_output_prefix = resolve_output_prefix(
        output_prefix, calibrated=frozen_calibration_root is not None
    )
    folds_table = _load_fold_manifest(project)
    selected_device = _resolve_device(device)
    jobs: list[tuple[GaugeMode, int | None]] = []
    if "gauged" in modes:
        jobs.append(("gauged", None))
    if "ungauged" in modes:
        jobs.extend(("ungauged", fold) for fold in folds)

    metric_tables: list[pd.DataFrame] = []
    metadata: list[dict[str, Any]] = []
    for gauge_mode, held_out_fold in jobs:
        common, job_metadata = _predict_pair(
            project_root=project,
            camels_root=camels,
            folds=folds_table,
            gauge_mode=gauge_mode,
            held_out_fold=held_out_fold,
            station_cap=station_cap,
            station_seed=station_seed,
            checkpoint_seed=checkpoint_seed,
            issue_stride_hours=issue_stride_hours,
            lstm_batch_size=lstm_batch_size,
            mfgap_batch_size=mfgap_batch_size,
            device=selected_device,
            calibration_root=frozen_calibration_root,
            mfgap_checkpoint_root=resolved_checkpoint_root,
        )
        metric_tables.append(
            common_support_metrics(
                common,
                gauge_mode=gauge_mode,
                held_out_fold=held_out_fold,
            )
        )
        metadata.append(job_metadata)
        del common

    metrics = pd.concat(metric_tables, ignore_index=True)
    summary = summarize_common_support(metrics)
    prediction_variants = sorted(
        {
            str(
                item.get(
                    "mfgap_prediction_variant",
                    "raw" if frozen_calibration_root is None else "global_affine",
                )
            )
            for item in metadata
        }
    )
    prediction_variant = (
        prediction_variants[0]
        if len(prediction_variants) == 1
        else "+".join(prediction_variants)
    )
    results = project / "Results"
    _atomic_csv(metrics, results / f"{resolved_output_prefix}_metrics.csv")
    _atomic_csv(summary, results / f"{resolved_output_prefix}_summary.csv")
    run_metadata = {
        "purpose": "validation-only model selection; never final test reporting",
        "validation_period": [_VALIDATION_START, _VALIDATION_END],
        "test_data_loaded": False,
        "issue_stride_hours": issue_stride_hours,
        "station_cap": station_cap,
        "station_seed": station_seed,
        "checkpoint_seed": checkpoint_seed,
        "mfgap_checkpoint_root": str(resolved_checkpoint_root),
        "device": str(selected_device),
        "output_prefix": resolved_output_prefix,
        "mfgap_prediction_variant": prediction_variant,
        "calibration_root": (
            None
            if frozen_calibration_root is None
            else str(frozen_calibration_root)
        ),
        "calibration_interpretation": (
            None
            if frozen_calibration_root is None
            else (
                "descriptive validation audit only; calibration coefficients "
                "and candidate selection are frozen from the artifact's "
                "declared pre-2015 blocks"
            )
        ),
        "jobs": metadata,
    }
    metadata_path = results / f"{resolved_output_prefix}_run.json"
    temporary = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    temporary.write_text(json.dumps(run_metadata, indent=2) + "\n")
    temporary.replace(metadata_path)
    return metrics, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--camels-root",
        type=Path,
        default=CAMELSH_ROOT,
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_MFGAP_CHECKPOINT_ROOT,
        help=(
            "MFGAP-X checkpoint root only; LSTM checkpoints remain under "
            "Results/step2_lstm_checkpoints. Relative paths are resolved from "
            "--project-root."
        ),
    )
    parser.add_argument(
        "--mode", choices=("both", "gauged", "ungauged"), default="both"
    )
    parser.add_argument("--folds", type=int, nargs="*", default=[0])
    parser.add_argument(
        "--station-cap",
        type=int,
        default=64,
        help="Deterministic basin cap per comparison; use 0 for all eligible basins.",
    )
    parser.add_argument("--station-seed", type=int, default=110)
    parser.add_argument("--checkpoint-seed", type=int, default=110)
    parser.add_argument("--issue-stride-hours", type=int, default=24)
    parser.add_argument("--lstm-batch-size", type=int, default=1024)
    parser.add_argument("--mfgap-batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument(
        "--output-prefix",
        default=_DEFAULT_OUTPUT_PREFIX,
        help=(
            "Results filename base. Calibration runs automatically append "
            "'_calibrated' so raw files are not overwritten."
        ),
    )
    parser.add_argument(
        "--calibration-root",
        type=Path,
        default=None,
        help=(
            "Optional root of frozen validation-only MFGAP-X calibrators. "
            "Each mode/fold/seed artifact must match its exact checkpoint."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    modes: tuple[GaugeMode, ...] = (
        ("gauged", "ungauged") if args.mode == "both" else (args.mode,)
    )
    station_cap = None if args.station_cap == 0 else args.station_cap
    _, summary = run_validation_comparison(
        project_root=args.project_root,
        camels_root=args.camels_root,
        modes=modes,
        folds=tuple(args.folds),
        station_cap=station_cap,
        station_seed=args.station_seed,
        checkpoint_seed=args.checkpoint_seed,
        issue_stride_hours=args.issue_stride_hours,
        lstm_batch_size=args.lstm_batch_size,
        mfgap_batch_size=args.mfgap_batch_size,
        device=args.device,
        output_prefix=args.output_prefix,
        calibration_root=args.calibration_root,
        checkpoint_root=args.checkpoint_root,
    )
    columns = [
        "gauge_mode",
        "held_out_fold",
        "lead_hours",
        "n_basins",
        "n_common",
        "median_lstm_nse",
        "median_mfgap_nse",
        "median_mfgap_minus_lstm_nse",
        "median_lstm_rmse_mm_h",
        "median_mfgap_rmse_mm_h",
    ]
    print(summary.loc[:, columns].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "apply_validation_calibrator",
    "assert_validation_only",
    "common_support_metrics",
    "join_common_prediction_support",
    "load_validation_calibrator",
    "require_completed_checkpoint",
    "resolve_output_prefix",
    "run_validation_comparison",
    "select_validation_stations",
    "summarize_common_support",
]
