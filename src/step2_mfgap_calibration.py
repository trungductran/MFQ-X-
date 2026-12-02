"""Leakage-safe optional affine calibration for MFGAP-X quantiles.

Calibration is fitted only in the fold-local standardized discharge space.
Each lead receives one strictly positive scale and one intercept, and the same
transform is applied to every quantile.  Quantile order is therefore retained.

The blocked-selection helper fits candidate coefficients on 2006--2010 and
compares that candidate against the identity transform on 2011--2014.  It can
also apply a preregistered point-skill guard that requires better median-basin
KGE, non-inferior NSE/RMSE/MAE, and non-inferior pinball loss independently by
lead.  Every public fitting path rejects timestamps outside the project's
2006--2014 validation period; 2015--2025 test observations can never be
accepted as calibration data.

The explicit gauged station-bias path fits station-by-lead offsets on
2006--2010, selects one shrinkage per lead on 2011--2012, and keeps 2013--2014
as a report-only audit.  It is unavailable to ungauged experiments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from .step2_experiment import TEMPORAL_SPLITS
from .step2_model import DEFAULT_QUANTILES, LEAD_HOURS


CalibrationWeighting = Literal["basin_balanced", "basin_balanced_nse"]
CalibrationCandidatePool = Literal["fixed", "positive_ols_only"]
CalibrationMode = Literal["global_affine", "gauged_station_bias"]

FIXED_CALIBRATION_CANDIDATES = (
    "positive_ols",
    "basin_balanced_bias_only",
    "global_moment_match",
    "basin_median_moment_match",
)

_SCHEMA_VERSION = 1
_STATION_SCHEMA_VERSION = 1
_VALIDATION_START = np.datetime64(TEMPORAL_SPLITS["validation"][0], "ns")
_VALIDATION_END = np.datetime64(TEMPORAL_SPLITS["validation"][1], "ns")
DEFAULT_CALIBRATION_FIT_END = "2010-12-31T23:00:00"
DEFAULT_CALIBRATION_SCORE_START = "2011-01-01T00:00:00"
DEFAULT_STATION_CALIBRATION_SELECTION_END = "2012-12-31T23:00:00"
DEFAULT_STATION_CALIBRATION_AUDIT_START = "2013-01-01T00:00:00"
STATION_BIAS_SHRINKAGES = (0.1, 0.25, 0.5, 0.75)


def _validate_leads(lead_hours: Sequence[int]) -> tuple[int, ...]:
    raw = tuple(lead_hours)
    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in raw
    ):
        raise ValueError("lead_hours must contain integers, not coerced values.")
    leads = tuple(int(value) for value in raw)
    if (
        not leads
        or tuple(sorted(set(leads))) != leads
        or any(value <= 0 for value in leads)
    ):
        raise ValueError("lead_hours must be positive, unique, and strictly increasing.")
    return leads


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in quantiles)
    if (
        not values
        or tuple(sorted(set(values))) != values
        or any(not 0.0 < value < 1.0 for value in values)
        or sum(np.isclose(values, 0.5, rtol=0.0, atol=1e-8)) != 1
    ):
        raise ValueError(
            "quantiles must be strictly increasing inside (0, 1) and contain 0.5."
        )
    return values


def _normalize_station_id(value: object) -> str:
    text = str(value).strip()
    return text.zfill(8) if text.isdigit() else text


def _validation_times(values: Any) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim not in (1, 2) or array.size == 0:
        raise ValueError("verification_times must be a non-empty 1D or 2D array.")
    converted = pd.to_datetime(array.reshape(-1), errors="raise", utc=True)
    if converted.isna().any():
        raise ValueError("verification_times must not contain missing values.")
    timestamps = converted.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    timestamps = timestamps.reshape(array.shape)
    outside = (timestamps < _VALIDATION_START) | (timestamps > _VALIDATION_END)
    if outside.any():
        first = timestamps[outside].reshape(-1)[0]
        raise ValueError(
            "calibration accepts only 2006--2014 validation dates; "
            f"received {first}."
        )
    return timestamps


def _time_matrix(values: Any, n_samples: int, n_leads: int) -> np.ndarray:
    timestamps = _validation_times(values)
    if timestamps.shape == (n_samples,):
        return np.broadcast_to(timestamps[:, None], (n_samples, n_leads))
    if timestamps.shape != (n_samples, n_leads):
        raise ValueError(
            "verification_times must have shape [sample] or [sample, lead]."
        )
    return timestamps


def blocked_validation_masks(
    verification_times: Any,
    *,
    fit_end: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_FIT_END,
    score_start: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_SCORE_START,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint early-fit and later-score validation masks.

    All supplied timestamps are checked before masking.  A test timestamp is
    rejected even if it would otherwise fall outside both selected blocks.
    """

    timestamps = _validation_times(verification_times)
    fit_boundary = pd.Timestamp(fit_end)
    score_boundary = pd.Timestamp(score_start)
    if fit_boundary.tzinfo is not None:
        fit_boundary = fit_boundary.tz_convert("UTC").tz_localize(None)
    if score_boundary.tzinfo is not None:
        score_boundary = score_boundary.tz_convert("UTC").tz_localize(None)
    fit_value = fit_boundary.to_datetime64().astype("datetime64[ns]")
    score_value = score_boundary.to_datetime64().astype("datetime64[ns]")
    if not _VALIDATION_START <= fit_value < score_value <= _VALIDATION_END:
        raise ValueError(
            "blocked boundaries must be ordered and lie inside 2006--2014 validation."
        )
    return timestamps <= fit_value, timestamps >= score_value


def station_calibration_masks(
    verification_times: Any,
    *,
    fit_end: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_FIT_END,
    selection_start: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_SCORE_START,
    selection_end: str | np.datetime64 | pd.Timestamp = (
        DEFAULT_STATION_CALIBRATION_SELECTION_END
    ),
    audit_start: str | np.datetime64 | pd.Timestamp = (
        DEFAULT_STATION_CALIBRATION_AUDIT_START
    ),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint fit, selection, and untouched audit masks.

    Every timestamp is first restricted to 2006--2014.  Coefficients are fit
    through 2010, shrinkage is chosen on 2011--2012, and 2013--2014 is exposed
    only as an audit block.
    """

    timestamps = _validation_times(verification_times)

    def boundary(value: str | np.datetime64 | pd.Timestamp) -> np.datetime64:
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("UTC").tz_localize(None)
        return timestamp.to_datetime64().astype("datetime64[ns]")

    fit_value = boundary(fit_end)
    selection_start_value = boundary(selection_start)
    selection_end_value = boundary(selection_end)
    audit_start_value = boundary(audit_start)
    if not (
        _VALIDATION_START
        <= fit_value
        < selection_start_value
        <= selection_end_value
        < audit_start_value
        <= _VALIDATION_END
    ):
        raise ValueError(
            "station calibration boundaries must define ordered 2006--2014 "
            "fit, selection, and audit blocks."
        )
    fit = timestamps <= fit_value
    selection = (timestamps >= selection_start_value) & (
        timestamps <= selection_end_value
    )
    audit = timestamps >= audit_start_value
    return fit, selection, audit


def _forecast_arrays(
    predictions_standardized: Any,
    observations_standardized: Any,
    lead_hours: Sequence[int],
    quantiles: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[float, ...]]:
    predictions = np.asarray(predictions_standardized, dtype=np.float64)
    observations = np.asarray(observations_standardized, dtype=np.float64)
    leads = _validate_leads(lead_hours)
    levels = _validate_quantiles(quantiles)
    if predictions.ndim != 3:
        raise ValueError("predictions must have shape [sample, lead, quantile].")
    if predictions.shape[1:] != (len(leads), len(levels)):
        raise ValueError("prediction lead/quantile dimensions do not match configuration.")
    if observations.shape != predictions.shape[:2]:
        raise ValueError("observations must have shape [sample, lead].")
    finite_rows = np.isfinite(predictions).all(axis=-1)
    if np.any(np.diff(predictions, axis=-1)[finite_rows] < -1e-10):
        raise ValueError("input predictions contain crossing quantiles.")
    return predictions, observations, leads, levels


def _target_mask(values: Any | None, shape: tuple[int, int]) -> np.ndarray:
    if values is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(values, dtype=bool)
    if mask.shape != shape:
        raise ValueError("target_mask must match observations.")
    return mask


def _station_values(station_ids: Sequence[object], n_samples: int) -> np.ndarray:
    values = np.asarray(
        [_normalize_station_id(value) for value in station_ids], dtype=object
    )
    if values.shape != (n_samples,):
        raise ValueError("station_ids must contain one value per sample.")
    if any(not value for value in values):
        raise ValueError("station_ids must be non-empty.")
    return values


def _basin_std_values(
    station_ids: np.ndarray,
    basin_target_std: Mapping[object, float] | Sequence[float] | None,
    weighting: CalibrationWeighting,
) -> np.ndarray | None:
    if weighting == "basin_balanced":
        return None
    if weighting != "basin_balanced_nse":
        raise ValueError(
            "weighting must be 'basin_balanced' or 'basin_balanced_nse'."
        )
    if basin_target_std is None:
        raise ValueError("basin_target_std is required for NSE*-style weighting.")
    if isinstance(basin_target_std, Mapping):
        lookup = {
            _normalize_station_id(key): float(value)
            for key, value in basin_target_std.items()
        }
        missing = sorted(set(station_ids).difference(lookup))
        if missing:
            raise KeyError(f"basin_target_std is missing stations: {missing[:10]}")
        values = np.asarray([lookup[value] for value in station_ids], dtype=np.float64)
    else:
        values = np.asarray(basin_target_std, dtype=np.float64)
        if values.shape != station_ids.shape:
            raise ValueError("basin_target_std must contain one value per sample.")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("basin_target_std must be finite and non-negative.")
    return values


def _balanced_weights(
    station_ids: np.ndarray,
    valid: np.ndarray,
    basin_std: np.ndarray | None,
) -> np.ndarray:
    selected = station_ids[valid]
    _, inverse, counts = np.unique(selected, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse].astype(np.float64)
    if basin_std is not None:
        weights *= 1.0 / np.square(basin_std[valid] + 0.1)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("calibration weights have no positive finite mass.")
    return weights / total


@dataclass(frozen=True, slots=True)
class LeadAffineQuantileCalibrator:
    """Positive lead-wise affine transform in standardized target space."""

    lead_hours: tuple[int, ...]
    scale: tuple[float, ...]
    offset: tuple[float, ...]
    calibrated_by_lead: tuple[bool, ...]
    weighting: CalibrationWeighting = "basin_balanced"
    fit_start: str | None = None
    fit_end: str | None = None

    def __post_init__(self) -> None:
        leads = _validate_leads(self.lead_hours)
        scale = tuple(float(value) for value in self.scale)
        offset = tuple(float(value) for value in self.offset)
        selected = tuple(bool(value) for value in self.calibrated_by_lead)
        if not (len(scale) == len(offset) == len(selected) == len(leads)):
            raise ValueError("calibration vectors must contain one value per lead.")
        if any(not np.isfinite(value) or value <= 0 for value in scale):
            raise ValueError("every affine scale must be finite and strictly positive.")
        if any(not np.isfinite(value) for value in offset):
            raise ValueError("every affine offset must be finite.")
        for active, slope, intercept in zip(selected, scale, offset, strict=True):
            if not active and (slope != 1.0 or intercept != 0.0):
                raise ValueError("inactive leads must use the exact identity transform.")
        if self.weighting not in ("basin_balanced", "basin_balanced_nse"):
            raise ValueError("unknown calibration weighting.")
        object.__setattr__(self, "lead_hours", leads)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "calibrated_by_lead", selected)

    @classmethod
    def identity(
        cls,
        lead_hours: Sequence[int] = LEAD_HOURS,
        *,
        weighting: CalibrationWeighting = "basin_balanced",
    ) -> "LeadAffineQuantileCalibrator":
        """Create an explicit no-change calibrator."""

        leads = _validate_leads(lead_hours)
        return cls(
            lead_hours=leads,
            scale=(1.0,) * len(leads),
            offset=(0.0,) * len(leads),
            calibrated_by_lead=(False,) * len(leads),
            weighting=weighting,
        )

    @property
    def is_identity(self) -> bool:
        return not any(self.calibrated_by_lead)

    def transform_standardized(
        self,
        predictions_standardized: Any,
        *,
        lead_hours: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Apply calibration to ``[sample, lead, quantile]`` standardized values."""

        values = np.asarray(predictions_standardized, dtype=np.float64)
        if values.ndim != 3 or values.shape[1] != len(self.lead_hours):
            raise ValueError("predictions must have shape [sample, configured lead, quantile].")
        if lead_hours is not None and _validate_leads(lead_hours) != self.lead_hours:
            raise ValueError("prediction lead order differs from the calibrator.")
        finite_rows = np.isfinite(values).all(axis=-1)
        if np.any(np.diff(values, axis=-1)[finite_rows] < -1e-10):
            raise ValueError("input predictions contain crossing quantiles.")
        scale = np.asarray(self.scale)[None, :, None]
        offset = np.asarray(self.offset)[None, :, None]
        transformed = scale * values + offset
        if np.any(np.diff(transformed, axis=-1)[finite_rows] < -1e-10):
            raise RuntimeError("positive affine calibration failed to preserve quantile order.")
        return transformed

    def transform_physical(
        self,
        predictions_mm_h: Any,
        *,
        target_mean: float,
        target_std: float,
        lead_hours: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Calibrate physical values via standardized space and return mm h-1."""

        if not np.isfinite(target_mean):
            raise ValueError("target_mean must be finite.")
        if not np.isfinite(target_std) or target_std <= 0:
            raise ValueError("target_std must be finite and positive.")
        standardized = (np.asarray(predictions_mm_h, dtype=np.float64) - target_mean)
        standardized /= target_std
        transformed = self.transform_standardized(
            standardized, lead_hours=lead_hours
        )
        return transformed * target_std + target_mean

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "space": "fold_local_standardized_specific_discharge",
            "lead_hours": list(self.lead_hours),
            "scale": list(self.scale),
            "offset": list(self.offset),
            "calibrated_by_lead": list(self.calibrated_by_lead),
            "weighting": self.weighting,
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
        }

    def save_json(self, path: str | Path) -> None:
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_json_dict(), indent=2) + "\n")
        os.replace(temporary, destination)

    @classmethod
    def from_json(cls, path: str | Path) -> "LeadAffineQuantileCalibrator":
        payload = json.loads(Path(path).expanduser().read_text())
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError("unsupported calibration schema version.")
        if payload.get("space") != "fold_local_standardized_specific_discharge":
            raise ValueError("calibration JSON has an incompatible target space.")
        required = {
            "lead_hours",
            "scale",
            "offset",
            "calibrated_by_lead",
            "weighting",
            "fit_start",
            "fit_end",
        }
        missing = required.difference(payload)
        if missing:
            raise KeyError(f"calibration JSON is missing fields: {sorted(missing)}")
        return cls(
            lead_hours=tuple(payload["lead_hours"]),
            scale=tuple(payload["scale"]),
            offset=tuple(payload["offset"]),
            calibrated_by_lead=tuple(payload["calibrated_by_lead"]),
            weighting=payload["weighting"],
            fit_start=payload["fit_start"],
            fit_end=payload["fit_end"],
        )


@dataclass(frozen=True, slots=True)
class StationLeadOffsetQuantileCalibrator:
    """Gauged-only station-by-lead additive calibration.

    Offsets live in the checkpoint's standardized discharge space and are
    added unchanged to every quantile.  This preserves both quantile order and
    interval width.  Stations absent from the early-fit basin list receive the
    exact identity transform; this fallback must not be used to claim an
    ungauged calibration result.
    """

    lead_hours: tuple[int, ...]
    station_ids: tuple[str, ...]
    offset: tuple[tuple[float, ...], ...]
    calibrated_by_lead: tuple[bool, ...]
    shrinkage_by_lead: tuple[float, ...]
    fit_start: str | None = None
    fit_end: str | None = None

    def __post_init__(self) -> None:
        leads = _validate_leads(self.lead_hours)
        stations = tuple(_normalize_station_id(value) for value in self.station_ids)
        selected = tuple(bool(value) for value in self.calibrated_by_lead)
        shrinkage = tuple(float(value) for value in self.shrinkage_by_lead)
        offsets = tuple(tuple(float(value) for value in row) for row in self.offset)
        if not stations or len(stations) != len(set(stations)):
            raise ValueError("station_ids must be non-empty and unique.")
        if len(selected) != len(leads) or len(shrinkage) != len(leads):
            raise ValueError("lead selection vectors must contain one value per lead.")
        if len(offsets) != len(stations) or any(
            len(row) != len(leads) for row in offsets
        ):
            raise ValueError("offset must have shape [station, lead].")
        if any(not np.isfinite(value) for row in offsets for value in row):
            raise ValueError("station offsets must be finite.")
        if any(
            not np.isfinite(value) or value < 0.0 or value > 1.0
            for value in shrinkage
        ):
            raise ValueError("shrinkage values must be finite and lie in [0, 1].")
        offset_array = np.asarray(offsets, dtype=np.float64)
        for index, active in enumerate(selected):
            if not active and (
                shrinkage[index] != 0.0 or np.any(offset_array[:, index] != 0.0)
            ):
                raise ValueError("inactive leads must use the exact identity transform.")
            if active and shrinkage[index] <= 0.0:
                raise ValueError("active leads must record positive shrinkage.")
        object.__setattr__(self, "lead_hours", leads)
        object.__setattr__(self, "station_ids", stations)
        object.__setattr__(self, "offset", offsets)
        object.__setattr__(self, "calibrated_by_lead", selected)
        object.__setattr__(self, "shrinkage_by_lead", shrinkage)

    @property
    def is_identity(self) -> bool:
        return not any(self.calibrated_by_lead)

    def transform_standardized(
        self,
        predictions_standardized: Any,
        station_ids: Sequence[object],
        *,
        lead_hours: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Apply station offsets to ``[sample, lead, quantile]`` predictions."""

        values = np.asarray(predictions_standardized, dtype=np.float64)
        if values.ndim != 3 or values.shape[1] != len(self.lead_hours):
            raise ValueError("predictions must have shape [sample, configured lead, quantile].")
        if lead_hours is not None and _validate_leads(lead_hours) != self.lead_hours:
            raise ValueError("prediction lead order differs from the calibrator.")
        stations = _station_values(station_ids, values.shape[0])
        finite_rows = np.isfinite(values).all(axis=-1)
        if np.any(np.diff(values, axis=-1)[finite_rows] < -1e-10):
            raise ValueError("input predictions contain crossing quantiles.")
        lookup = {station: index for index, station in enumerate(self.station_ids)}
        row_offset = np.zeros((len(stations), len(self.lead_hours)), dtype=np.float64)
        known = np.asarray([station in lookup for station in stations], dtype=bool)
        if known.any():
            indices = np.asarray([lookup[station] for station in stations[known]])
            row_offset[known] = np.asarray(self.offset, dtype=np.float64)[indices]
        transformed = values + row_offset[:, :, None]
        if np.any(np.diff(transformed, axis=-1)[finite_rows] < -1e-10):
            raise RuntimeError("station offset calibration produced crossing quantiles.")
        return transformed

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _STATION_SCHEMA_VERSION,
            "calibrator_type": "gauged_station_lead_offset",
            "space": "fold_local_standardized_specific_discharge",
            "unknown_station_policy": "identity",
            "lead_hours": list(self.lead_hours),
            "station_ids": list(self.station_ids),
            "offset": [list(row) for row in self.offset],
            "calibrated_by_lead": list(self.calibrated_by_lead),
            "shrinkage_by_lead": list(self.shrinkage_by_lead),
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
        }

    def save_json(self, path: str | Path) -> None:
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_json_dict(), indent=2) + "\n")
        os.replace(temporary, destination)

    @classmethod
    def from_json(cls, path: str | Path) -> "StationLeadOffsetQuantileCalibrator":
        payload = json.loads(Path(path).expanduser().read_text())
        if payload.get("schema_version") != _STATION_SCHEMA_VERSION:
            raise ValueError("unsupported station calibration schema version.")
        if payload.get("calibrator_type") != "gauged_station_lead_offset":
            raise ValueError("calibration JSON is not a station offset calibrator.")
        if payload.get("space") != "fold_local_standardized_specific_discharge":
            raise ValueError("calibration JSON has an incompatible target space.")
        if payload.get("unknown_station_policy") != "identity":
            raise ValueError("station calibration must use identity for unknown basins.")
        required = {
            "lead_hours",
            "station_ids",
            "offset",
            "calibrated_by_lead",
            "shrinkage_by_lead",
            "fit_start",
            "fit_end",
        }
        missing = required.difference(payload)
        if missing:
            raise KeyError(f"calibration JSON is missing fields: {sorted(missing)}")
        return cls(
            lead_hours=tuple(payload["lead_hours"]),
            station_ids=tuple(payload["station_ids"]),
            offset=tuple(tuple(row) for row in payload["offset"]),
            calibrated_by_lead=tuple(payload["calibrated_by_lead"]),
            shrinkage_by_lead=tuple(payload["shrinkage_by_lead"]),
            fit_start=payload["fit_start"],
            fit_end=payload["fit_end"],
        )


FrozenQuantileCalibrator = (
    LeadAffineQuantileCalibrator | StationLeadOffsetQuantileCalibrator
)


def load_quantile_calibrator(path: str | Path) -> FrozenQuantileCalibrator:
    """Load either the legacy global schema or explicit station schema."""

    source = Path(path).expanduser()
    payload = json.loads(source.read_text())
    if payload.get("calibrator_type") == "gauged_station_lead_offset":
        return StationLeadOffsetQuantileCalibrator.from_json(source)
    return LeadAffineQuantileCalibrator.from_json(source)


def fit_validation_affine_calibrator(
    predictions_standardized: Any,
    observations_standardized: Any,
    station_ids: Sequence[object],
    verification_times: Any,
    *,
    lead_hours: Sequence[int] = LEAD_HOURS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    target_mask: Any | None = None,
    weighting: CalibrationWeighting = "basin_balanced",
    basin_target_std: Mapping[object, float] | Sequence[float] | None = None,
    minimum_samples: int = 100,
    minimum_basins: int = 3,
    minimum_scale: float = 1e-3,
    ridge_to_identity: float = 1e-3,
) -> LeadAffineQuantileCalibrator:
    """Fit validation-only positive affine coefficients from median forecasts."""

    if minimum_samples <= 0 or minimum_basins <= 0:
        raise ValueError("minimum_samples and minimum_basins must be positive.")
    if not np.isfinite(minimum_scale) or minimum_scale <= 0:
        raise ValueError("minimum_scale must be finite and positive.")
    if not np.isfinite(ridge_to_identity) or ridge_to_identity < 0:
        raise ValueError("ridge_to_identity must be finite and non-negative.")
    predictions, observations, leads, levels = _forecast_arrays(
        predictions_standardized,
        observations_standardized,
        lead_hours,
        quantiles,
    )
    n_samples, n_leads = observations.shape
    timestamps = _time_matrix(verification_times, n_samples, n_leads)
    stations = _station_values(station_ids, n_samples)
    mask = _target_mask(target_mask, observations.shape)
    basin_std = _basin_std_values(stations, basin_target_std, weighting)
    median_index = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
    median = predictions[..., median_index]

    scales: list[float] = []
    offsets: list[float] = []
    calibrated: list[bool] = []
    used_times: list[np.ndarray] = []
    for lead_index in range(n_leads):
        valid = (
            mask[:, lead_index]
            & np.isfinite(observations[:, lead_index])
            & np.isfinite(median[:, lead_index])
        )
        station_count = len(np.unique(stations[valid]))
        if int(valid.sum()) < minimum_samples or station_count < minimum_basins:
            scales.append(1.0)
            offsets.append(0.0)
            calibrated.append(False)
            continue
        weights = _balanced_weights(stations, valid, basin_std)
        x = median[valid, lead_index]
        y = observations[valid, lead_index]
        x_mean = float(np.sum(weights * x))
        y_mean = float(np.sum(weights * y))
        centered_x = x - x_mean
        centered_y = y - y_mean
        variance = float(np.sum(weights * np.square(centered_x)))
        if not np.isfinite(variance) or variance <= np.finfo(np.float64).eps:
            scales.append(1.0)
            offsets.append(0.0)
            calibrated.append(False)
            continue
        covariance = float(np.sum(weights * centered_x * centered_y))
        slope = (covariance + ridge_to_identity) / (variance + ridge_to_identity)
        slope = max(float(slope), minimum_scale)
        intercept = y_mean - slope * x_mean
        if not np.isfinite(slope) or not np.isfinite(intercept):
            scales.append(1.0)
            offsets.append(0.0)
            calibrated.append(False)
            continue
        scales.append(slope)
        offsets.append(float(intercept))
        calibrated.append(True)
        used_times.append(timestamps[valid, lead_index])

    fit_start = None
    fit_end = None
    if used_times:
        joined = np.concatenate(used_times)
        fit_start = np.datetime_as_string(joined.min(), unit="h")
        fit_end = np.datetime_as_string(joined.max(), unit="h")
    return LeadAffineQuantileCalibrator(
        lead_hours=leads,
        scale=tuple(scales),
        offset=tuple(offsets),
        calibrated_by_lead=tuple(calibrated),
        weighting=weighting,
        fit_start=fit_start,
        fit_end=fit_end,
    )


def _fit_validation_location_scale_calibrator(
    predictions_standardized: Any,
    observations_standardized: Any,
    station_ids: Sequence[object],
    verification_times: Any,
    *,
    method: Literal["global", "basin_median", "bias_only"],
    lead_hours: Sequence[int],
    quantiles: Sequence[float],
    target_mask: Any,
    weighting: CalibrationWeighting,
    basin_target_std: Mapping[object, float] | Sequence[float] | None,
    minimum_samples: int,
    minimum_basins: int,
    minimum_scale: float,
    minimum_basin_samples: int,
) -> LeadAffineQuantileCalibrator:
    """Fit preregistered location/scale candidates on validation data."""

    if method not in ("global", "basin_median", "bias_only"):
        raise ValueError("unknown location/scale method.")
    if minimum_samples <= 0 or minimum_basins <= 0:
        raise ValueError("minimum_samples and minimum_basins must be positive.")
    if minimum_basin_samples <= 1:
        raise ValueError("minimum_basin_samples must be greater than one.")
    if not np.isfinite(minimum_scale) or minimum_scale <= 0:
        raise ValueError("minimum_scale must be finite and positive.")
    predictions, observations, leads, levels = _forecast_arrays(
        predictions_standardized,
        observations_standardized,
        lead_hours,
        quantiles,
    )
    n_samples, n_leads = observations.shape
    timestamps = _time_matrix(verification_times, n_samples, n_leads)
    stations = _station_values(station_ids, n_samples)
    mask = _target_mask(target_mask, observations.shape)
    basin_std = _basin_std_values(stations, basin_target_std, weighting)
    median_index = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
    median = predictions[..., median_index]
    epsilon = np.finfo(np.float64).eps

    scales: list[float] = []
    offsets: list[float] = []
    calibrated: list[bool] = []
    used_times: list[np.ndarray] = []
    for lead_index in range(n_leads):
        valid = (
            mask[:, lead_index]
            & np.isfinite(observations[:, lead_index])
            & np.isfinite(median[:, lead_index])
        )
        valid_stations = np.unique(stations[valid])
        if int(valid.sum()) < minimum_samples or len(valid_stations) < minimum_basins:
            scales.append(1.0)
            offsets.append(0.0)
            calibrated.append(False)
            continue

        if method in ("global", "bias_only"):
            weights = _balanced_weights(stations, valid, basin_std)
            x = median[valid, lead_index]
            y = observations[valid, lead_index]
            x_mean = float(np.sum(weights * x))
            y_mean = float(np.sum(weights * y))
            if method == "bias_only":
                slope = 1.0
            else:
                x_variance = float(np.sum(weights * np.square(x - x_mean)))
                y_variance = float(np.sum(weights * np.square(y - y_mean)))
                if (
                    not np.isfinite(x_variance)
                    or not np.isfinite(y_variance)
                    or x_variance <= epsilon
                    or y_variance < 0.0
                ):
                    scales.append(1.0)
                    offsets.append(0.0)
                    calibrated.append(False)
                    continue
                slope = max(
                    float(np.sqrt(max(y_variance, 0.0) / x_variance)),
                    minimum_scale,
                )
            intercept = y_mean - slope * x_mean
            fitted_times = timestamps[valid, lead_index]
        else:
            basin_slopes: list[float] = []
            basin_offsets: list[float] = []
            basin_times: list[np.ndarray] = []
            usable_samples = 0
            for station in valid_stations:
                basin_valid = valid & (stations == station)
                count = int(basin_valid.sum())
                if count < minimum_basin_samples:
                    continue
                x = median[basin_valid, lead_index]
                y = observations[basin_valid, lead_index]
                x_mean = float(x.mean())
                y_mean = float(y.mean())
                x_variance = float(np.mean(np.square(x - x_mean)))
                y_variance = float(np.mean(np.square(y - y_mean)))
                if (
                    not np.isfinite(x_variance)
                    or not np.isfinite(y_variance)
                    or x_variance <= epsilon
                    or y_variance < 0.0
                ):
                    continue
                basin_slope = max(
                    float(np.sqrt(max(y_variance, 0.0) / x_variance)),
                    minimum_scale,
                )
                basin_offset = y_mean - basin_slope * x_mean
                if not np.isfinite(basin_slope) or not np.isfinite(basin_offset):
                    continue
                basin_slopes.append(basin_slope)
                basin_offsets.append(float(basin_offset))
                basin_times.append(timestamps[basin_valid, lead_index])
                usable_samples += count
            if (
                len(basin_slopes) < minimum_basins
                or usable_samples < minimum_samples
            ):
                scales.append(1.0)
                offsets.append(0.0)
                calibrated.append(False)
                continue
            # Each usable basin supplies exactly one coefficient pair.  The
            # component-wise median is therefore basin-balanced and resistant
            # to a minority of extreme hydrologic regimes.
            slope = max(float(np.median(basin_slopes)), minimum_scale)
            intercept = float(np.median(basin_offsets))
            fitted_times = np.concatenate(basin_times)

        if not np.isfinite(slope) or not np.isfinite(intercept):
            scales.append(1.0)
            offsets.append(0.0)
            calibrated.append(False)
            continue
        scales.append(float(slope))
        offsets.append(float(intercept))
        calibrated.append(True)
        used_times.append(fitted_times)

    fit_start = None
    fit_end = None
    if used_times:
        joined = np.concatenate(used_times)
        fit_start = np.datetime_as_string(joined.min(), unit="h")
        fit_end = np.datetime_as_string(joined.max(), unit="h")
    return LeadAffineQuantileCalibrator(
        lead_hours=leads,
        scale=tuple(scales),
        offset=tuple(offsets),
        calibrated_by_lead=tuple(calibrated),
        weighting=weighting,
        fit_start=fit_start,
        fit_end=fit_end,
    )


def _pinball_scores(
    predictions: np.ndarray,
    observations: np.ndarray,
    stations: np.ndarray,
    mask: np.ndarray,
    levels: tuple[float, ...],
    basin_std: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    losses = np.full(observations.shape[1], np.nan, dtype=np.float64)
    counts = np.zeros(observations.shape[1], dtype=np.int64)
    basin_counts = np.zeros(observations.shape[1], dtype=np.int64)
    level_array = np.asarray(levels, dtype=np.float64)
    for lead_index in range(observations.shape[1]):
        valid = (
            mask[:, lead_index]
            & np.isfinite(observations[:, lead_index])
            & np.isfinite(predictions[:, lead_index]).all(axis=-1)
        )
        counts[lead_index] = int(valid.sum())
        basin_counts[lead_index] = len(np.unique(stations[valid]))
        if not valid.any():
            continue
        weights = _balanced_weights(stations, valid, basin_std)
        error = observations[valid, lead_index, None] - predictions[valid, lead_index]
        pinball = np.maximum(
            level_array[None, :] * error,
            (level_array[None, :] - 1.0) * error,
        ).mean(axis=-1)
        losses[lead_index] = float(np.sum(weights * pinball))
    return losses, counts, basin_counts


def _point_metrics(observation: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - observation
    result = {
        "nse": np.nan,
        "kge": np.nan,
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
    }
    if len(observation) < 2:
        return result
    anomaly = observation - observation.mean()
    denominator = float(np.dot(anomaly, anomaly))
    if denominator > 0:
        result["nse"] = float(1.0 - np.dot(error, error) / denominator)
    observed_std = float(observation.std(ddof=1))
    predicted_std = float(prediction.std(ddof=1))
    observed_mean = float(observation.mean())
    if observed_std > 0 and predicted_std > 0 and observed_mean != 0:
        correlation = float(np.corrcoef(observation, prediction)[0, 1])
        alpha = predicted_std / observed_std
        beta = float(prediction.mean()) / observed_mean
        result["kge"] = float(
            1.0
            - np.sqrt(
                (correlation - 1.0) ** 2
                + (alpha - 1.0) ** 2
                + (beta - 1.0) ** 2
            )
        )
    return result


def _basin_point_summaries(
    predictions: np.ndarray,
    observations: np.ndarray,
    stations: np.ndarray,
    mask: np.ndarray,
    *,
    median_index: int,
    target_mean: float,
    target_std: float,
    minimum_pairs: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    metrics = {
        name: np.full(observations.shape[1], np.nan, dtype=np.float64)
        for name in ("nse", "kge", "rmse", "mae")
    }
    scored_basins = np.zeros(observations.shape[1], dtype=np.int64)
    station_groups = [
        np.flatnonzero(stations == station) for station in np.unique(stations)
    ]
    for lead_index in range(observations.shape[1]):
        values: dict[str, list[float]] = {name: [] for name in metrics}
        for rows in station_groups:
            valid = (
                mask[rows, lead_index]
                & np.isfinite(observations[rows, lead_index])
                & np.isfinite(predictions[rows, lead_index, median_index])
            )
            if int(valid.sum()) < minimum_pairs:
                continue
            selected = rows[valid]
            observed = observations[selected, lead_index] * target_std + target_mean
            predicted = (
                predictions[selected, lead_index, median_index] * target_std
                + target_mean
            )
            result = _point_metrics(observed, predicted)
            for name, value in result.items():
                if np.isfinite(value):
                    values[name].append(value)
        scored_basins[lead_index] = len(values["kge"])
        for name in metrics:
            if values[name]:
                metrics[name][lead_index] = float(np.median(values[name]))
    return metrics, scored_basins


def _basin_point_values(
    predictions: np.ndarray,
    observations: np.ndarray,
    stations: np.ndarray,
    mask: np.ndarray,
    *,
    median_index: int,
    target_mean: float,
    target_std: float,
    minimum_pairs: int,
) -> tuple[tuple[str, ...], dict[str, np.ndarray], np.ndarray]:
    """Return station-aligned point metrics for paired calibration guards."""

    unique_stations = tuple(sorted(np.unique(stations).tolist()))
    shape = (len(unique_stations), observations.shape[1])
    metrics = {
        name: np.full(shape, np.nan, dtype=np.float64)
        for name in ("nse", "kge", "rmse", "mae")
    }
    counts = np.zeros(shape, dtype=np.int64)
    for station_index, station in enumerate(unique_stations):
        rows = np.flatnonzero(stations == station)
        for lead_index in range(observations.shape[1]):
            valid = (
                mask[rows, lead_index]
                & np.isfinite(observations[rows, lead_index])
                & np.isfinite(predictions[rows, lead_index, median_index])
            )
            count = int(valid.sum())
            counts[station_index, lead_index] = count
            if count < minimum_pairs:
                continue
            selected = rows[valid]
            observed = observations[selected, lead_index] * target_std + target_mean
            predicted = (
                predictions[selected, lead_index, median_index] * target_std
                + target_mean
            )
            result = _point_metrics(observed, predicted)
            for name, value in result.items():
                if np.isfinite(value):
                    metrics[name][station_index, lead_index] = value
    return unique_stations, metrics, counts


def _paired_metric_delta(
    candidate: np.ndarray,
    identity: np.ndarray,
    lead_index: int,
) -> tuple[float, int]:
    valid = np.isfinite(candidate[:, lead_index]) & np.isfinite(
        identity[:, lead_index]
    )
    if not valid.any():
        return np.nan, 0
    return (
        float(np.median(candidate[valid, lead_index] - identity[valid, lead_index])),
        int(valid.sum()),
    )


def _best_ranked_candidate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return the highest rank, resolving numerical ties by fixed pool order."""

    if not rows:
        raise ValueError("candidate ranking requires at least one row.")
    best = rows[0]
    for row in rows[1:]:
        value = float(row["selection_rank_value"])
        best_value = float(best["selection_rank_value"])
        if value > best_value and not np.isclose(
            value, best_value, rtol=1e-10, atol=1e-12
        ):
            best = row
    return best


@dataclass(frozen=True, slots=True)
class BlockedCalibrationSelection:
    """Selected calibrator and validation-only selection audit tables."""

    calibrator: LeadAffineQuantileCalibrator
    diagnostics: pd.DataFrame
    candidate_diagnostics: pd.DataFrame


def fit_select_blocked_validation_calibrator(
    predictions_standardized: Any,
    observations_standardized: Any,
    station_ids: Sequence[object],
    verification_times: Any,
    *,
    lead_hours: Sequence[int] = LEAD_HOURS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    target_mask: Any | None = None,
    weighting: CalibrationWeighting = "basin_balanced",
    basin_target_std: Mapping[object, float] | Sequence[float] | None = None,
    fit_end: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_FIT_END,
    score_start: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_SCORE_START,
    minimum_samples: int = 100,
    minimum_basins: int = 3,
    minimum_scale: float = 1e-3,
    ridge_to_identity: float = 1e-3,
    candidate_pool: CalibrationCandidatePool = "fixed",
    moment_minimum_basin_samples: int = 20,
    minimum_pinball_improvement: float = 0.0,
    point_skill_guard: bool = False,
    point_target_mean: float | None = None,
    point_target_std: float | None = None,
    point_guard_minimum_pairs: int = 20,
    minimum_kge_improvement: float = 0.0,
    nse_noninferiority_tolerance: float = 0.0,
    rmse_noninferiority_tolerance_mm_h: float = 0.0,
    mae_noninferiority_tolerance_mm_h: float = 0.0,
    pinball_noninferiority_tolerance: float = 0.0,
) -> BlockedCalibrationSelection:
    """Fit an early candidate pool and select versus identity on later data.

    When ``point_skill_guard`` is enabled, the later validation block is also
    scored in physical discharge units.  From the preregistered pool, the
    passing candidate with the greatest median-basin KGE improvement is
    selected independently by lead.  A candidate passes only when KGE improves
    strictly by more than
    ``minimum_kge_improvement``, its NSE, RMSE, and MAE are non-inferior within
    the declared tolerances, and its pinball loss is non-inferior.  These rules
    are evaluated per lead and fall back to the identity transform on failure.

    ``positive_ols_only`` retains the original blocked-fitting candidate for
    reproducibility.  It does not change the direct
    :func:`fit_validation_affine_calibrator` API or calibrator JSON schema.
    """

    if minimum_pinball_improvement < 0 or not np.isfinite(
        minimum_pinball_improvement
    ):
        raise ValueError("minimum_pinball_improvement must be finite and non-negative.")
    if not isinstance(point_skill_guard, bool):
        raise ValueError("point_skill_guard must be a boolean.")
    if candidate_pool not in ("fixed", "positive_ols_only"):
        raise ValueError("candidate_pool must be 'fixed' or 'positive_ols_only'.")
    if (
        isinstance(moment_minimum_basin_samples, bool)
        or not isinstance(moment_minimum_basin_samples, (int, np.integer))
        or moment_minimum_basin_samples <= 1
    ):
        raise ValueError("moment_minimum_basin_samples must be greater than one.")
    if (
        isinstance(point_guard_minimum_pairs, bool)
        or not isinstance(point_guard_minimum_pairs, (int, np.integer))
        or point_guard_minimum_pairs <= 0
    ):
        raise ValueError("point_guard_minimum_pairs must be a positive integer.")
    tolerance_values = {
        "minimum_kge_improvement": minimum_kge_improvement,
        "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
        "rmse_noninferiority_tolerance_mm_h": (
            rmse_noninferiority_tolerance_mm_h
        ),
        "mae_noninferiority_tolerance_mm_h": mae_noninferiority_tolerance_mm_h,
        "pinball_noninferiority_tolerance": pinball_noninferiority_tolerance,
    }
    for name, value in tolerance_values.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if point_skill_guard:
        if point_target_mean is None or not np.isfinite(point_target_mean):
            raise ValueError(
                "point_target_mean must be finite when point_skill_guard is enabled."
            )
        if (
            point_target_std is None
            or not np.isfinite(point_target_std)
            or point_target_std <= 0
        ):
            raise ValueError(
                "point_target_std must be positive and finite when "
                "point_skill_guard is enabled."
            )
    predictions, observations, leads, levels = _forecast_arrays(
        predictions_standardized,
        observations_standardized,
        lead_hours,
        quantiles,
    )
    n_samples, n_leads = observations.shape
    timestamps = _time_matrix(verification_times, n_samples, n_leads)
    early, later = blocked_validation_masks(
        timestamps, fit_end=fit_end, score_start=score_start
    )
    base_mask = _target_mask(target_mask, observations.shape)
    stations = _station_values(station_ids, n_samples)
    basin_std = _basin_std_values(stations, basin_target_std, weighting)
    positive_ols = fit_validation_affine_calibrator(
        predictions,
        observations,
        stations,
        timestamps,
        lead_hours=leads,
        quantiles=levels,
        target_mask=base_mask & early,
        weighting=weighting,
        basin_target_std=basin_target_std,
        minimum_samples=minimum_samples,
        minimum_basins=minimum_basins,
        minimum_scale=minimum_scale,
        ridge_to_identity=ridge_to_identity,
    )
    candidates: list[tuple[str, LeadAffineQuantileCalibrator]] = [
        ("positive_ols", positive_ols)
    ]
    if candidate_pool == "fixed":
        candidates.extend(
            (
                (
                    "basin_balanced_bias_only",
                    _fit_validation_location_scale_calibrator(
                        predictions,
                        observations,
                        stations,
                        timestamps,
                        method="bias_only",
                        lead_hours=leads,
                        quantiles=levels,
                        target_mask=base_mask & early,
                        weighting=weighting,
                        basin_target_std=basin_target_std,
                        minimum_samples=minimum_samples,
                        minimum_basins=minimum_basins,
                        minimum_scale=minimum_scale,
                        minimum_basin_samples=moment_minimum_basin_samples,
                    ),
                ),
                (
                    "global_moment_match",
                    _fit_validation_location_scale_calibrator(
                        predictions,
                        observations,
                        stations,
                        timestamps,
                        method="global",
                        lead_hours=leads,
                        quantiles=levels,
                        target_mask=base_mask & early,
                        weighting=weighting,
                        basin_target_std=basin_target_std,
                        minimum_samples=minimum_samples,
                        minimum_basins=minimum_basins,
                        minimum_scale=minimum_scale,
                        minimum_basin_samples=moment_minimum_basin_samples,
                    ),
                ),
                (
                    "basin_median_moment_match",
                    _fit_validation_location_scale_calibrator(
                        predictions,
                        observations,
                        stations,
                        timestamps,
                        method="basin_median",
                        lead_hours=leads,
                        quantiles=levels,
                        target_mask=base_mask & early,
                        weighting=weighting,
                        basin_target_std=basin_target_std,
                        minimum_samples=minimum_samples,
                        minimum_basins=minimum_basins,
                        minimum_scale=minimum_scale,
                        minimum_basin_samples=moment_minimum_basin_samples,
                    ),
                ),
            )
        )
    score_mask = base_mask & later
    identity_loss, score_count, score_basins = _pinball_scores(
        predictions, observations, stations, score_mask, levels, basin_std
    )
    candidate_predictions = {
        name: calibrator.transform_standardized(predictions)
        for name, calibrator in candidates
    }
    candidate_loss = {
        name: _pinball_scores(
            values,
            observations,
            stations,
            score_mask,
            levels,
            basin_std,
        )[0]
        for name, values in candidate_predictions.items()
    }
    point_metric_names = ("nse", "kge", "rmse", "mae")
    identity_point = {
        name: np.full(n_leads, np.nan, dtype=np.float64)
        for name in point_metric_names
    }
    identity_point_basins = np.zeros(n_leads, dtype=np.int64)
    candidate_point: dict[str, dict[str, np.ndarray]] = {}
    candidate_point_basins: dict[str, np.ndarray] = {}
    if point_skill_guard:
        median_index = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
        identity_point, identity_point_basins = _basin_point_summaries(
            predictions,
            observations,
            stations,
            score_mask,
            median_index=median_index,
            target_mean=float(point_target_mean),
            target_std=float(point_target_std),
            minimum_pairs=point_guard_minimum_pairs,
        )
        for name, values in candidate_predictions.items():
            metrics, basin_counts = _basin_point_summaries(
                values,
                observations,
                stations,
                score_mask,
                median_index=median_index,
                target_mean=float(point_target_mean),
                target_std=float(point_target_std),
                minimum_pairs=point_guard_minimum_pairs,
            )
            candidate_point[name] = metrics
            candidate_point_basins[name] = basin_counts
    else:
        for name, _ in candidates:
            candidate_point[name] = {
                metric: np.full(n_leads, np.nan, dtype=np.float64)
                for metric in point_metric_names
            }
            candidate_point_basins[name] = np.zeros(n_leads, dtype=np.int64)

    scales: list[float] = []
    offsets: list[float] = []
    selected: list[bool] = []
    rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for index, lead in enumerate(leads):
        enough_score = (
            score_count[index] >= minimum_samples
            and score_basins[index] >= minimum_basins
        )
        raw_nse = identity_point["nse"][index]
        raw_kge = identity_point["kge"][index]
        raw_rmse = identity_point["rmse"][index]
        raw_mae = identity_point["mae"][index]
        evaluations: list[dict[str, Any]] = []
        for order, (name, calibrator) in enumerate(candidates):
            improvement = identity_loss[index] - candidate_loss[name][index]
            pinball_guard_pass = bool(
                np.isfinite(improvement)
                and improvement + pinball_noninferiority_tolerance
                >= minimum_pinball_improvement
            )
            point_basins = int(
                min(
                    identity_point_basins[index],
                    candidate_point_basins[name][index],
                )
            )
            enough_point_score = point_basins >= minimum_basins
            calibrated_nse = candidate_point[name]["nse"][index]
            calibrated_kge = candidate_point[name]["kge"][index]
            calibrated_rmse = candidate_point[name]["rmse"][index]
            calibrated_mae = candidate_point[name]["mae"][index]
            kge_improvement = calibrated_kge - raw_kge
            kge_guard_pass = bool(
                np.isfinite(raw_kge)
                and np.isfinite(calibrated_kge)
                and kge_improvement > minimum_kge_improvement
            )
            nse_guard_pass = bool(
                np.isfinite(raw_nse)
                and np.isfinite(calibrated_nse)
                and calibrated_nse >= raw_nse - nse_noninferiority_tolerance
            )
            rmse_guard_pass = bool(
                np.isfinite(raw_rmse)
                and np.isfinite(calibrated_rmse)
                and calibrated_rmse
                <= raw_rmse + rmse_noninferiority_tolerance_mm_h
            )
            mae_guard_pass = bool(
                np.isfinite(raw_mae)
                and np.isfinite(calibrated_mae)
                and calibrated_mae
                <= raw_mae + mae_noninferiority_tolerance_mm_h
            )
            point_guard_pass = bool(
                enough_point_score
                and kge_guard_pass
                and nse_guard_pass
                and rmse_guard_pass
                and mae_guard_pass
            )
            if point_skill_guard:
                selection_guard_pass = pinball_guard_pass and point_guard_pass
                rank_value = kge_improvement
                rank_metric = "median_basin_kge_improvement"
            else:
                selection_guard_pass = bool(
                    np.isfinite(improvement)
                    and improvement > minimum_pinball_improvement
                )
                rank_value = improvement
                rank_metric = "basin_balanced_pinball_improvement"
            candidate_available = bool(calibrator.calibrated_by_lead[index])
            selection_guard_pass = bool(
                candidate_available and enough_score and selection_guard_pass
            )
            evaluations.append(
                {
                    "lead_hours": lead,
                    "candidate_name": name,
                    "candidate_order": order,
                    "candidate_available": candidate_available,
                    "candidate_scale": calibrator.scale[index],
                    "candidate_offset": calibrator.offset[index],
                    "candidate_fit_start": calibrator.fit_start,
                    "candidate_fit_end": calibrator.fit_end,
                    "score_samples": int(score_count[index]),
                    "score_basins": int(score_basins[index]),
                    "identity_pinball": identity_loss[index],
                    "calibrated_pinball": candidate_loss[name][index],
                    "pinball_improvement": improvement,
                    "minimum_pinball_improvement": minimum_pinball_improvement,
                    "pinball_noninferiority_tolerance": (
                        pinball_noninferiority_tolerance
                    ),
                    "pinball_guard_pass": pinball_guard_pass,
                    "point_skill_guard_enabled": point_skill_guard,
                    "point_guard_minimum_pairs": point_guard_minimum_pairs,
                    "point_score_basins": point_basins,
                    "raw_median_kge": raw_kge,
                    "calibrated_median_kge": calibrated_kge,
                    "kge_improvement": kge_improvement,
                    "minimum_kge_improvement_strict": minimum_kge_improvement,
                    "kge_guard_pass": kge_guard_pass,
                    "raw_median_nse": raw_nse,
                    "calibrated_median_nse": calibrated_nse,
                    "nse_noninferiority_tolerance": (
                        nse_noninferiority_tolerance
                    ),
                    "nse_guard_pass": nse_guard_pass,
                    "raw_median_rmse_mm_h": raw_rmse,
                    "calibrated_median_rmse_mm_h": calibrated_rmse,
                    "rmse_noninferiority_tolerance_mm_h": (
                        rmse_noninferiority_tolerance_mm_h
                    ),
                    "rmse_guard_pass": rmse_guard_pass,
                    "raw_median_mae_mm_h": raw_mae,
                    "calibrated_median_mae_mm_h": calibrated_mae,
                    "mae_noninferiority_tolerance_mm_h": (
                        mae_noninferiority_tolerance_mm_h
                    ),
                    "mae_guard_pass": mae_guard_pass,
                    "point_skill_guard_pass": point_guard_pass,
                    "selection_guard_pass": selection_guard_pass,
                    "selection_rank_metric": rank_metric,
                    "selection_rank_value": rank_value,
                }
            )

        passing = [row for row in evaluations if row["selection_guard_pass"]]
        winner = _best_ranked_candidate(passing) if passing else None
        rankable = [
            row
            for row in evaluations
            if row["candidate_available"]
            and np.isfinite(row["selection_rank_value"])
        ]
        decision = _best_ranked_candidate(rankable) if rankable else evaluations[0]
        if winner is not None:
            decision = winner
        selected_name = "identity" if winner is None else winner["candidate_name"]
        use_calibration = winner is not None
        if winner is None:
            scales.append(1.0)
            offsets.append(0.0)
        else:
            scales.append(float(winner["candidate_scale"]))
            offsets.append(float(winner["candidate_offset"]))
        selected.append(use_calibration)
        for candidate_row in evaluations:
            candidate_row["selected_candidate"] = (
                candidate_row["candidate_name"] == selected_name
            )
            candidate_row["selected_candidate_name"] = selected_name
            candidate_row["candidate_pool"] = candidate_pool
            candidate_row["tie_break_policy"] = (
                "fixed_candidate_order_for_isclose_rank"
            )
            candidate_rows.append(candidate_row)
        candidate_rows.append(
            {
                "lead_hours": lead,
                "candidate_name": "identity",
                "candidate_order": len(candidates),
                "candidate_available": True,
                "candidate_scale": 1.0,
                "candidate_offset": 0.0,
                "candidate_fit_start": None,
                "candidate_fit_end": None,
                "score_samples": int(score_count[index]),
                "score_basins": int(score_basins[index]),
                "identity_pinball": identity_loss[index],
                "calibrated_pinball": identity_loss[index],
                "pinball_improvement": 0.0,
                "minimum_pinball_improvement": minimum_pinball_improvement,
                "pinball_noninferiority_tolerance": (
                    pinball_noninferiority_tolerance
                ),
                "pinball_guard_pass": True,
                "point_skill_guard_enabled": point_skill_guard,
                "point_guard_minimum_pairs": point_guard_minimum_pairs,
                "point_score_basins": int(identity_point_basins[index]),
                "raw_median_kge": raw_kge,
                "calibrated_median_kge": raw_kge,
                "kge_improvement": 0.0,
                "minimum_kge_improvement_strict": minimum_kge_improvement,
                "kge_guard_pass": False,
                "raw_median_nse": raw_nse,
                "calibrated_median_nse": raw_nse,
                "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
                "nse_guard_pass": True,
                "raw_median_rmse_mm_h": raw_rmse,
                "calibrated_median_rmse_mm_h": raw_rmse,
                "rmse_noninferiority_tolerance_mm_h": (
                    rmse_noninferiority_tolerance_mm_h
                ),
                "rmse_guard_pass": True,
                "raw_median_mae_mm_h": raw_mae,
                "calibrated_median_mae_mm_h": raw_mae,
                "mae_noninferiority_tolerance_mm_h": (
                    mae_noninferiority_tolerance_mm_h
                ),
                "mae_guard_pass": True,
                "point_skill_guard_pass": False,
                "selection_guard_pass": False,
                "selection_rank_metric": evaluations[0]["selection_rank_metric"],
                "selection_rank_value": 0.0,
                "selected_candidate": winner is None,
                "selected_candidate_name": selected_name,
                "candidate_pool": candidate_pool,
                "tie_break_policy": "fixed_candidate_order_for_isclose_rank",
            }
        )
        rows.append(
            {
                "lead_hours": lead,
                "candidate_pool": candidate_pool,
                "candidate_names": "|".join(name for name, _ in candidates),
                "tie_break_policy": "fixed_candidate_order_for_isclose_rank",
                "candidate_name": decision["candidate_name"],
                "selected_candidate": selected_name,
                "passing_candidate_count": len(passing),
                "candidate_available": decision["candidate_available"],
                "score_samples": int(score_count[index]),
                "score_basins": int(score_basins[index]),
                "identity_pinball": identity_loss[index],
                "calibrated_pinball": decision["calibrated_pinball"],
                "pinball_improvement": decision["pinball_improvement"],
                "minimum_pinball_improvement": minimum_pinball_improvement,
                "pinball_noninferiority_tolerance": (
                    pinball_noninferiority_tolerance
                ),
                "pinball_guard_pass": decision["pinball_guard_pass"],
                "point_skill_guard_enabled": point_skill_guard,
                "point_guard_minimum_pairs": point_guard_minimum_pairs,
                "point_score_basins": decision["point_score_basins"],
                "raw_median_kge": raw_kge,
                "calibrated_median_kge": decision["calibrated_median_kge"],
                "kge_improvement": decision["kge_improvement"],
                "minimum_kge_improvement_strict": minimum_kge_improvement,
                "kge_guard_pass": decision["kge_guard_pass"],
                "raw_median_nse": raw_nse,
                "calibrated_median_nse": decision["calibrated_median_nse"],
                "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
                "nse_guard_pass": decision["nse_guard_pass"],
                "raw_median_rmse_mm_h": raw_rmse,
                "calibrated_median_rmse_mm_h": decision[
                    "calibrated_median_rmse_mm_h"
                ],
                "rmse_noninferiority_tolerance_mm_h": (
                    rmse_noninferiority_tolerance_mm_h
                ),
                "rmse_guard_pass": decision["rmse_guard_pass"],
                "raw_median_mae_mm_h": raw_mae,
                "calibrated_median_mae_mm_h": decision[
                    "calibrated_median_mae_mm_h"
                ],
                "mae_noninferiority_tolerance_mm_h": (
                    mae_noninferiority_tolerance_mm_h
                ),
                "mae_guard_pass": decision["mae_guard_pass"],
                "point_skill_guard_pass": decision["point_skill_guard_pass"],
                "selection_policy": (
                    "maximum_kge_improvement_after_point_and_pinball_guards"
                    if point_skill_guard
                    else "maximum_pinball_improvement"
                ),
                "use_calibration": use_calibration,
                "selected_scale": scales[-1],
                "selected_offset": offsets[-1],
            }
        )
    fit_starts = [
        calibrator.fit_start
        for _, calibrator in candidates
        if calibrator.fit_start is not None
    ]
    fit_ends = [
        calibrator.fit_end
        for _, calibrator in candidates
        if calibrator.fit_end is not None
    ]
    selected_calibrator = LeadAffineQuantileCalibrator(
        lead_hours=leads,
        scale=tuple(scales),
        offset=tuple(offsets),
        calibrated_by_lead=tuple(selected),
        weighting=weighting,
        fit_start=min(fit_starts) if fit_starts else None,
        fit_end=max(fit_ends) if fit_ends else None,
    )
    diagnostics = pd.DataFrame(rows)
    candidate_diagnostics = pd.DataFrame(candidate_rows).sort_values(
        ["lead_hours", "candidate_order"], kind="stable"
    ).reset_index(drop=True)
    return BlockedCalibrationSelection(
        selected_calibrator, diagnostics, candidate_diagnostics
    )


@dataclass(frozen=True, slots=True)
class StationBiasCalibrationSelection:
    """Selected gauged station-offset calibrator and its three-way audit."""

    calibrator: StationLeadOffsetQuantileCalibrator
    diagnostics: pd.DataFrame
    candidate_diagnostics: pd.DataFrame
    audit_diagnostics: pd.DataFrame


def fit_select_station_lead_bias_calibrator(
    predictions_standardized: Any,
    observations_standardized: Any,
    station_ids: Sequence[object],
    verification_times: Any,
    *,
    lead_hours: Sequence[int] = LEAD_HOURS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    target_mask: Any | None = None,
    weighting: CalibrationWeighting = "basin_balanced",
    basin_target_std: Mapping[object, float] | Sequence[float] | None = None,
    shrinkages: Sequence[float] = STATION_BIAS_SHRINKAGES,
    fit_end: str | np.datetime64 | pd.Timestamp = DEFAULT_CALIBRATION_FIT_END,
    selection_start: str | np.datetime64 | pd.Timestamp = (
        DEFAULT_CALIBRATION_SCORE_START
    ),
    selection_end: str | np.datetime64 | pd.Timestamp = (
        DEFAULT_STATION_CALIBRATION_SELECTION_END
    ),
    audit_start: str | np.datetime64 | pd.Timestamp = (
        DEFAULT_STATION_CALIBRATION_AUDIT_START
    ),
    minimum_station_fit_samples: int = 20,
    minimum_selection_samples: int = 100,
    minimum_basins: int = 3,
    point_target_mean: float = 0.0,
    point_target_std: float = 1.0,
    point_guard_minimum_pairs: int = 20,
    minimum_kge_improvement: float = 0.0,
    nse_noninferiority_tolerance: float = 0.0,
    rmse_noninferiority_tolerance_mm_h: float = 0.0,
    mae_noninferiority_tolerance_mm_h: float = 0.0,
    pinball_noninferiority_tolerance: float = 0.0,
) -> StationBiasCalibrationSelection:
    """Fit gauged station biases early and select shrinkage without audit reuse.

    The unshrunk offset for one basin and lead is the mean 2006--2010 residual
    ``observation - median_forecast``.  A single shrinkage candidate is chosen
    for each lead on 2011--2012 using paired basin metric changes.  The final
    calibrator is then scored on 2013--2014 only for audit reporting; those
    values cannot influence any selected coefficient.
    """

    integer_values = {
        "minimum_station_fit_samples": minimum_station_fit_samples,
        "minimum_selection_samples": minimum_selection_samples,
        "minimum_basins": minimum_basins,
        "point_guard_minimum_pairs": point_guard_minimum_pairs,
    }
    for name, value in integer_values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a positive integer.")
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
    if not np.isfinite(point_target_mean):
        raise ValueError("point_target_mean must be finite.")
    if not np.isfinite(point_target_std) or point_target_std <= 0:
        raise ValueError("point_target_std must be positive and finite.")
    tolerances = {
        "minimum_kge_improvement": minimum_kge_improvement,
        "nse_noninferiority_tolerance": nse_noninferiority_tolerance,
        "rmse_noninferiority_tolerance_mm_h": (
            rmse_noninferiority_tolerance_mm_h
        ),
        "mae_noninferiority_tolerance_mm_h": mae_noninferiority_tolerance_mm_h,
        "pinball_noninferiority_tolerance": pinball_noninferiority_tolerance,
    }
    for name, value in tolerances.items():
        if isinstance(value, bool) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    candidate_shrinkages = tuple(float(value) for value in shrinkages)
    if (
        not candidate_shrinkages
        or tuple(sorted(set(candidate_shrinkages))) != candidate_shrinkages
        or any(not np.isfinite(value) or not 0.0 < value <= 1.0 for value in candidate_shrinkages)
    ):
        raise ValueError("shrinkages must be unique, increasing values in (0, 1].")

    predictions, observations, leads, levels = _forecast_arrays(
        predictions_standardized,
        observations_standardized,
        lead_hours,
        quantiles,
    )
    n_samples, n_leads = observations.shape
    timestamps = _time_matrix(verification_times, n_samples, n_leads)
    fit_mask, selection_mask, audit_mask = station_calibration_masks(
        timestamps,
        fit_end=fit_end,
        selection_start=selection_start,
        selection_end=selection_end,
        audit_start=audit_start,
    )
    base_mask = _target_mask(target_mask, observations.shape)
    stations = _station_values(station_ids, n_samples)
    basin_std = _basin_std_values(stations, basin_target_std, weighting)
    unique_stations = tuple(sorted(np.unique(stations).tolist()))
    station_position = {
        station: index for index, station in enumerate(unique_stations)
    }
    sample_station_index = np.asarray(
        [station_position[station] for station in stations], dtype=np.int64
    )
    median_index = int(np.flatnonzero(np.isclose(levels, 0.5))[0])
    median = predictions[..., median_index]

    base_offsets = np.zeros((len(unique_stations), n_leads), dtype=np.float64)
    fit_counts = np.zeros_like(base_offsets, dtype=np.int64)
    used_fit_times: list[np.ndarray] = []
    for station_index, station in enumerate(unique_stations):
        rows = stations == station
        for lead_index in range(n_leads):
            valid = (
                rows
                & fit_mask[:, lead_index]
                & base_mask[:, lead_index]
                & np.isfinite(observations[:, lead_index])
                & np.isfinite(median[:, lead_index])
            )
            count = int(valid.sum())
            fit_counts[station_index, lead_index] = count
            if count < minimum_station_fit_samples:
                continue
            base_offsets[station_index, lead_index] = float(
                np.mean(observations[valid, lead_index] - median[valid, lead_index])
            )
            used_fit_times.append(timestamps[valid, lead_index])

    sample_base_offsets = base_offsets[sample_station_index]
    candidate_predictions = {
        shrinkage: predictions
        + shrinkage * sample_base_offsets[:, :, None]
        for shrinkage in candidate_shrinkages
    }
    score_mask = base_mask & selection_mask
    identity_loss, score_count, score_basins = _pinball_scores(
        predictions, observations, stations, score_mask, levels, basin_std
    )
    candidate_loss = {
        shrinkage: _pinball_scores(
            values, observations, stations, score_mask, levels, basin_std
        )[0]
        for shrinkage, values in candidate_predictions.items()
    }
    identity_stations, identity_point, _ = _basin_point_values(
        predictions,
        observations,
        stations,
        score_mask,
        median_index=median_index,
        target_mean=float(point_target_mean),
        target_std=float(point_target_std),
        minimum_pairs=point_guard_minimum_pairs,
    )
    candidate_point: dict[float, dict[str, np.ndarray]] = {}
    for shrinkage, values in candidate_predictions.items():
        candidate_stations, metrics, _ = _basin_point_values(
            values,
            observations,
            stations,
            score_mask,
            median_index=median_index,
            target_mean=float(point_target_mean),
            target_std=float(point_target_std),
            minimum_pairs=point_guard_minimum_pairs,
        )
        if candidate_stations != identity_stations:
            raise RuntimeError("candidate point metrics changed station order.")
        candidate_point[shrinkage] = metrics

    selected_offsets = np.zeros_like(base_offsets)
    selected_shrinkages = np.zeros(n_leads, dtype=np.float64)
    selected = np.zeros(n_leads, dtype=bool)
    rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for lead_index, lead in enumerate(leads):
        fitted_basins = int(
            np.sum(fit_counts[:, lead_index] >= minimum_station_fit_samples)
        )
        enough_score = bool(
            score_count[lead_index] >= minimum_selection_samples
            and score_basins[lead_index] >= minimum_basins
        )
        evaluations: list[dict[str, Any]] = []
        for order, shrinkage in enumerate(candidate_shrinkages):
            point_deltas: dict[str, float] = {}
            point_basins: list[int] = []
            for metric in ("nse", "kge", "rmse", "mae"):
                delta, count = _paired_metric_delta(
                    candidate_point[shrinkage][metric],
                    identity_point[metric],
                    lead_index,
                )
                point_deltas[metric] = delta
                point_basins.append(count)
            paired_basins = min(point_basins)
            pinball_improvement = (
                identity_loss[lead_index] - candidate_loss[shrinkage][lead_index]
            )
            kge_pass = bool(
                np.isfinite(point_deltas["kge"])
                and point_deltas["kge"] > minimum_kge_improvement
            )
            nse_pass = bool(
                np.isfinite(point_deltas["nse"])
                and point_deltas["nse"] >= -nse_noninferiority_tolerance
            )
            rmse_pass = bool(
                np.isfinite(point_deltas["rmse"])
                and point_deltas["rmse"]
                <= rmse_noninferiority_tolerance_mm_h
            )
            mae_pass = bool(
                np.isfinite(point_deltas["mae"])
                and point_deltas["mae"] <= mae_noninferiority_tolerance_mm_h
            )
            pinball_pass = bool(
                np.isfinite(pinball_improvement)
                and pinball_improvement + pinball_noninferiority_tolerance >= 0.0
            )
            candidate_available = fitted_basins >= minimum_basins
            guard_pass = bool(
                candidate_available
                and enough_score
                and paired_basins >= minimum_basins
                and kge_pass
                and nse_pass
                and rmse_pass
                and mae_pass
                and pinball_pass
            )
            evaluations.append(
                {
                    "lead_hours": int(lead),
                    "candidate_name": f"station_bias_shrink_{shrinkage:g}",
                    "candidate_order": order,
                    "candidate_shrinkage": shrinkage,
                    "candidate_available": candidate_available,
                    "fit_basins": fitted_basins,
                    "selection_samples": int(score_count[lead_index]),
                    "selection_basins": int(score_basins[lead_index]),
                    "paired_point_basins": paired_basins,
                    "paired_kge_improvement": point_deltas["kge"],
                    "paired_nse_change": point_deltas["nse"],
                    "paired_rmse_change_mm_h": point_deltas["rmse"],
                    "paired_mae_change_mm_h": point_deltas["mae"],
                    "pinball_improvement": pinball_improvement,
                    "kge_guard_pass": kge_pass,
                    "nse_guard_pass": nse_pass,
                    "rmse_guard_pass": rmse_pass,
                    "mae_guard_pass": mae_pass,
                    "pinball_guard_pass": pinball_pass,
                    "selection_guard_pass": guard_pass,
                    "selection_rank_value": point_deltas["kge"],
                }
            )
        passing = [row for row in evaluations if row["selection_guard_pass"]]
        winner = _best_ranked_candidate(passing) if passing else None
        selected_name = "identity" if winner is None else winner["candidate_name"]
        if winner is not None:
            shrinkage = float(winner["candidate_shrinkage"])
            selected[lead_index] = True
            selected_shrinkages[lead_index] = shrinkage
            selected_offsets[:, lead_index] = shrinkage * base_offsets[:, lead_index]
        for candidate_row in evaluations:
            candidate_row["selected_candidate"] = (
                candidate_row["candidate_name"] == selected_name
            )
            candidate_rows.append(candidate_row)
        candidate_rows.append(
            {
                "lead_hours": int(lead),
                "candidate_name": "identity",
                "candidate_order": len(candidate_shrinkages),
                "candidate_shrinkage": 0.0,
                "candidate_available": True,
                "fit_basins": fitted_basins,
                "selection_samples": int(score_count[lead_index]),
                "selection_basins": int(score_basins[lead_index]),
                "paired_point_basins": int(score_basins[lead_index]),
                "paired_kge_improvement": 0.0,
                "paired_nse_change": 0.0,
                "paired_rmse_change_mm_h": 0.0,
                "paired_mae_change_mm_h": 0.0,
                "pinball_improvement": 0.0,
                "kge_guard_pass": False,
                "nse_guard_pass": True,
                "rmse_guard_pass": True,
                "mae_guard_pass": True,
                "pinball_guard_pass": True,
                "selection_guard_pass": False,
                "selection_rank_value": 0.0,
                "selected_candidate": winner is None,
            }
        )
        decision = winner if winner is not None else candidate_rows[-1]
        rows.append(
            {
                "lead_hours": int(lead),
                "calibration_mode": "gauged_station_bias",
                "candidate_names": "|".join(
                    [
                        *(f"station_bias_shrink_{value:g}" for value in candidate_shrinkages),
                        "identity",
                    ]
                ),
                "selected_candidate": selected_name,
                "selected_shrinkage": selected_shrinkages[lead_index],
                "passing_candidate_count": len(passing),
                "fit_basins": fitted_basins,
                "selection_samples": int(score_count[lead_index]),
                "selection_basins": int(score_basins[lead_index]),
                "paired_point_basins": decision["paired_point_basins"],
                "paired_kge_improvement": decision["paired_kge_improvement"],
                "paired_nse_change": decision["paired_nse_change"],
                "paired_rmse_change_mm_h": decision["paired_rmse_change_mm_h"],
                "paired_mae_change_mm_h": decision["paired_mae_change_mm_h"],
                "pinball_improvement": decision["pinball_improvement"],
                "selection_guard_pass": winner is not None,
                "selection_policy": (
                    "maximum_paired_basin_kge_gain_after_point_and_pinball_guards"
                ),
            }
        )

    fit_start_value = None
    fit_end_value = None
    if used_fit_times:
        joined = np.concatenate(used_fit_times)
        fit_start_value = np.datetime_as_string(joined.min(), unit="h")
        fit_end_value = np.datetime_as_string(joined.max(), unit="h")
    calibrator = StationLeadOffsetQuantileCalibrator(
        lead_hours=leads,
        station_ids=unique_stations,
        offset=tuple(tuple(row) for row in selected_offsets),
        calibrated_by_lead=tuple(selected.tolist()),
        shrinkage_by_lead=tuple(selected_shrinkages.tolist()),
        fit_start=fit_start_value,
        fit_end=fit_end_value,
    )

    calibrated_predictions = calibrator.transform_standardized(
        predictions, stations, lead_hours=leads
    )
    audit_score_mask = base_mask & audit_mask
    raw_audit_loss, audit_count, audit_basins = _pinball_scores(
        predictions,
        observations,
        stations,
        audit_score_mask,
        levels,
        basin_std,
    )
    calibrated_audit_loss = _pinball_scores(
        calibrated_predictions,
        observations,
        stations,
        audit_score_mask,
        levels,
        basin_std,
    )[0]
    audit_stations, raw_audit_point, _ = _basin_point_values(
        predictions,
        observations,
        stations,
        audit_score_mask,
        median_index=median_index,
        target_mean=float(point_target_mean),
        target_std=float(point_target_std),
        minimum_pairs=point_guard_minimum_pairs,
    )
    calibrated_audit_stations, calibrated_audit_point, _ = _basin_point_values(
        calibrated_predictions,
        observations,
        stations,
        audit_score_mask,
        median_index=median_index,
        target_mean=float(point_target_mean),
        target_std=float(point_target_std),
        minimum_pairs=point_guard_minimum_pairs,
    )
    if calibrated_audit_stations != audit_stations:
        raise RuntimeError("audit calibration changed station order.")
    audit_rows: list[dict[str, Any]] = []
    for lead_index, lead in enumerate(leads):
        deltas = {
            metric: _paired_metric_delta(
                calibrated_audit_point[metric], raw_audit_point[metric], lead_index
            )[0]
            for metric in ("nse", "kge", "rmse", "mae")
        }
        audit_rows.append(
            {
                "lead_hours": int(lead),
                "selected_candidate": rows[lead_index]["selected_candidate"],
                "selected_shrinkage": selected_shrinkages[lead_index],
                "audit_samples": int(audit_count[lead_index]),
                "audit_basins": int(audit_basins[lead_index]),
                "paired_kge_improvement": deltas["kge"],
                "paired_nse_change": deltas["nse"],
                "paired_rmse_change_mm_h": deltas["rmse"],
                "paired_mae_change_mm_h": deltas["mae"],
                "pinball_improvement": (
                    raw_audit_loss[lead_index]
                    - calibrated_audit_loss[lead_index]
                ),
                "selection_influenced_by_audit": False,
            }
        )
    return StationBiasCalibrationSelection(
        calibrator=calibrator,
        diagnostics=pd.DataFrame(rows),
        candidate_diagnostics=pd.DataFrame(candidate_rows).sort_values(
            ["lead_hours", "candidate_order"], kind="stable"
        ).reset_index(drop=True),
        audit_diagnostics=pd.DataFrame(audit_rows),
    )


__all__ = [
    "BlockedCalibrationSelection",
    "CalibrationCandidatePool",
    "CalibrationMode",
    "CalibrationWeighting",
    "DEFAULT_CALIBRATION_FIT_END",
    "DEFAULT_CALIBRATION_SCORE_START",
    "DEFAULT_STATION_CALIBRATION_AUDIT_START",
    "DEFAULT_STATION_CALIBRATION_SELECTION_END",
    "FIXED_CALIBRATION_CANDIDATES",
    "FrozenQuantileCalibrator",
    "LeadAffineQuantileCalibrator",
    "STATION_BIAS_SHRINKAGES",
    "StationBiasCalibrationSelection",
    "StationLeadOffsetQuantileCalibrator",
    "blocked_validation_masks",
    "fit_select_blocked_validation_calibrator",
    "fit_select_station_lead_bias_calibrator",
    "fit_validation_affine_calibrator",
    "load_quantile_calibrator",
    "station_calibration_masks",
]
