"""Data utilities for Step 2 multi-frequency streamflow forecasting.

The CAMELS-H files used here contain two complementary records:

* ``timeseries/<gage>.nc``: spatially averaged hourly NLDAS meteorology.
* ``Hourly/<gage>_hourly.nc``: observed USGS instantaneous streamflow.

The public API keeps observed/analysis meteorology separate from forecast
meteorology.  This prevents an easy but serious leakage error: NLDAS values
after the forecast issue time are not available operationally and may only be
used in an explicitly labelled perfect-forcing (oracle) hindcast.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import xarray as xr

from .step2_model import LEAD_HOURS


FORCING_VARIABLES: tuple[str, ...] = (
    "Tair",
    "Qair",
    "PSurf",
    "Wind_E",
    "Wind_N",
    "LWdown",
    "CRainf_frac",
    "CAPE",
    "PotEvap",
    "Rainf",
    "SWdown",
)

# Fluxes expressed as an hourly depth are accumulated when coarsening.
ACCUMULATED_FORCINGS: frozenset[str] = frozenset({"PotEvap", "Rainf"})

DEFAULT_STATIC_FEATURES: Mapping[str, tuple[str, ...]] = {
    "attributes_gageii_BasinID.csv": ("DRAIN_SQKM", "LAT_GAGE", "LNG_GAGE"),
    "attributes_gageii_Topo.csv": (
        "ELEV_MEAN_M_BASIN",
        "ELEV_MAX_M_BASIN",
        "ELEV_MIN_M_BASIN",
        "ELEV_MEDIAN_M_BASIN",
        "ELEV_STD_M_BASIN",
        "ELEV_SITE_M",
        "RRMEAN",
        "RRMEDIAN",
        "SLOPE_PCT",
        "ASPECT_DEGREES",
        "ASPECT_NORTHNESS",
        "ASPECT_EASTNESS",
    ),
    "attributes_nldas2_climate.csv": (
        "p_mean",
        "pet_mean",
        "aridity_index",
        "p_seasonality",
        "frac_snow",
        "high_prec_freq",
        "high_prec_dur",
        "low_prec_freq",
        "low_prec_dur",
    ),
}


@dataclass(frozen=True)
class HistoryLayout:
    """History horizons used by MFGAP-X.

    Hourly and six-hourly inputs emphasize flood response, while the daily
    input supplies a full seasonal hydrologic context without a prohibitively
    long attention sequence.
    """

    hourly_tokens: int = 168
    six_hourly_tokens: int = 120
    daily_tokens: int = 365

    @property
    def raw_hours(self) -> Mapping[str, int]:
        return {
            "hourly": self.hourly_tokens,
            "six_hourly": self.six_hourly_tokens * 6,
            "daily": self.daily_tokens * 24,
        }

    @property
    def maximum_history_hours(self) -> int:
        return max(self.raw_hours.values())


@dataclass(frozen=True)
class HourlyStationSeries:
    """Aligned hourly forcing and discharge arrays for one station."""

    station_id: str
    time: np.ndarray
    forcing: np.ndarray
    discharge_m3s: np.ndarray
    forcing_names: tuple[str, ...] = FORCING_VARIABLES

    def __post_init__(self) -> None:
        if self.forcing.ndim != 2 or self.forcing.shape[1] != len(self.forcing_names):
            raise ValueError("forcing must have shape [time, forcing_variable].")
        if len(self.time) != len(self.forcing) or len(self.time) != len(self.discharge_m3s):
            raise ValueError("time, forcing, and discharge must have the same length.")


def normalize_station_id(station_id: str | int) -> str:
    """Return the zero-padded eight-character USGS station identifier."""

    text = str(station_id).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"station_id must be numeric, received {station_id!r}.")
    return text.zfill(8)


def load_camels_h_station(
    root: str | Path,
    station_id: str | int,
    forcing_variables: Sequence[str] = FORCING_VARIABLES,
) -> HourlyStationSeries:
    """Load and exactly align CAMELS-H forcing and observed hourly discharge.

    The forcing time axis is authoritative because all model covariates are
    defined on it.  Streamflow is reindexed to those UTC timestamps; missing
    USGS observations remain NaN and are handled by masks downstream.
    """

    root = Path(root).expanduser().resolve()
    station = normalize_station_id(station_id)
    forcing_path = root / "timeseries" / f"{station}.nc"
    discharge_path = root / "Hourly" / f"{station}_hourly.nc"
    if not forcing_path.is_file():
        raise FileNotFoundError(forcing_path)
    if not discharge_path.is_file():
        raise FileNotFoundError(discharge_path)

    requested = tuple(forcing_variables)
    with xr.open_dataset(forcing_path) as forcing_ds:
        missing = sorted(set(requested).difference(forcing_ds.data_vars))
        if missing:
            raise KeyError(f"Missing forcing variables in {forcing_path.name}: {missing}")
        time = forcing_ds["DateTime"].values.astype("datetime64[ns]", copy=True)
        forcing = np.column_stack(
            [forcing_ds[name].values.astype(np.float32, copy=False) for name in requested]
        )

    with xr.open_dataset(discharge_path) as discharge_ds:
        observed = discharge_ds["streamflow"].rename({"time": "DateTime"})
        observed = observed.reindex(DateTime=time)
        discharge = observed.values.astype(np.float32, copy=False)

    return HourlyStationSeries(
        station_id=station,
        time=time,
        forcing=forcing,
        discharge_m3s=discharge,
        forcing_names=requested,
    )


def discharge_to_specific_mm_h(discharge_m3s: np.ndarray, area_km2: float) -> np.ndarray:
    """Convert volumetric discharge (m3/s) to basin depth (mm/h)."""

    if not np.isfinite(area_km2) or area_km2 <= 0:
        raise ValueError("area_km2 must be finite and positive.")
    return np.asarray(discharge_m3s, dtype=np.float32) * np.float32(3.6 / area_km2)


def discharge_to_model_space(discharge_mm_h: np.ndarray) -> np.ndarray:
    """Apply the cross-basin target transform without basin-specific statistics."""

    values = np.asarray(discharge_mm_h, dtype=np.float32).copy()
    values[values < 0] = np.nan
    return np.log1p(values).astype(np.float32)


def discharge_from_model_space(transformed: np.ndarray) -> np.ndarray:
    """Invert :func:`discharge_to_model_space` back to specific discharge."""

    return np.expm1(np.asarray(transformed, dtype=np.float32)).clip(min=0)


def _aggregate_history(
    raw: np.ndarray,
    block_hours: int,
    forcing_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate trailing, issue-aligned hourly data into complete blocks.

    Rainfall and potential evaporation are summed. All other variables,
    including CAPE and convective-rain fraction, are averaged. The blocks are
    relative to the UTC issue time rather than calendar-day bins.
    """

    if raw.ndim != 2 or raw.shape[0] % block_hours:
        raise ValueError("raw history length must be divisible by block_hours.")
    blocks = raw.reshape(raw.shape[0] // block_hours, block_hours, raw.shape[1])
    finite = np.isfinite(blocks)
    with np.errstate(invalid="ignore", divide="ignore"):
        totals = np.nansum(blocks, axis=1, dtype=np.float64)
        means = np.nanmean(blocks, axis=1, dtype=np.float64)
    output = means
    for column, name in enumerate(forcing_names):
        if name in ACCUMULATED_FORCINGS:
            output[:, column] = totals[:, column]
    # A token is usable only if every variable has at least one observation.
    valid = finite.any(axis=1).all(axis=1)
    output[~valid] = np.nan
    return output.astype(np.float32), valid


def build_multifrequency_sample(
    series: HourlyStationSeries,
    issue_index: int,
    static_attributes: np.ndarray,
    *,
    area_km2: float,
    layout: HistoryLayout = HistoryLayout(),
    lead_hours: Sequence[int] = LEAD_HOURS,
    forecast_forcing: np.ndarray | None = None,
    allow_oracle_forcing: bool = False,
    mask_negative_discharge: bool = True,
) -> dict[str, object]:
    """Build one direct multi-horizon sample ending at ``issue_index``.

    ``forecast_forcing`` must be a dense hourly trajectory with shape
    ``[max_lead_hour, n_forcings]`` and represent information available at issue
    time. If it is omitted, future NLDAS values
    are returned only when ``allow_oracle_forcing=True``.  Such samples are for
    perfect-forcing sensitivity experiments and must not be called operational
    forecasts.
    """

    leads = np.asarray(tuple(lead_hours), dtype=np.int64)
    if leads.ndim != 1 or len(leads) == 0 or np.any(leads <= 0) or np.any(np.diff(leads) <= 0):
        raise ValueError("lead_hours must be a strictly increasing positive sequence.")
    start = issue_index - layout.maximum_history_hours + 1
    stop = issue_index + int(leads[-1])
    if start < 0 or stop >= len(series.time):
        raise IndexError("issue_index lacks the requested history or forecast horizon.")

    history: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    raw_hours = layout.raw_hours
    for name, block_hours in (("hourly", 1), ("six_hourly", 6), ("daily", 24)):
        hours = raw_hours[name]
        raw = series.forcing[issue_index - hours + 1 : issue_index + 1]
        values, valid = _aggregate_history(raw, block_hours, series.forcing_names)
        history[name] = values
        masks[name] = valid

    future_indices = issue_index + leads
    dense_future_indices = issue_index + np.arange(1, int(leads[-1]) + 1)
    if forecast_forcing is None:
        if not allow_oracle_forcing:
            raise ValueError(
                "forecast_forcing is required. Set allow_oracle_forcing=True only for "
                "an explicitly labelled perfect-forcing hindcast."
            )
        forecast_forcing = series.forcing[dense_future_indices]
        forcing_source = "observed_nldas_oracle"
    else:
        forecast_forcing = np.asarray(forecast_forcing, dtype=np.float32)
        forcing_source = "forecast_archive"
    expected = (int(leads[-1]), len(series.forcing_names))
    if forecast_forcing.shape != expected:
        raise ValueError(f"forecast_forcing must have shape {expected}.")

    specific_q = discharge_to_specific_mm_h(series.discharge_m3s, area_km2)
    if mask_negative_discharge:
        specific_q = specific_q.copy()
        specific_q[specific_q < 0] = np.nan
    model_q = discharge_to_model_space(specific_q)
    q_hours = layout.hourly_tokens
    flow_history = model_q[issue_index - q_hours + 1 : issue_index + 1]
    target = model_q[future_indices]
    return {
        "station_id": series.station_id,
        "issue_time": series.time[issue_index],
        "history_by_frequency": history,
        "history_masks": masks,
        "future_forcing": forecast_forcing.astype(np.float32, copy=False),
        "future_mask": np.isfinite(forecast_forcing).all(axis=1),
        "static_attributes": np.asarray(static_attributes, dtype=np.float32),
        "flow_history": flow_history.astype(np.float32, copy=False),
        "flow_mask": np.isfinite(flow_history),
        "target": target.astype(np.float32, copy=False),
        "target_specific_mm_h": specific_q[future_indices].astype(np.float32, copy=False),
        "target_mask": np.isfinite(target),
        "lead_hours": leads,
        "forcing_source": forcing_source,
    }


def tensorize_sample(
    sample: Mapping[str, object],
    *,
    gauge_available: bool,
) -> dict[str, object]:
    """Convert a preprocessed NumPy sample into a DataLoader-ready mapping.

    Provenance fields such as station ID and issue time intentionally stay out
    of the model batch. Preserve them separately in a prediction index table.
    """

    history = sample["history_by_frequency"]
    history_masks = sample["history_masks"]
    if not isinstance(history, Mapping) or not isinstance(history_masks, Mapping):
        raise TypeError("sample history fields must be mappings.")
    return {
        "history_by_frequency": {
            name: torch.as_tensor(values, dtype=torch.float32)
            for name, values in history.items()
        },
        "history_masks": {
            name: torch.as_tensor(values, dtype=torch.bool)
            for name, values in history_masks.items()
        },
        "future_forcing": torch.as_tensor(sample["future_forcing"], dtype=torch.float32),
        "future_mask": torch.as_tensor(sample["future_mask"], dtype=torch.bool),
        "static_attributes": torch.as_tensor(sample["static_attributes"], dtype=torch.float32),
        "flow_history": torch.as_tensor(sample["flow_history"], dtype=torch.float32),
        "flow_mask": torch.as_tensor(sample["flow_mask"], dtype=torch.bool),
        "gauge_available": torch.tensor(gauge_available, dtype=torch.bool),
        "target": torch.as_tensor(sample["target"], dtype=torch.float32),
        "target_mask": torch.as_tensor(sample["target_mask"], dtype=torch.bool),
    }


def valid_issue_indices(
    series: HourlyStationSeries,
    *,
    layout: HistoryLayout = HistoryLayout(),
    lead_hours: Sequence[int] = LEAD_HOURS,
    stride_hours: int = 24,
    minimum_flow_history_fraction: float = 0.0,
    mask_negative_discharge: bool = True,
) -> np.ndarray:
    """Return issue indices with finite targets and adequate flow history.

    Setting ``minimum_flow_history_fraction=0`` is appropriate for ungauged
    training examples.  A value such as 0.8 filters gauged examples without
    requiring a perfectly complete USGS record.
    """

    if stride_hours <= 0:
        raise ValueError("stride_hours must be positive.")
    if not 0 <= minimum_flow_history_fraction <= 1:
        raise ValueError("minimum_flow_history_fraction must be in [0, 1].")
    leads = np.asarray(tuple(lead_hours), dtype=np.int64)
    first = layout.maximum_history_hours - 1
    final_exclusive = len(series.time) - int(leads.max())
    candidates = np.arange(first, final_exclusive, stride_hours, dtype=np.int64)
    if len(candidates) == 0:
        return candidates

    discharge_valid = np.isfinite(series.discharge_m3s)
    if mask_negative_discharge:
        discharge_valid &= series.discharge_m3s >= 0
    target_ok = discharge_valid[candidates[:, None] + leads].all(axis=1)
    if minimum_flow_history_fraction > 0:
        valid_q = discharge_valid.astype(np.int64)
        cumulative = np.concatenate(([0], np.cumsum(valid_q)))
        starts = candidates - layout.hourly_tokens + 1
        counts = cumulative[candidates + 1] - cumulative[starts]
        required = int(np.ceil(layout.hourly_tokens * minimum_flow_history_fraction))
        target_ok &= counts >= required
    return candidates[target_ok]


def load_numeric_static_attributes(
    root: str | Path,
    station_ids: Sequence[str | int],
    *,
    feature_columns: Mapping[str, Sequence[str]] = DEFAULT_STATIC_FEATURES,
) -> pd.DataFrame:
    """Merge numeric basin attributes without fitting any normalization.

    Imputation and scaling must be fit on training basins only within each
    spatial fold.  Keeping this function transformation-free makes that
    leakage boundary explicit.
    """

    attribute_root = Path(root).expanduser().resolve() / "attributes"
    wanted = [normalize_station_id(item) for item in station_ids]
    merged = pd.DataFrame(index=pd.Index(wanted, name="station_id"))
    for filename, requested_columns in feature_columns.items():
        path = attribute_root / filename
        frame = pd.read_csv(path, dtype={"STAID": "string"})
        frame["station_id"] = frame["STAID"].map(normalize_station_id)
        frame = frame.set_index("station_id").drop(columns=["STAID"], errors="ignore")
        absent = sorted(set(requested_columns).difference(frame.columns))
        if absent:
            raise KeyError(f"Missing static columns in {filename}: {absent}")
        numeric = frame.loc[:, list(requested_columns)].apply(pd.to_numeric, errors="coerce")
        prefix = path.stem.replace("attributes_", "")
        numeric.columns = [f"{prefix}__{column}" for column in numeric.columns]
        merged = merged.join(numeric, how="left")
    return merged


@dataclass
class TrainingFoldStandardizer:
    """Median-impute and z-score features using training-fold statistics only."""

    median: np.ndarray | None = None
    mean: np.ndarray | None = None
    scale: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "TrainingFoldStandardizer":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("values must have shape [sample, feature].")
        self.median = np.nanmedian(array, axis=0)
        imputed = np.where(np.isfinite(array), array, self.median)
        self.mean = imputed.mean(axis=0)
        self.scale = imputed.std(axis=0)
        self.scale[~np.isfinite(self.scale) | (self.scale < 1e-6)] = 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.median is None or self.mean is None or self.scale is None:
            raise RuntimeError("fit must be called before transform.")
        array = np.asarray(values, dtype=np.float64)
        imputed = np.where(np.isfinite(array), array, self.median)
        return ((imputed - self.mean) / self.scale).astype(np.float32)

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        return self.fit(values).transform(values)
