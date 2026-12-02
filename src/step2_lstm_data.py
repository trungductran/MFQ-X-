"""Data preparation for the HESS (2025) multi-frequency LSTM baselines.

This module deliberately mirrors the input construction in Acuña Espinoza
et al. (2025): an unbroken 365-day (8760 h) meteorological window is reduced
to 351 daily tokens followed by 336 hourly tokens.  Every meteorological
variable is averaged in the daily part of the sequence, including rainfall
and potential evaporation.

Two distinct experiments are supported:

* ``build_ungauged_hindcast_sample`` creates the paper-style, observed-forcing
  rainfall-runoff simulation input.  It never supplies discharge to the model.
  The final 24 contemporaneous outputs are returned together so training can
  amortize the expensive one-year recurrent pass.
* ``build_gauged_forecast_sample`` creates a direct 39-lead forecast sample.
  Only discharge at or before the issue time is exposed, and future forcing is
  supplied densely through hour 240.

All discharge values returned here are *raw* specific discharge in mm h-1.
Fold-specific scaling belongs in the training pipeline and must be fit using
training basins and training dates only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .step2_data import HourlyStationSeries, normalize_station_id


HESS_FORCING_VARIABLES: tuple[str, ...] = (
    "CRainf_frac",
    "LWdown",
    "CAPE",
    "PotEvap",
    "PSurf",
    "SWdown",
    "Qair",
    "Tair",
    "Rainf",
    "Wind_E",
    "Wind_N",
)
"""The 11 CAMELS-H/NLDAS variables, in the published model's exact order."""


HESS_PAPER_STATIC_ATTRIBUTES: tuple[str, ...] = (
    "elev_mean",
    "slope_mean",
    "area_gages2",
    "frac_forest",
    "lai_max",
    "lai_diff",
    "gvf_max",
    "gvf_diff",
    "soil_depth_pelletier",
    "soil_depth_statsgo",
    "soil_porosity",
    "soil_conductivity",
    "max_water_content",
    "sand_frac",
    "silt_frac",
    "clay_frac",
    "carbonate_rocks_frac",
    "geol_permeability",
    "p_mean",
    "pet_mean",
    "aridity",
    "frac_snow",
    "high_prec_freq",
    "high_prec_dur",
    "low_prec_freq",
    "low_prec_dur",
)
"""The 26 CAMELS v2 attributes used in the published US experiment."""


HESS_EXPANDED_STATIC_ATTRIBUTES: tuple[str, ...] = (
    *HESS_PAPER_STATIC_ATTRIBUTES,
    "p_seasonality",
    "glim_1st_class_frac",
    "glim_2nd_class_frac",
    "water_frac",
    "organic_frac",
    "other_frac",
    "dom_land_cover_frac",
)
"""Active 33-attribute profile: the paper features plus seven descriptors."""


# Keep the short public name as the active experiment profile. The explicit
# paper constant above allows exact 26-feature reproduction.
HESS_STATIC_ATTRIBUTES: tuple[str, ...] = HESS_EXPANDED_STATIC_ATTRIBUTES


HESS_ATTRIBUTE_FILES: Mapping[str, tuple[str, ...]] = {
    "camels_topo.txt": ("elev_mean", "slope_mean", "area_gages2"),
    "camels_vege.txt": (
        "frac_forest",
        "lai_max",
        "lai_diff",
        "gvf_max",
        "gvf_diff",
        "dom_land_cover_frac",
    ),
    "camels_soil.txt": (
        "soil_depth_pelletier",
        "soil_depth_statsgo",
        "soil_porosity",
        "soil_conductivity",
        "max_water_content",
        "sand_frac",
        "silt_frac",
        "clay_frac",
        "water_frac",
        "organic_frac",
        "other_frac",
    ),
    "camels_geol.txt": (
        "carbonate_rocks_frac",
        "geol_permeability",
        "glim_1st_class_frac",
        "glim_2nd_class_frac",
    ),
    "camels_clim.txt": (
        "p_mean",
        "pet_mean",
        "aridity",
        "frac_snow",
        "high_prec_freq",
        "high_prec_dur",
        "low_prec_freq",
        "low_prec_dur",
        "p_seasonality",
    ),
}


DIRECT_LEAD_HOURS: tuple[int, ...] = tuple(
    list(range(1, 25))
    + [30, 36, 42]
    + list(range(48, 121, 12))
    + list(range(144, 241, 24))
)
"""Requested unique leads: 1--24, 30, 36, 42, 48--120/12, 144--240/24 h."""


HESS_TEMPORAL_SPLITS: Mapping[str, tuple[str, str]] = {
    "train": ("1980-01-01T00:00:00", "2005-12-31T23:00:00"),
    "validation": ("2006-01-01T00:00:00", "2014-12-31T23:00:00"),
    "test": ("2015-01-01T00:00:00", "2025-12-31T23:00:00"),
}


@dataclass(frozen=True)
class HESSHistoryLayout:
    """Published contiguous multi-frequency history layout.

    The oldest 8424 hours (351 days) are reshaped into non-overlapping 24 h
    blocks and arithmetically averaged.  The newest 336 hours (14 days) remain
    hourly, giving 687 recurrent steps while retaining a full 365-day context.
    """

    total_hours: int = 365 * 24
    recent_hourly_hours: int = 14 * 24
    daily_block_hours: int = 24

    def __post_init__(self) -> None:
        if self.total_hours <= 0 or self.recent_hourly_hours <= 0:
            raise ValueError("history lengths must be positive.")
        if self.daily_block_hours <= 0:
            raise ValueError("daily_block_hours must be positive.")
        if self.recent_hourly_hours >= self.total_hours:
            raise ValueError("recent hourly history must be shorter than total history.")
        if self.coarse_hours % self.daily_block_hours:
            raise ValueError("the coarse history must contain complete averaging blocks.")

    @property
    def coarse_hours(self) -> int:
        """Number of raw hours represented by daily tokens."""

        return self.total_hours - self.recent_hourly_hours

    @property
    def daily_steps(self) -> int:
        """Number of averaged coarse tokens."""

        return self.coarse_hours // self.daily_block_hours

    @property
    def sequence_steps(self) -> int:
        """Total recurrent sequence length after aggregation."""

        return self.daily_steps + self.recent_hourly_hours


@dataclass(frozen=True)
class HESSLSTMDataConfig:
    """Immutable data layout shared by the two LSTM experiments."""

    layout: HESSHistoryLayout = HESSHistoryLayout()
    ungauged_training_outputs: int = 24
    lead_hours: tuple[int, ...] = DIRECT_LEAD_HOURS

    def __post_init__(self) -> None:
        if not 1 <= self.ungauged_training_outputs <= self.layout.recent_hourly_hours:
            raise ValueError("ungauged_training_outputs must fit in the hourly sequence.")
        _validated_leads(self.lead_hours)

    @property
    def future_hours(self) -> int:
        """Dense future-forcing horizon required by the direct model."""

        return self.lead_hours[-1]


def _resolve_camels_v2_attribute_root(root: str | Path) -> Path:
    """Resolve a CAMELS-H root, attributes root, or v2 attributes directory."""

    candidate = Path(root).expanduser().resolve()
    options = (
        candidate,
        candidate / "camels_attributes_v2.0",
        candidate / "attributes" / "camels_attributes_v2.0",
    )
    required = set(HESS_ATTRIBUTE_FILES)
    for option in options:
        if option.is_dir() and required.issubset(path.name for path in option.iterdir()):
            return option
    expected = candidate / "attributes" / "camels_attributes_v2.0"
    raise FileNotFoundError(
        f"Could not locate all five CAMELS v2 attribute files below {candidate}; "
        f"expected a directory such as {expected}."
    )


def load_camels_v2_attributes(
    root: str | Path,
    station_ids: Sequence[str | int] | None = None,
    *,
    attribute_names: Sequence[str] = HESS_STATIC_ATTRIBUTES,
) -> pd.DataFrame:
    """Load a validated CAMELS v2 numeric attribute profile.

    Parameters
    ----------
    root
        CAMELS-H root, its ``attributes`` directory, or the
        ``camels_attributes_v2.0`` directory itself.
    station_ids
        Optional stations to select and order. IDs are normalized to eight
        digits. If omitted, all stations common to the five files are returned
        in ascending identifier order.
    attribute_names
        Ordered feature names to return. The default is the active expanded
        33-attribute profile. Pass :data:`HESS_PAPER_STATIC_ATTRIBUTES` to
        reproduce the paper's exact 26-feature input.

    Returns
    -------
    pandas.DataFrame
        Floating-point values with an eight-digit ``station_id`` index and
        columns in ``attribute_names`` order.

    Raises
    ------
    ValueError
        If a requested basin, attribute value, or unique station identifier is
        missing. This strict validation prevents silent fold-dependent feature
        changes or median imputation before a spatial split is defined.
    """

    if isinstance(attribute_names, (str, bytes)):
        raise TypeError("attribute_names must be a sequence of feature names, not a string.")
    names = tuple(attribute_names)
    if not names:
        raise ValueError("attribute_names must contain at least one feature.")
    if len(names) != len(set(names)):
        raise ValueError("attribute_names must be unique.")
    known_names = {
        name for columns in HESS_ATTRIBUTE_FILES.values() for name in columns
    }
    unknown = sorted(set(names).difference(known_names))
    if unknown:
        raise KeyError(f"Unknown CAMELS v2 attributes: {unknown}")

    attribute_root = _resolve_camels_v2_attribute_root(root)
    merged: pd.DataFrame | None = None
    for filename, available_columns in HESS_ATTRIBUTE_FILES.items():
        columns = tuple(name for name in available_columns if name in names)
        if not columns:
            continue
        path = attribute_root / filename
        frame = pd.read_csv(
            path,
            sep=";",
            dtype={"gauge_id": "string"},
            na_values=("NA", "NaN", "nan", ""),
            keep_default_na=True,
        )
        if "gauge_id" not in frame:
            raise KeyError(f"{filename} does not contain a gauge_id column.")
        missing_columns = sorted(set(columns).difference(frame.columns))
        if missing_columns:
            raise KeyError(f"Missing columns in {filename}: {missing_columns}")
        frame["station_id"] = frame["gauge_id"].map(normalize_station_id)
        if frame["station_id"].duplicated().any():
            duplicates = frame.loc[frame["station_id"].duplicated(), "station_id"].tolist()
            raise ValueError(f"Duplicate station IDs in {filename}: {duplicates[:5]}")
        numeric = frame.set_index("station_id").loc[:, list(columns)]
        numeric = numeric.apply(pd.to_numeric, errors="coerce")
        merged = numeric if merged is None else merged.join(numeric, how="inner", validate="one_to_one")

    if merged is None:  # pragma: no cover - the fixed file map is never empty
        raise RuntimeError("No CAMELS attribute files were configured.")
    merged = merged.loc[:, list(names)]
    merged.index.name = "station_id"

    if station_ids is None:
        selected = merged.sort_index()
    else:
        wanted = [normalize_station_id(station) for station in station_ids]
        if len(wanted) != len(set(wanted)):
            raise ValueError("station_ids must be unique after eight-digit normalization.")
        absent = [station for station in wanted if station not in merged.index]
        if absent:
            raise ValueError(f"CAMELS v2 attributes are missing requested stations: {absent[:10]}")
        selected = merged.loc[wanted]

    values = selected.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(values).all():
        rows, columns = np.where(~np.isfinite(values))
        examples = [
            f"{selected.index[row]}:{selected.columns[column]}"
            for row, column in zip(rows[:10], columns[:10], strict=True)
        ]
        raise ValueError(f"CAMELS v2 attributes contain missing/non-finite values: {examples}")
    return selected.astype(np.float32)


def audit_hourly_discharge_coverage(
    root: str | Path,
    station_ids: Sequence[str | int],
    *,
    minimum_test_observations: int = 365,
    temporal_splits: Mapping[str, tuple[str, str]] = HESS_TEMPORAL_SPLITS,
) -> pd.DataFrame:
    """Count valid observed-flow hours in each project period.

    The audit reads only the ``streamflow`` variable from the CAMELS-H hourly
    files. Negative USGS values are treated as quality-control flags, matching
    the sample builders. Basins remain in the spatial-fold manifest even when
    they are ineligible; explicit flags prevent silent changes to fold IDs.
    """

    if minimum_test_observations <= 0:
        raise ValueError("minimum_test_observations must be positive.")
    required_splits = {"train", "validation", "test"}
    if set(temporal_splits) != required_splits:
        raise ValueError("temporal_splits must contain train, validation, and test.")
    camels_root = Path(root).expanduser().resolve()
    rows: list[dict[str, object]] = []
    for raw_station in station_ids:
        station = normalize_station_id(raw_station)
        path = camels_root / "Hourly" / f"{station}_hourly.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as dataset:
            if "time" not in dataset.coords or "streamflow" not in dataset:
                raise KeyError(f"{path.name} lacks time or streamflow.")
            time = dataset["time"].values.astype("datetime64[ns]", copy=False)
            flow = dataset["streamflow"].values
        valid_flow = np.isfinite(flow) & (flow >= 0) & ~np.isnat(time)
        row: dict[str, object] = {"station_id": station}
        for split, (start_text, end_text) in temporal_splits.items():
            start = np.datetime64(start_text)
            end = np.datetime64(end_text)
            within = (time >= start) & (time <= end)
            row[f"{split}_observations"] = int(np.count_nonzero(valid_flow & within))
        row["training_eligible"] = bool(row["train_observations"] > 0)
        row["validation_eligible"] = bool(row["validation_observations"] > 0)
        row["test_reportable"] = bool(
            row["test_observations"] >= minimum_test_observations
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _validated_leads(lead_hours: Sequence[int]) -> np.ndarray:
    raw_leads = tuple(lead_hours)
    if any(
        isinstance(lead, (bool, np.bool_)) or not isinstance(lead, (int, np.integer))
        for lead in raw_leads
    ):
        raise TypeError("lead_hours must contain integers (not booleans).")
    leads = np.asarray(raw_leads, dtype=np.int64)
    if leads.ndim != 1 or leads.size == 0:
        raise ValueError("lead_hours must be a non-empty one-dimensional sequence.")
    if np.any(leads <= 0) or np.any(np.diff(leads) <= 0):
        raise ValueError("lead_hours must be positive, unique, and strictly increasing.")
    return leads


def _validated_index(index: int, *, name: str) -> int:
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise TypeError(f"{name} must be an integer array index.")
    return int(index)


def _validate_hourly_series(series: HourlyStationSeries) -> None:
    """Validate assumptions needed for positional, one-hour sample slicing."""

    if series.discharge_m3s.ndim != 1:
        raise ValueError("discharge_m3s must be one-dimensional.")
    if len(series.time) == 0:
        raise ValueError("station series is empty.")
    time = np.asarray(series.time)
    if time.ndim != 1:
        raise ValueError("series.time must be one-dimensional.")
    if not np.issubdtype(time.dtype, np.datetime64):
        raise TypeError("series.time must contain NumPy datetime64 values.")
    time_ns = time.astype("datetime64[ns]")
    if np.isnat(time_ns).any():
        raise ValueError("series.time contains missing timestamps.")
    if len(time_ns) > 1 and not np.all(np.diff(time_ns) == np.timedelta64(1, "h")):
        raise ValueError("series.time must be strictly increasing and contiguous at one-hour steps.")
    if len(set(series.forcing_names)) != len(series.forcing_names):
        raise ValueError("series.forcing_names contains duplicates.")
    absent = sorted(set(HESS_FORCING_VARIABLES).difference(series.forcing_names))
    if absent:
        raise KeyError(f"station series is missing HESS forcing variables: {absent}")


def _paper_forcing(series: HourlyStationSeries) -> np.ndarray:
    """Return forcing as float32 in the exact published channel order."""

    _validate_hourly_series(series)
    positions = [series.forcing_names.index(name) for name in HESS_FORCING_VARIABLES]
    return np.asarray(series.forcing[:, positions], dtype=np.float32)


def _static_vector(static_attributes: Sequence[float] | Mapping[str, float] | pd.Series) -> np.ndarray:
    """Coerce and validate one raw active-profile basin vector."""

    if isinstance(static_attributes, pd.Series):
        missing = sorted(set(HESS_STATIC_ATTRIBUTES).difference(static_attributes.index))
        if missing:
            raise KeyError(f"static attribute series is missing: {missing}")
        values = static_attributes.loc[list(HESS_STATIC_ATTRIBUTES)].to_numpy(dtype=np.float32)
    elif isinstance(static_attributes, Mapping):
        missing = sorted(set(HESS_STATIC_ATTRIBUTES).difference(static_attributes))
        if missing:
            raise KeyError(f"static attribute mapping is missing: {missing}")
        values = np.asarray([static_attributes[name] for name in HESS_STATIC_ATTRIBUTES], dtype=np.float32)
    else:
        values = np.asarray(static_attributes, dtype=np.float32)
    if values.shape != (len(HESS_STATIC_ATTRIBUTES),):
        raise ValueError(f"static_attributes must have shape ({len(HESS_STATIC_ATTRIBUTES)},).")
    if not np.isfinite(values).all():
        raise ValueError("static_attributes must be finite; fit imputation on training folds if needed.")
    return values


def _specific_discharge(series: HourlyStationSeries, area_km2: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert m3 s-1 to mm h-1 and mask negative/non-finite observations."""

    if isinstance(area_km2, (bool, np.bool_)) or not isinstance(area_km2, Real):
        raise TypeError("area_km2 must be a numeric scalar (not boolean).")
    if not np.isfinite(area_km2) or area_km2 <= 0:
        raise ValueError("area_km2 must be finite and positive.")
    discharge = np.asarray(series.discharge_m3s, dtype=np.float64)
    valid = np.isfinite(discharge) & (discharge >= 0)
    specific = discharge * (3.6 / float(area_km2))
    specific[~valid] = np.nan
    return specific.astype(np.float32), valid


def _history_inputs(
    series: HourlyStationSeries,
    end_index: int,
    layout: HESSHistoryLayout,
) -> dict[str, np.ndarray]:
    """Slice and aggregate the contiguous 8760-hour meteorological window."""

    end_index = _validated_index(end_index, name="end_index")
    first = end_index - layout.total_hours + 1
    if first < 0 or end_index >= len(series.time):
        raise IndexError("end_index does not have the requested contiguous history.")
    raw = _paper_forcing(series)[first : end_index + 1]
    if raw.shape != (layout.total_hours, len(HESS_FORCING_VARIABLES)):
        raise RuntimeError("unexpected history shape after validated slicing.")

    oldest = raw[: layout.coarse_hours]
    blocks = oldest.reshape(
        layout.daily_steps,
        layout.daily_block_hours,
        len(HESS_FORCING_VARIABLES),
    )
    # The paper applies an arithmetic mean to every channel, including fluxes.
    daily = blocks.mean(axis=1, dtype=np.float64).astype(np.float32)
    hourly = raw[layout.coarse_hours :].astype(np.float32, copy=False)
    daily_feature_mask = np.isfinite(daily)
    hourly_feature_mask = np.isfinite(hourly)
    return {
        "daily_forcing": daily,
        "daily_forcing_mask": daily_feature_mask,
        "daily_token_mask": daily_feature_mask.all(axis=1),
        "hourly_forcing": hourly,
        "hourly_forcing_mask": hourly_feature_mask,
        "hourly_token_mask": hourly_feature_mask.all(axis=1),
    }


def build_ungauged_hindcast_sample(
    series: HourlyStationSeries,
    verification_index: int,
    static_attributes: Sequence[float] | Mapping[str, float] | pd.Series,
    *,
    area_km2: float,
    config: HESSLSTMDataConfig = HESSLSTMDataConfig(),
) -> dict[str, object]:
    """Build one paper-style ungauged observed-forcing simulation sample.

    The meteorological window ends at ``verification_index``. The final 24
    hourly sequence states are supervised with their contemporaneous observed
    discharge values; these are 24 consecutive applications of the same
    one-step simulation task, *not* 24 forecast leads. No observed discharge is
    included among the inputs.
    """

    if not isinstance(config, HESSLSTMDataConfig):
        raise TypeError("config must be an HESSLSTMDataConfig instance.")
    verification_index = _validated_index(verification_index, name="verification_index")
    history = _history_inputs(series, verification_index, config.layout)
    specific_q, valid_q = _specific_discharge(series, area_km2)
    first_target = verification_index - config.ungauged_training_outputs + 1
    if first_target < 0:
        raise IndexError("verification_index lacks the requested training targets.")
    target_indices = np.arange(first_target, verification_index + 1, dtype=np.int64)

    return {
        "station_id": series.station_id,
        "verification_time": series.time[verification_index],
        **history,
        "static_attributes": _static_vector(static_attributes),
        "target": specific_q[target_indices],
        "target_mask": valid_q[target_indices],
        "target_times": np.asarray(series.time)[target_indices],
        "target_indices": target_indices,
        "output_sequence_indices": np.arange(
            config.layout.sequence_steps - config.ungauged_training_outputs,
            config.layout.sequence_steps,
            dtype=np.int64,
        ),
        "one_step_ahead_hours": 1,
        "forcing_source": "observed_nldas_hindcast",
        "experiment": "ungauged_observed_forcing_simulation",
    }


def build_gauged_forecast_sample(
    series: HourlyStationSeries,
    issue_index: int,
    static_attributes: Sequence[float] | Mapping[str, float] | pd.Series,
    *,
    area_km2: float,
    future_forcing: np.ndarray | None = None,
    allow_observed_future_forcing: bool = False,
    config: HESSLSTMDataConfig = HESSLSTMDataConfig(),
) -> dict[str, object]:
    """Build one gauged direct multi-lead sample without discharge leakage.

    Historical forcing and discharge both end at ``issue_index``. Future
    meteorology must contain every hour from +1 through +240 (or the maximum
    configured lead). Pass an issue-time forecast trajectory explicitly for an
    operational experiment. Setting ``allow_observed_future_forcing=True``
    instead uses future CAMELS-H/NLDAS observations and therefore produces a
    clearly labelled perfect-forcing hindcast.
    """

    if not isinstance(config, HESSLSTMDataConfig):
        raise TypeError("config must be an HESSLSTMDataConfig instance.")
    issue_index = _validated_index(issue_index, name="issue_index")
    history = _history_inputs(series, issue_index, config.layout)
    leads = _validated_leads(config.lead_hours)
    final_index = issue_index + config.future_hours
    if final_index >= len(series.time):
        raise IndexError("issue_index lacks the requested future-forcing and target horizon.")

    forcing = _paper_forcing(series)
    expected_shape = (config.future_hours, len(HESS_FORCING_VARIABLES))
    if future_forcing is None:
        if not allow_observed_future_forcing:
            raise ValueError(
                "future_forcing is required for forecasting; set "
                "allow_observed_future_forcing=True only for a perfect-forcing hindcast."
            )
        dense_future = forcing[issue_index + 1 : final_index + 1]
        forcing_source = "observed_nldas_oracle"
    else:
        dense_future = np.asarray(future_forcing, dtype=np.float32)
        forcing_source = "issue_time_forecast"
    if dense_future.shape != expected_shape:
        raise ValueError(f"future_forcing must have shape {expected_shape} in HESS channel order.")

    specific_q, valid_q = _specific_discharge(series, area_km2)
    flow_start = issue_index - config.layout.recent_hourly_hours + 1
    if flow_start < 0:  # guarded by the longer meteorological history, retained for clarity
        raise IndexError("issue_index lacks the requested discharge history.")
    target_indices = issue_index + leads
    flow_history = specific_q[flow_start : issue_index + 1]
    flow_mask = valid_q[flow_start : issue_index + 1]

    return {
        "station_id": series.station_id,
        "issue_time": series.time[issue_index],
        **history,
        "static_attributes": _static_vector(static_attributes),
        "flow_history": flow_history,
        "flow_mask": flow_mask,
        "future_forcing": dense_future.astype(np.float32, copy=False),
        "future_forcing_mask": np.isfinite(dense_future),
        "future_token_mask": np.isfinite(dense_future).all(axis=1),
        "target": specific_q[target_indices],
        "target_mask": valid_q[target_indices],
        "target_times": np.asarray(series.time)[target_indices],
        "target_indices": target_indices,
        "lead_hours": leads,
        "forcing_source": forcing_source,
        "experiment": "gauged_direct_multilead_forecast",
    }


def expand_lead_invariant_hindcast(
    prediction: np.ndarray,
    verification_times: Sequence[np.datetime64],
    *,
    target: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    lead_hours: Sequence[int] = DIRECT_LEAD_HOURS,
) -> dict[str, np.ndarray]:
    """Repeat one-step hindcasts over lead labels on one common valid-time set.

    This helper implements the user's lead-invariant ungauged benchmark without
    accidentally changing the evaluation population at different labels. The
    returned values are identical along the lead axis, so lead-wise metrics are
    identical when callers apply the returned ``valid_mask``. They remain
    observed-forcing simulations, not forecasts issued 1--240 hours earlier.

    ``prediction`` may be shaped ``[verification]`` or may have trailing output
    dimensions (for example, quantiles). The new lead axis is always axis 1.
    """

    values = np.asarray(prediction)
    times = np.asarray(verification_times)
    if values.ndim == 0:
        raise ValueError("prediction must have a verification-time dimension.")
    if times.ndim != 1 or len(times) != values.shape[0]:
        raise ValueError("verification_times must be one-dimensional and match prediction.")
    if not np.issubdtype(times.dtype, np.datetime64) or np.isnat(times).any():
        raise ValueError("verification_times must be finite datetime64 values.")
    leads = _validated_leads(lead_hours)

    if valid_mask is None:
        if values.ndim == 1:
            common_mask = np.isfinite(values)
        else:
            common_mask = np.isfinite(values).all(axis=tuple(range(1, values.ndim)))
    else:
        common_mask = np.asarray(valid_mask, dtype=bool)
        if common_mask.shape != (values.shape[0],):
            raise ValueError("valid_mask must have shape [verification].")

    expanded_target: np.ndarray | None = None
    if target is not None:
        target_values = np.asarray(target)
        if target_values.shape != (values.shape[0],):
            raise ValueError("target must have shape [verification].")
        common_mask &= np.isfinite(target_values)
        expanded_target = np.broadcast_to(
            target_values[:, None], (len(target_values), len(leads))
        ).copy()

    expanded_shape = (values.shape[0], len(leads), *values.shape[1:])
    expanded_prediction = np.broadcast_to(values[:, None, ...], expanded_shape).copy()
    expanded_mask = np.broadcast_to(common_mask[:, None], (len(common_mask), len(leads))).copy()
    result: dict[str, np.ndarray] = {
        "prediction": expanded_prediction,
        "verification_times": times.copy(),
        "lead_hours": leads,
        "valid_mask": expanded_mask,
    }
    if expanded_target is not None:
        result["target"] = expanded_target
    return result


if HESSHistoryLayout().coarse_hours != 8424:
    raise RuntimeError("The HESS coarse history must span exactly 8424 hours.")
if HESSHistoryLayout().daily_steps != 351 or HESSHistoryLayout().sequence_steps != 687:
    raise RuntimeError("The HESS sequence must contain 351 daily + 336 hourly steps.")
if len(HESS_FORCING_VARIABLES) != 11 or len(HESS_PAPER_STATIC_ATTRIBUTES) != 26:
    raise RuntimeError("The published HESS feature dimensions changed unexpectedly.")
if len(HESS_EXPANDED_STATIC_ATTRIBUTES) != 33:
    raise RuntimeError("The active expanded HESS profile must contain 33 attributes.")
if len(DIRECT_LEAD_HOURS) != 39 or DIRECT_LEAD_HOURS[-1] != 240:
    raise RuntimeError("The direct forecast schedule must contain 39 leads through 240 h.")
