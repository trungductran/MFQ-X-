"""Memory-efficient CAMELS-H batches for the HESS-style LSTM baselines.

The classes in this module separate expensive station loading from cheap epoch
sampling.  :class:`HESSStationStore` reads each selected NetCDF pair once,
converts discharge to specific discharge, applies a fold-local
:class:`~src.step2_lstm_training.HESSScaler`, and retains compact float32 arrays
in memory.  Individual 8760-hour windows are never materialized.  Instead, a
batch gathers views/slices from the station arrays and uses precomputed
trailing-24-hour forcing means for the 351 coarse tokens.

There are two intentionally different batch layouts:

* ``ungauged`` is the observed-forcing rainfall-runoff simulation used by the
  HESS paper.  The forcing sequence ends at the final verification hour and the
  targets are the final 24 contemporaneous discharge observations.  It is an
  *observed-forcing hindcast*, not a forecast issued up to 10 days earlier.
* ``gauged`` ends its history at an issue time, includes only the preceding 336
  hours of observed discharge, and supplies 240 dense future forcing hours.
  CAMELS-H contains analyzed NLDAS forcing rather than an issue-time weather
  forecast archive.  Consequently, use of those future values is a
  perfect-forcing/oracle experiment and requires explicit opt-in.  No future
  discharge is ever returned as a model input.

All tensors yielded here remain on CPU.  ``run_hess_lstm_epoch`` moves them to
CPU, CUDA, or MPS as requested, keeping device transfer in one controlled
place.  Random epochs are reproducible and basin balanced: stations are visited
once per shuffled cycle, then an endpoint is sampled uniformly within that
station.  This prevents long-record basins from dominating optimization.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import torch

from .step2_data import HourlyStationSeries, load_camels_h_station, normalize_station_id
from .step2_lstm import FORECAST_LEAD_HOURS
from .step2_lstm_data import (
    DIRECT_LEAD_HOURS,
    HESS_FORCING_VARIABLES,
    HESS_STATIC_ATTRIBUTES,
    HESSHistoryLayout,
    load_camels_v2_attributes,
)
from .step2_lstm_training import HESSScaler


BatchMode = Literal["ungauged", "gauged"]
_N_FORCINGS = len(HESS_FORCING_VARIABLES)
_N_STATIC = len(HESS_STATIC_ATTRIBUTES)
_UNGAUGED_OUTPUTS = 24
_FUTURE_HOURS = 240
_LEAD_INDICES = np.asarray(DIRECT_LEAD_HOURS, dtype=np.int64)


def _validate_layout(layout: HESSHistoryLayout) -> None:
    """Require the exact published 351-daily + 336-hourly layout."""

    if not isinstance(layout, HESSHistoryLayout):
        raise TypeError("layout must be an HESSHistoryLayout instance.")
    if (
        layout.total_hours != 365 * 24
        or layout.recent_hourly_hours != 14 * 24
        or layout.daily_block_hours != 24
        or layout.daily_steps != 351
    ):
        raise ValueError(
            "HESS batches require exactly 8760 history hours reduced to "
            "351 daily plus 336 hourly tokens."
        )


def _as_utc_hour(value: str | np.datetime64 | pd.Timestamp, *, name: str) -> np.datetime64:
    """Coerce a split boundary to an hour-resolution, timezone-naive UTC value."""

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid timestamp.") from error
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    if timestamp != timestamp.floor("h"):
        raise ValueError(f"{name} must fall on an exact hour.")
    return timestamp.to_datetime64().astype("datetime64[ns]")


def _trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Return strict trailing means in O(time * feature) without window copies.

    An output is NaN unless all ``window`` values for that feature are finite.
    The strict rule matches the LSTM input validation and avoids silently
    changing the meaning of an average when NLDAS values are missing.
    """

    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or window <= 0:
        raise ValueError("values must be two-dimensional and window must be positive.")
    output = np.full(values.shape, np.nan, dtype=np.float32)
    if len(values) < window:
        return output

    # Processing one feature at a time avoids a second time-by-feature float64
    # matrix while retaining stable cumulative sums for multi-decade records.
    for column in range(values.shape[1]):
        feature = values[:, column]
        finite = np.isfinite(feature)
        total = np.empty(len(feature) + 1, dtype=np.float64)
        count = np.empty(len(feature) + 1, dtype=np.int64)
        total[0] = 0.0
        count[0] = 0
        np.cumsum(np.where(finite, feature, 0.0), dtype=np.float64, out=total[1:])
        np.cumsum(finite, dtype=np.int64, out=count[1:])
        sums = total[window:] - total[:-window]
        counts = count[window:] - count[:-window]
        means = (sums / float(window)).astype(np.float32)
        means[counts != window] = np.nan
        output[window - 1 :, column] = means
    return output


def _prefix_count(mask: np.ndarray) -> np.ndarray:
    """Return an int64 prefix count with a leading zero."""

    prefix = np.empty(len(mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(np.asarray(mask, dtype=np.int64), out=prefix[1:])
    return prefix


def _base_endpoint_indices(
    forcing: np.ndarray,
    target_mask: np.ndarray,
    layout: HESSHistoryLayout,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate station-wide valid endpoints once using prefix sums."""

    length = len(forcing)
    forcing_complete = np.isfinite(forcing).all(axis=1)
    forcing_count = _prefix_count(forcing_complete)
    target_count = _prefix_count(target_mask)

    first = layout.total_hours - 1
    if length <= first:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty.copy(), np.empty(0, dtype=np.int16)

    ungauged = np.arange(first, length, dtype=np.int64)
    history_starts = ungauged - layout.total_hours + 1
    full_history = (
        forcing_count[ungauged + 1] - forcing_count[history_starts]
        == layout.total_hours
    )
    target_starts = ungauged - _UNGAUGED_OUTPUTS + 1
    has_target = (
        target_count[ungauged + 1] - target_count[target_starts]
        > 0
    )
    ungauged = ungauged[full_history & has_target]

    final_issue = length - _FUTURE_HOURS - 1
    if final_issue < first:
        gauged = np.empty(0, dtype=np.int64)
        flow_counts = np.empty(0, dtype=np.int16)
    else:
        gauged = np.arange(first, final_issue + 1, dtype=np.int64)
        combined_starts = gauged - layout.total_hours + 1
        combined_stops = gauged + _FUTURE_HOURS + 1
        expected = layout.total_hours + _FUTURE_HOURS
        full_forcing = (
            forcing_count[combined_stops] - forcing_count[combined_starts]
            == expected
        )
        lead_targets = target_mask[gauged[:, None] + _LEAD_INDICES[None, :]]
        has_lead_target = lead_targets.any(axis=1)
        gauged = gauged[full_forcing & has_lead_target]
        flow_starts = gauged - layout.recent_hourly_hours + 1
        flow_counts = (
            target_count[gauged + 1] - target_count[flow_starts]
        ).astype(np.int16)

    int32_max = np.iinfo(np.int32).max
    if length > int32_max:
        raise ValueError("station arrays are too long for compact int32 endpoint indices.")
    return (
        ungauged.astype(np.int32),
        gauged.astype(np.int32),
        flow_counts,
    )


@dataclass(frozen=True, slots=True)
class HESSStationData:
    """Standardized, in-memory arrays for one CAMELS-H basin.

    ``forcing_24h_mean`` is aligned to the original hourly time axis: position
    ``i`` is the strict mean over ``i-23:i+1``.  Endpoint arrays are compact
    int32 indices into that same axis.  Discharge is globally standardized in
    ``target``; missing or negative observations remain NaN and are described
    by ``target_mask``.
    """

    station_id: str
    time: np.ndarray
    forcing: np.ndarray
    forcing_24h_mean: np.ndarray
    target: np.ndarray
    target_mask: np.ndarray
    static_attributes: np.ndarray
    basin_target_std: float
    ungauged_endpoints: np.ndarray
    gauged_endpoints: np.ndarray
    gauged_flow_counts: np.ndarray

    def __post_init__(self) -> None:
        station = normalize_station_id(self.station_id)
        object.__setattr__(self, "station_id", station)
        length = len(self.time)
        if np.asarray(self.time).shape != (length,):
            raise ValueError("time must be one-dimensional.")
        if np.asarray(self.forcing).shape != (length, _N_FORCINGS):
            raise ValueError(f"forcing must have shape [time, {_N_FORCINGS}].")
        if np.asarray(self.forcing_24h_mean).shape != (length, _N_FORCINGS):
            raise ValueError(f"forcing_24h_mean must have shape [time, {_N_FORCINGS}].")
        if np.asarray(self.target).shape != (length,):
            raise ValueError("target must have shape [time].")
        if np.asarray(self.target_mask).shape != (length,):
            raise ValueError("target_mask must have shape [time].")
        if np.asarray(self.static_attributes).shape != (_N_STATIC,):
            raise ValueError(f"static_attributes must have shape [{_N_STATIC}].")
        if not np.isfinite(self.static_attributes).all():
            raise ValueError("standardized static attributes must be finite.")
        if self.target_mask.dtype != np.bool_:
            raise TypeError("target_mask must have Boolean dtype.")
        if self.ungauged_endpoints.ndim != 1 or self.gauged_endpoints.ndim != 1:
            raise ValueError("endpoint arrays must be one-dimensional.")
        if self.gauged_flow_counts.shape != self.gauged_endpoints.shape:
            raise ValueError("gauged_flow_counts must align with gauged_endpoints.")

    @property
    def memory_bytes(self) -> int:
        """Approximate bytes retained by the NumPy arrays in this record."""

        arrays = (
            self.time,
            self.forcing,
            self.forcing_24h_mean,
            self.target,
            self.target_mask,
            self.static_attributes,
            self.ungauged_endpoints,
            self.gauged_endpoints,
            self.gauged_flow_counts,
        )
        return int(sum(np.asarray(value).nbytes for value in arrays))


def _validate_hourly_series(series: HourlyStationSeries) -> np.ndarray:
    """Validate and return a contiguous nanosecond hourly time axis."""

    if not isinstance(series, HourlyStationSeries):
        raise TypeError("series entries must be HourlyStationSeries instances.")
    time = np.asarray(series.time)
    if time.ndim != 1 or not np.issubdtype(time.dtype, np.datetime64):
        raise TypeError("series.time must be a one-dimensional datetime64 array.")
    time = time.astype("datetime64[ns]")
    if len(time) == 0 or np.isnat(time).any():
        raise ValueError("series.time must be non-empty and contain no missing timestamps.")
    if len(time) > 1 and not np.all(np.diff(time) == np.timedelta64(1, "h")):
        raise ValueError("series.time must be strictly increasing at one-hour intervals.")
    missing = sorted(set(HESS_FORCING_VARIABLES).difference(series.forcing_names))
    if missing:
        raise KeyError(f"station {series.station_id} is missing forcing variables: {missing}")
    if len(set(series.forcing_names)) != len(series.forcing_names):
        raise ValueError("series.forcing_names must not contain duplicates.")
    return np.ascontiguousarray(time)


def _coerce_static_vector(values: object) -> np.ndarray:
    """Return one raw static vector in exact HESS attribute order."""

    if isinstance(values, pd.Series):
        missing = sorted(set(HESS_STATIC_ATTRIBUTES).difference(values.index))
        if missing:
            raise KeyError(f"static attribute row is missing columns: {missing}")
        result = values.loc[list(HESS_STATIC_ATTRIBUTES)].to_numpy(dtype=np.float32)
    elif isinstance(values, Mapping):
        missing = sorted(set(HESS_STATIC_ATTRIBUTES).difference(values))
        if missing:
            raise KeyError(f"static attribute mapping is missing columns: {missing}")
        result = np.asarray([values[name] for name in HESS_STATIC_ATTRIBUTES], dtype=np.float32)
    else:
        result = np.asarray(values, dtype=np.float32)
    if result.shape != (_N_STATIC,):
        raise ValueError(f"each static attribute vector must have shape ({_N_STATIC},).")
    if not np.isfinite(result).all():
        raise ValueError("raw static attributes must be finite.")
    return np.ascontiguousarray(result)


def _normalized_station_mapping(values: Mapping[object, object]) -> dict[str, object]:
    """Normalize station-keyed mappings and reject collisions."""

    output: dict[str, object] = {}
    for key, value in values.items():
        station = normalize_station_id(key)
        if station in output:
            raise ValueError(f"duplicate normalized station identifier {station}.")
        output[station] = value
    return output


def _static_lookup(
    static_attributes: pd.DataFrame | pd.Series | Mapping[object, object] | Sequence[float],
    stations: Sequence[str],
) -> dict[str, np.ndarray]:
    """Resolve single- or multiple-station static attribute inputs."""

    if isinstance(static_attributes, pd.DataFrame):
        frame = static_attributes.copy()
        frame.index = [normalize_station_id(value) for value in frame.index]
        if frame.index.duplicated().any():
            raise ValueError("static attribute table has duplicate station identifiers.")
        absent = sorted(set(stations).difference(frame.index))
        if absent:
            raise KeyError(f"static attributes are missing stations: {absent[:10]}")
        return {station: _coerce_static_vector(frame.loc[station]) for station in stations}

    if isinstance(static_attributes, Mapping) and set(HESS_STATIC_ATTRIBUTES).issubset(
        static_attributes
    ):
        if len(stations) != 1:
            raise ValueError("an attribute-name mapping can only describe one station.")
        return {stations[0]: _coerce_static_vector(static_attributes)}

    if isinstance(static_attributes, Mapping):
        by_station = _normalized_station_mapping(static_attributes)
        absent = sorted(set(stations).difference(by_station))
        if absent:
            raise KeyError(f"static attributes are missing stations: {absent[:10]}")
        return {station: _coerce_static_vector(by_station[station]) for station in stations}

    if len(stations) != 1:
        raise ValueError("a single static vector can only describe one station.")
    return {stations[0]: _coerce_static_vector(static_attributes)}


def _area_lookup(
    area_km2: float | Mapping[object, float] | None,
    static_by_station: Mapping[str, np.ndarray],
) -> dict[str, float]:
    """Resolve drainage areas, defaulting to raw ``area_gages2``."""

    stations = tuple(static_by_station)
    if area_km2 is None:
        area_position = HESS_STATIC_ATTRIBUTES.index("area_gages2")
        output = {
            station: float(static_by_station[station][area_position])
            for station in stations
        }
    elif isinstance(area_km2, Mapping):
        normalized = _normalized_station_mapping(area_km2)
        absent = sorted(set(stations).difference(normalized))
        if absent:
            raise KeyError(f"drainage areas are missing stations: {absent[:10]}")
        output = {station: float(normalized[station]) for station in stations}
    else:
        if len(stations) != 1:
            raise ValueError("a scalar area_km2 can only describe one station.")
        output = {stations[0]: float(area_km2)}
    invalid = [station for station, area in output.items() if not np.isfinite(area) or area <= 0]
    if invalid:
        raise ValueError(f"drainage areas must be finite and positive: {invalid[:10]}")
    return output


def _basin_std_lookup(scaler: HESSScaler) -> dict[str, float]:
    """Normalize the scaler's station-specific NSE* standard deviations."""

    output: dict[str, float] = {}
    for raw_station, raw_value in scaler.basin_target_std.items():
        station = normalize_station_id(raw_station)
        value = float(raw_value)
        if station in output:
            raise ValueError(f"duplicate basin_target_std for station {station}.")
        if not np.isfinite(value) or value < 0:
            raise ValueError("basin_target_std values must be finite and non-negative.")
        output[station] = value
    return output


def _prepare_station(
    series: HourlyStationSeries,
    raw_static: np.ndarray,
    area_km2: float,
    scaler: HESSScaler,
    basin_std: Mapping[str, float],
    layout: HESSHistoryLayout,
) -> HESSStationData:
    """Standardize and index one already-loaded station series."""

    time = _validate_hourly_series(series)
    station = normalize_station_id(series.station_id)
    positions = [series.forcing_names.index(name) for name in HESS_FORCING_VARIABLES]
    raw_forcing = np.asarray(series.forcing[:, positions], dtype=np.float32)
    forcing = np.ascontiguousarray(scaler.transform_forcing(raw_forcing), dtype=np.float32)
    if forcing.shape != (len(time), _N_FORCINGS):
        raise ValueError("scaler forcing dimension does not match HESS forcing variables.")

    discharge = np.asarray(series.discharge_m3s, dtype=np.float32)
    target_mask = np.isfinite(discharge) & (discharge >= 0)
    specific = discharge * np.float32(3.6 / area_km2)
    specific = specific.astype(np.float32, copy=False)
    specific[~target_mask] = np.nan
    target = np.ascontiguousarray(scaler.transform_target(specific), dtype=np.float32)
    static = np.ascontiguousarray(scaler.transform_static(raw_static), dtype=np.float32)
    if static.shape != (_N_STATIC,):
        raise ValueError("scaler static dimension does not match HESS static attributes.")

    forcing_24h_mean = _trailing_mean(forcing, layout.daily_block_hours)
    ungauged, gauged, flow_counts = _base_endpoint_indices(
        forcing, target_mask, layout
    )
    return HESSStationData(
        station_id=station,
        time=time,
        forcing=forcing,
        forcing_24h_mean=forcing_24h_mean,
        target=target,
        target_mask=np.ascontiguousarray(target_mask, dtype=np.bool_),
        static_attributes=static,
        basin_target_std=float(basin_std.get(station, np.nan)),
        ungauged_endpoints=ungauged,
        gauged_endpoints=gauged,
        gauged_flow_counts=flow_counts,
    )


class HESSStationStore(Mapping[str, HESSStationData]):
    """Read-only mapping of basin IDs to preprocessed in-memory station arrays.

    The store is intentionally fold-local: construct it with the station list
    needed by one job and a scaler fit only on that job's training basins and
    1980--2005 data.  Keeping one store alive across all 30 epochs eliminates
    repeated NetCDF reads while avoiding the far larger cost of storing every
    possible 8760-hour sample window.
    """

    def __init__(
        self,
        stations: Mapping[str, HESSStationData],
        *,
        layout: HESSHistoryLayout = HESSHistoryLayout(),
    ) -> None:
        _validate_layout(layout)
        normalized: dict[str, HESSStationData] = {}
        for raw_station, record in stations.items():
            station = normalize_station_id(raw_station)
            if not isinstance(record, HESSStationData):
                raise TypeError("stations values must be HESSStationData instances.")
            if station != record.station_id:
                raise ValueError("station mapping keys must match record station_id values.")
            if station in normalized:
                raise ValueError(f"duplicate station {station}.")
            normalized[station] = record
        if not normalized:
            raise ValueError("stations must contain at least one basin.")
        self._stations = MappingProxyType(dict(sorted(normalized.items())))
        self.layout = layout

    def __getitem__(self, station_id: str) -> HESSStationData:
        return self._stations[normalize_station_id(station_id)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._stations)

    def __len__(self) -> int:
        return len(self._stations)

    @property
    def memory_bytes(self) -> int:
        """Approximate bytes held across all station NumPy arrays."""

        return sum(record.memory_bytes for record in self._stations.values())

    @classmethod
    def from_series(
        cls,
        series: HourlyStationSeries | Sequence[HourlyStationSeries],
        *,
        static_attributes: (
            pd.DataFrame | pd.Series | Mapping[object, object] | Sequence[float]
        ),
        scaler: HESSScaler,
        area_km2: float | Mapping[object, float] | None = None,
        layout: HESSHistoryLayout = HESSHistoryLayout(),
    ) -> HESSStationStore:
        """Build a small store from already-loaded series (especially tests).

        ``static_attributes`` can be an exact active-profile vector for a single
        series, a mapping of attribute names for one series, a station-indexed
        mapping, or a station-indexed DataFrame.  If ``area_km2`` is omitted,
        raw ``area_gages2`` supplies the discharge conversion area.
        """

        if not isinstance(scaler, HESSScaler):
            raise TypeError("scaler must be an HESSScaler instance.")
        _validate_layout(layout)
        if isinstance(series, HourlyStationSeries):
            sequences = (series,)
        else:
            sequences = tuple(series)
        if not sequences:
            raise ValueError("series must contain at least one station.")
        station_ids = tuple(normalize_station_id(item.station_id) for item in sequences)
        if len(set(station_ids)) != len(station_ids):
            raise ValueError("series contains duplicate station identifiers.")
        static = _static_lookup(static_attributes, station_ids)
        areas = _area_lookup(area_km2, static)
        basin_std = _basin_std_lookup(scaler)
        records = {
            station: _prepare_station(
                item,
                static[station],
                areas[station],
                scaler,
                basin_std,
                layout,
            )
            for station, item in zip(station_ids, sequences, strict=True)
        }
        return cls(records, layout=layout)

    @classmethod
    def from_camels_h(
        cls,
        root: str | Path,
        station_ids: Sequence[str | int],
        *,
        scaler: HESSScaler,
        static_attributes: pd.DataFrame | None = None,
        area_km2: Mapping[object, float] | None = None,
        layout: HESSHistoryLayout = HESSHistoryLayout(),
    ) -> HESSStationStore:
        """Load selected CAMELS-H basins once and create an in-memory store.

        Files are opened once per station during construction; epoch sampling
        performs no NetCDF I/O. By default, the expanded 33 CAMELS v2 attributes
        are loaded below ``root`` and raw ``area_gages2`` is used to convert
        m3 s-1 to mm h-1.  Supplying ``area_km2`` overrides only that conversion.
        """

        if not isinstance(scaler, HESSScaler):
            raise TypeError("scaler must be an HESSScaler instance.")
        _validate_layout(layout)
        stations = tuple(normalize_station_id(value) for value in station_ids)
        if not stations or len(set(stations)) != len(stations):
            raise ValueError("station_ids must be non-empty and unique.")
        if static_attributes is None:
            attributes = load_camels_v2_attributes(root, stations)
        else:
            attributes = static_attributes.copy()
            attributes.index = [normalize_station_id(value) for value in attributes.index]
        static = _static_lookup(attributes, stations)
        areas = _area_lookup(area_km2, static)
        basin_std = _basin_std_lookup(scaler)

        records: dict[str, HESSStationData] = {}
        for station in stations:
            loaded = load_camels_h_station(
                root,
                station,
                forcing_variables=HESS_FORCING_VARIABLES,
            )
            records[station] = _prepare_station(
                loaded,
                static[station],
                areas[station],
                scaler,
                basin_std,
                layout,
            )
        return cls(records, layout=layout)

    def valid_endpoint_indices(
        self,
        mode: BatchMode,
        start: str | np.datetime64 | pd.Timestamp,
        end: str | np.datetime64 | pd.Timestamp,
        *,
        stride_hours: int = 1,
        minimum_flow_history_fraction: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Return split-safe endpoint indices without constructing windows.

        For ``ungauged``, all 24 output times must lie inside ``[start, end]``.
        For ``gauged``, the issue time and complete +240 h horizon must lie
        inside the interval.  Endpoints also require complete forcing and at
        least one observed target; individual missing discharge targets remain
        represented by ``target_mask``.

        ``minimum_flow_history_fraction`` applies only to gauged batches and is
        the required observed fraction of the preceding 336 discharge hours.
        It can be zero because the model has an explicit mask, though a positive
        threshold is recommended for a genuinely gauge-informed experiment.
        """

        if mode not in ("ungauged", "gauged"):
            raise ValueError("mode must be 'ungauged' or 'gauged'.")
        if isinstance(stride_hours, bool) or not isinstance(stride_hours, int):
            raise TypeError("stride_hours must be an integer.")
        if stride_hours <= 0:
            raise ValueError("stride_hours must be positive.")
        if not 0.0 <= minimum_flow_history_fraction <= 1.0:
            raise ValueError("minimum_flow_history_fraction must be in [0, 1].")
        if mode == "ungauged" and minimum_flow_history_fraction != 0.0:
            raise ValueError("minimum_flow_history_fraction applies only to gauged batches.")

        split_start = _as_utc_hour(start, name="start")
        split_end = _as_utc_hour(end, name="end")
        if split_end < split_start:
            raise ValueError("end must not precede start.")

        selected: dict[str, np.ndarray] = {}
        for station, record in self._stations.items():
            if mode == "ungauged":
                endpoints = record.ungauged_endpoints.astype(np.int64, copy=False)
                if len(endpoints):
                    first_target = endpoints - _UNGAUGED_OUTPUTS + 1
                    keep = (
                        (record.time[first_target] >= split_start)
                        & (record.time[endpoints] <= split_end)
                    )
            else:
                endpoints = record.gauged_endpoints.astype(np.int64, copy=False)
                if len(endpoints):
                    keep = (
                        (record.time[endpoints] >= split_start)
                        & (record.time[endpoints + _FUTURE_HOURS] <= split_end)
                    )
                    required = math.ceil(
                        minimum_flow_history_fraction * self.layout.recent_hourly_hours
                    )
                    keep &= record.gauged_flow_counts >= required
            if not len(endpoints):
                selected[station] = np.empty(0, dtype=np.int32)
                continue
            endpoints = endpoints[keep]
            if stride_hours > 1 and len(endpoints):
                elapsed_hours = (
                    (record.time[endpoints] - split_start) / np.timedelta64(1, "h")
                ).astype(np.int64)
                endpoints = endpoints[np.mod(elapsed_hours, stride_hours) == 0]
            selected[station] = endpoints.astype(np.int32, copy=False)
        return selected


class HESSBatchFactory:
    """Callable, reproducible epoch factory for one model/split combination.

    Pass an instance directly as ``train_batches`` to ``fit_hess_lstm``; that
    function calls it with the one-indexed epoch.  The same instance also works
    as a no-argument validation factory because ``epoch`` defaults to zero.

    Parameters
    ----------
    mode
        ``"ungauged"`` yields the paper-style 24-output observed-forcing
        simulation layout. ``"gauged"`` yields the separate 39-lead direct
        forecast layout.
    shuffle
        When true, draw basin-balanced random endpoints. When false, traverse
        stations and endpoints deterministically, which is appropriate for
        evaluation. Random sampling never materializes an endpoint-pair table.
    samples_per_epoch
        Optional cap on yielded examples. ``None`` uses the number of available
        endpoints, while still sampling them basin-balanced with replacement
        when ``shuffle=True``.
    allow_observed_future_forcing
        Required for gauged CAMELS-H batches. It acknowledges that the +1 to
        +240 h NLDAS values are observed analyses (an oracle), not meteorology
        available at the issue time. Use a forecast-archive loader for a truly
        operational experiment.
    require_basin_target_std
        Keep true for training or validation with the paper's NSE* loss. Set
        false only for held-out inference, where a fold-local scaler correctly
        has no discharge standard deviation for never-trained basins. Those
        batches contain NaN in ``basin_target_std`` and must not be passed to
        ``run_hess_lstm_epoch``; the model inputs and predictions remain valid.
    """

    def __init__(
        self,
        store: HESSStationStore,
        *,
        mode: BatchMode,
        start: str | np.datetime64 | pd.Timestamp,
        end: str | np.datetime64 | pd.Timestamp,
        batch_size: int,
        seed: int = 110,
        shuffle: bool = True,
        samples_per_epoch: int | None = None,
        stride_hours: int = 1,
        minimum_flow_history_fraction: float = 0.0,
        drop_last: bool = False,
        allow_observed_future_forcing: bool = False,
        require_basin_target_std: bool = True,
    ) -> None:
        if not isinstance(store, HESSStationStore):
            raise TypeError("store must be an HESSStationStore instance.")
        if mode not in ("ungauged", "gauged"):
            raise ValueError("mode must be 'ungauged' or 'gauged'.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if samples_per_epoch is not None and (
            isinstance(samples_per_epoch, bool)
            or not isinstance(samples_per_epoch, int)
            or samples_per_epoch <= 0
        ):
            raise ValueError("samples_per_epoch must be a positive integer or None.")
        if mode == "gauged" and not allow_observed_future_forcing:
            raise ValueError(
                "CAMELS-H future NLDAS is observed oracle forcing. Set "
                "allow_observed_future_forcing=True only for a labelled "
                "perfect-forcing experiment."
            )
        if mode == "ungauged" and allow_observed_future_forcing:
            raise ValueError(
                "allow_observed_future_forcing is only meaningful for gauged batches."
            )

        endpoints = store.valid_endpoint_indices(
            mode,
            start,
            end,
            stride_hours=stride_hours,
            minimum_flow_history_fraction=minimum_flow_history_fraction,
        )
        endpoints = {station: values for station, values in endpoints.items() if len(values)}
        if not endpoints:
            raise ValueError("no valid endpoints exist for the requested stations and split.")
        missing_std = [
            station
            for station in endpoints
            if not np.isfinite(store[station].basin_target_std)
            or store[station].basin_target_std < 0
        ]
        if missing_std and require_basin_target_std:
            raise KeyError(
                "HESSScaler has no finite basin_target_std for selected stations: "
                f"{missing_std[:10]}. Fit the scaler on training basins before "
                "constructing loss batches, or set require_basin_target_std=False "
                "for prediction-only held-out batches."
            )

        self.store = store
        self.mode = mode
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = bool(shuffle)
        self.samples_per_epoch = samples_per_epoch
        self.drop_last = bool(drop_last)
        self.allow_observed_future_forcing = bool(allow_observed_future_forcing)
        self.require_basin_target_std = bool(require_basin_target_std)
        self.endpoint_indices = MappingProxyType(endpoints)
        self.station_ids = tuple(endpoints)
        self._station_positions = {
            station: index for index, station in enumerate(self.store)
        }
        self.available_samples = int(sum(len(values) for values in endpoints.values()))

        layout = store.layout
        first_daily_end = -layout.total_hours + layout.daily_block_hours
        final_daily_end = -layout.recent_hourly_hours
        self._daily_offsets = np.arange(
            first_daily_end,
            final_daily_end + 1,
            layout.daily_block_hours,
            dtype=np.int64,
        )
        if self._daily_offsets.shape != (layout.daily_steps,):
            raise RuntimeError("internal daily offsets do not match the HESS layout.")

    @property
    def epoch_samples(self) -> int:
        """Number of examples requested before optional final-batch dropping."""

        if self.samples_per_epoch is None:
            return self.available_samples
        return min(self.samples_per_epoch, self.available_samples)

    def __len__(self) -> int:
        """Number of batches yielded in one epoch."""

        if self.drop_last:
            return self.epoch_samples // self.batch_size
        return math.ceil(self.epoch_samples / self.batch_size)

    def __call__(self, epoch: int = 0) -> Iterator[dict[str, torch.Tensor]]:
        """Create a fresh iterator; repeated calls never exhaust the factory."""

        return self.iter_batches(epoch)

    def _random_references(
        self,
        count: int,
        rng: np.random.Generator,
    ) -> Iterator[tuple[str, int]]:
        """Yield station-balanced references without a cross-station pair array."""

        produced = 0
        while produced < count:
            order = rng.permutation(len(self.station_ids))
            for station_position in order:
                station = self.station_ids[int(station_position)]
                endpoints = self.endpoint_indices[station]
                endpoint = int(endpoints[int(rng.integers(len(endpoints)))])
                yield station, endpoint
                produced += 1
                if produced == count:
                    return

    def _ordered_references(self, count: int) -> Iterator[tuple[str, int]]:
        """Yield deterministic station-major references up to ``count``."""

        produced = 0
        for station in self.station_ids:
            for endpoint in self.endpoint_indices[station]:
                yield station, int(endpoint)
                produced += 1
                if produced == count:
                    return

    def iter_batches(self, epoch: int = 0) -> Iterator[dict[str, torch.Tensor]]:
        """Yield one CPU-tensor epoch for the configured experiment."""

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        count = self.epoch_samples
        if self.drop_last:
            count -= count % self.batch_size
        if count == 0:
            return
        if self.shuffle:
            mode_code = 0 if self.mode == "ungauged" else 1
            rng = np.random.default_rng(np.random.SeedSequence((self.seed, epoch, mode_code)))
            references = self._random_references(count, rng)
        else:
            references = self._ordered_references(count)

        pending: list[tuple[str, int]] = []
        for reference in references:
            pending.append(reference)
            if len(pending) == self.batch_size:
                yield self._build_batch(pending)
                pending = []
        if pending and not self.drop_last:
            yield self._build_batch(pending)

    def _build_batch(self, references: Sequence[tuple[str, int]]) -> dict[str, torch.Tensor]:
        """Gather one batch directly from station arrays."""

        batch = len(references)
        layout = self.store.layout
        daily = np.empty((batch, layout.daily_steps, _N_FORCINGS), dtype=np.float32)
        hourly = np.empty(
            (batch, layout.recent_hourly_hours, _N_FORCINGS), dtype=np.float32
        )
        static = np.empty((batch, _N_STATIC), dtype=np.float32)
        basin_std = np.empty(batch, dtype=np.float32)
        station_index = np.empty(batch, dtype=np.int64)
        endpoint_index = np.empty(batch, dtype=np.int64)
        endpoint_time_ns = np.empty(batch, dtype=np.int64)

        if self.mode == "ungauged":
            target = np.empty((batch, _UNGAUGED_OUTPUTS), dtype=np.float32)
            target_mask = np.empty((batch, _UNGAUGED_OUTPUTS), dtype=np.bool_)
        else:
            flow_history = np.empty(
                (batch, layout.recent_hourly_hours), dtype=np.float32
            )
            flow_mask = np.empty(
                (batch, layout.recent_hourly_hours), dtype=np.bool_
            )
            future_forcing = np.empty(
                (batch, _FUTURE_HOURS, _N_FORCINGS), dtype=np.float32
            )
            target = np.empty((batch, len(_LEAD_INDICES)), dtype=np.float32)
            target_mask = np.empty((batch, len(_LEAD_INDICES)), dtype=np.bool_)

        for row, (station, endpoint) in enumerate(references):
            record = self.store[station]
            daily[row] = record.forcing_24h_mean[endpoint + self._daily_offsets]
            history_start = endpoint - layout.recent_hourly_hours + 1
            hourly[row] = record.forcing[history_start : endpoint + 1]
            static[row] = record.static_attributes
            basin_std[row] = record.basin_target_std
            station_index[row] = self._station_positions[station]
            endpoint_index[row] = endpoint
            endpoint_time_ns[row] = record.time[endpoint].astype(np.int64)

            if self.mode == "ungauged":
                target_start = endpoint - _UNGAUGED_OUTPUTS + 1
                target[row] = record.target[target_start : endpoint + 1]
                target_mask[row] = record.target_mask[target_start : endpoint + 1]
            else:
                flow_history[row] = record.target[history_start : endpoint + 1]
                flow_mask[row] = record.target_mask[history_start : endpoint + 1]
                # These are observed NLDAS analyses. The constructor's explicit
                # opt-in prevents silently describing them as issue-time forecasts.
                future_forcing[row] = record.forcing[
                    endpoint + 1 : endpoint + _FUTURE_HOURS + 1
                ]
                target_positions = endpoint + _LEAD_INDICES
                target[row] = record.target[target_positions]
                target_mask[row] = record.target_mask[target_positions]

        result = {
            "daily_forcing": torch.from_numpy(daily),
            "hourly_forcing": torch.from_numpy(hourly),
            "static_attributes": torch.from_numpy(static),
            "target": torch.from_numpy(target),
            "target_mask": torch.from_numpy(target_mask),
            "basin_target_std": torch.from_numpy(basin_std),
            # Numeric provenance stays tensor-valued, so generic device loops
            # can handle every item without special cases. Models ignore it.
            "station_index": torch.from_numpy(station_index),
            "endpoint_index": torch.from_numpy(endpoint_index),
            "endpoint_time_ns": torch.from_numpy(endpoint_time_ns),
        }
        if self.mode == "gauged":
            result.update(
                {
                    "flow_history": torch.from_numpy(flow_history),
                    "flow_mask": torch.from_numpy(flow_mask),
                    "future_forcing": torch.from_numpy(future_forcing),
                }
            )
        return result


if tuple(DIRECT_LEAD_HOURS) != tuple(FORECAST_LEAD_HOURS):
    raise RuntimeError("data and model lead schedules must be identical.")
if len(_LEAD_INDICES) != 39 or _LEAD_INDICES[-1] != _FUTURE_HOURS:
    raise RuntimeError("HESS gauged batches require 39 leads through +240 h.")


__all__ = [
    "BatchMode",
    "HESSBatchFactory",
    "HESSStationData",
    "HESSStationStore",
]
