"""Memory-efficient CAMELS-H batches for MFGAP-X.

MFGAP-X consumes three overlapping meteorological histories ending at one
forecast issue time: 168 hourly tokens, 120 six-hour tokens, and 365 daily
tokens.  This module gathers those windows lazily from
:class:`~src.step2_lstm_batches.HESSStationStore`; it never materializes the
millions of possible windows.  The store already contains fold-local,
standardized hourly forcing, discharge, and the active 33 CAMELS attributes.

The six-hour and daily histories follow :mod:`src.step2_data`: standardized
``Rainf`` and ``PotEvap`` are accumulated within each block, while all other
channels are averaged.  This is deliberately different from the HESS LSTM's
all-channel daily mean and preserves the established MFGAP-X input contract.

Both modes are direct 39-lead experiments through +240 h.  ``gauged`` exposes
only the final 168 discharge values at or before the issue time. ``ungauged``
returns an identically shaped all-zero flow tensor, an all-false flow mask, and
``gauge_available=False``; target-basin discharge can therefore never enter
the model.  Future CAMELS-H NLDAS is observed analysis, not an issue-time
weather forecast, and requires an explicit oracle-forcing opt-in.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import math
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import torch

from .step2_data import (
    ACCUMULATED_FORCINGS,
    FORCING_VARIABLES,
    HistoryLayout,
    normalize_station_id,
)
from .step2_experiment import spatial_fold_roles
from .step2_lstm_batches import HESSStationData, HESSStationStore
from .step2_lstm_data import (
    DIRECT_LEAD_HOURS,
    HESS_FORCING_VARIABLES,
    HESS_STATIC_ATTRIBUTES,
)


MFGAPMode = Literal["ungauged", "gauged"]
OuterFoldRole = Literal["development", "held_out"]

_N_FORCINGS = len(HESS_FORCING_VARIABLES)
_N_STATIC = len(HESS_STATIC_ATTRIBUTES)
_LEAD_INDICES = np.asarray(DIRECT_LEAD_HOURS, dtype=np.int64)
_FUTURE_HOURS = int(_LEAD_INDICES[-1])
_FLOW_HOURS = HistoryLayout().hourly_tokens
_ACCUMULATED_POSITIONS = np.asarray(
    [
        position
        for position, name in enumerate(HESS_FORCING_VARIABLES)
        if name in ACCUMULATED_FORCINGS
    ],
    dtype=np.int64,
)

if set(HESS_FORCING_VARIABLES) != set(FORCING_VARIABLES):
    raise RuntimeError("HESS and MFGAP-X forcing variables must describe the same channels.")
if len(_LEAD_INDICES) != 39 or _FUTURE_HOURS != 240:
    raise RuntimeError("MFGAP-X batches require 39 direct leads through +240 h.")


def _as_utc_hour(
    value: str | np.datetime64 | pd.Timestamp,
    *,
    name: str,
) -> np.datetime64:
    """Coerce one temporal boundary to a timezone-naive UTC hour."""

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid timestamp.") from error
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    if timestamp != timestamp.floor("h"):
        raise ValueError(f"{name} must fall on an exact hour.")
    return timestamp.to_datetime64().astype("datetime64[ns]")


def _prefix_count(mask: np.ndarray) -> np.ndarray:
    """Return an int64 prefix count with a leading zero."""

    prefix = np.empty(len(mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(np.asarray(mask, dtype=np.int64), out=prefix[1:])
    return prefix


def _aggregate_history(raw: np.ndarray, block_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate complete trailing blocks with the established MFGAP rules.

    Input values are already standardized at the hourly scale by the
    fold-local :class:`~src.step2_lstm_training.HESSScaler`.  Accumulating flux
    z-scores is intentional: it keeps all three resolutions derived solely
    from the store, with no fold-global information reconstructed in a batch
    worker.
    """

    values = np.asarray(raw, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != _N_FORCINGS:
        raise ValueError(f"raw forcing must have shape [time, {_N_FORCINGS}].")
    if block_hours <= 0 or len(values) % block_hours:
        raise ValueError("raw history length must be divisible by block_hours.")
    blocks = values.reshape(len(values) // block_hours, block_hours, _N_FORCINGS)
    finite = np.isfinite(blocks)
    with np.errstate(invalid="ignore", divide="ignore"):
        output = np.nanmean(blocks, axis=1, dtype=np.float64)
        if len(_ACCUMULATED_POSITIONS):
            output[:, _ACCUMULATED_POSITIONS] = np.nansum(
                blocks[:, :, _ACCUMULATED_POSITIONS],
                axis=1,
                dtype=np.float64,
            )
    valid = finite.any(axis=1).all(axis=1)
    output[~valid] = np.nan
    return output.astype(np.float32), valid


def _candidate_endpoints(
    record: HESSStationData,
    layout: HistoryLayout,
) -> np.ndarray:
    """Find complete history/future endpoints without constructing windows."""

    length = len(record.time)
    first = layout.maximum_history_hours - 1
    final = length - _FUTURE_HOURS - 1
    if final < first:
        return np.empty(0, dtype=np.int32)

    endpoints = np.arange(first, final + 1, dtype=np.int64)
    forcing_complete = np.isfinite(record.forcing).all(axis=1)
    forcing_count = _prefix_count(forcing_complete)
    starts = endpoints - layout.maximum_history_hours + 1
    stops = endpoints + _FUTURE_HOURS + 1
    expected = layout.maximum_history_hours + _FUTURE_HOURS
    complete = forcing_count[stops] - forcing_count[starts] == expected

    targets = record.target_mask[endpoints[:, None] + _LEAD_INDICES[None, :]]
    endpoints = endpoints[complete & targets.any(axis=1)]
    if len(record.time) > np.iinfo(np.int32).max:
        raise ValueError("station arrays are too long for compact int32 endpoints.")
    return endpoints.astype(np.int32, copy=False)


def outer_fold_station_ids(
    fold_table: pd.DataFrame,
    held_out_fold: int,
    role: OuterFoldRole,
    *,
    station_column: str = "station_id",
    fold_column: str = "spatial_fold",
) -> tuple[str, ...]:
    """Select development or held-out basins using the shared outer folds.

    The development set supplies both the 1980--2005 training period and the
    2006--2014 temporal validation period.  The held-out set is reserved for
    the 2015--2025 out-of-fold test, matching the LSTM experiment.
    """

    if role not in ("development", "held_out"):
        raise ValueError("role must be 'development' or 'held_out'.")
    roles = spatial_fold_roles(
        fold_table,
        held_out_fold,
        station_column=station_column,
        fold_column=fold_column,
    )
    key = "train_basins" if role == "development" else "test_basins"
    return tuple(roles[key])


class MFGAPBatchFactory:
    """Build reproducible CPU batches directly from station arrays.

    ``station_ids`` is the spatial-leakage boundary.  For an outer fold, pass
    :func:`outer_fold_station_ids` with role ``"development"`` for training
    and temporal validation, or role ``"held_out"`` for out-of-fold testing.
    Construct the underlying store and its scaler from development basins
    only; a held-out prediction store may reuse that scaler.
    """

    forcing_source = "observed_nldas_oracle"

    def __init__(
        self,
        store: HESSStationStore,
        *,
        mode: MFGAPMode,
        start: str | np.datetime64 | pd.Timestamp,
        end: str | np.datetime64 | pd.Timestamp,
        batch_size: int,
        station_ids: Sequence[str] | None = None,
        layout: HistoryLayout = HistoryLayout(),
        seed: int = 110,
        shuffle: bool = True,
        samples_per_epoch: int | None = None,
        stride_hours: int = 1,
        minimum_flow_history_fraction: float = 0.0,
        drop_last: bool = False,
        allow_observed_future_forcing: bool = False,
        require_basin_target_std: bool = False,
    ) -> None:
        if not isinstance(store, HESSStationStore):
            raise TypeError("store must be an HESSStationStore instance.")
        if mode not in ("ungauged", "gauged"):
            raise ValueError("mode must be 'ungauged' or 'gauged'.")
        if not isinstance(layout, HistoryLayout):
            raise TypeError("layout must be a HistoryLayout instance.")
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
        if isinstance(stride_hours, bool) or not isinstance(stride_hours, int):
            raise TypeError("stride_hours must be an integer.")
        if stride_hours <= 0:
            raise ValueError("stride_hours must be positive.")
        if not 0.0 <= minimum_flow_history_fraction <= 1.0:
            raise ValueError("minimum_flow_history_fraction must be in [0, 1].")
        if mode == "ungauged" and minimum_flow_history_fraction != 0.0:
            raise ValueError("flow-history filtering is invalid for the ungauged mode.")
        if not allow_observed_future_forcing:
            raise ValueError(
                "CAMELS-H future NLDAS is observed oracle forcing. Set "
                "allow_observed_future_forcing=True only for an explicitly "
                "labelled perfect-forcing experiment."
            )

        split_start = _as_utc_hour(start, name="start")
        split_end = _as_utc_hour(end, name="end")
        if split_end < split_start:
            raise ValueError("end must not precede start.")

        selected_stations = tuple(store) if station_ids is None else tuple(station_ids)
        normalized = tuple(normalize_station_id(station) for station in selected_stations)
        if not normalized or len(normalized) != len(set(normalized)):
            raise ValueError("station_ids must be non-empty and unique.")
        absent = sorted(set(normalized).difference(store))
        if absent:
            raise KeyError(f"station_ids are absent from the station store: {absent[:10]}")

        endpoints: dict[str, np.ndarray] = {}
        for station in normalized:
            record = store[station]
            values = _candidate_endpoints(record, layout).astype(np.int64, copy=False)
            if len(values):
                keep = (
                    (record.time[values] >= split_start)
                    & (record.time[values + _FUTURE_HOURS] <= split_end)
                )
                if mode == "gauged" and minimum_flow_history_fraction > 0:
                    target_count = _prefix_count(record.target_mask)
                    flow_starts = values - layout.hourly_tokens + 1
                    counts = target_count[values + 1] - target_count[flow_starts]
                    required = math.ceil(
                        minimum_flow_history_fraction * layout.hourly_tokens
                    )
                    keep &= counts >= required
                values = values[keep]
                if stride_hours > 1 and len(values):
                    elapsed = (
                        (record.time[values] - split_start) / np.timedelta64(1, "h")
                    ).astype(np.int64)
                    values = values[np.mod(elapsed, stride_hours) == 0]
            if len(values):
                endpoints[station] = values.astype(np.int32, copy=False)
        if not endpoints:
            raise ValueError("no valid endpoints exist for the selected basins and split.")

        missing_std = [
            station
            for station in endpoints
            if not np.isfinite(store[station].basin_target_std)
            or store[station].basin_target_std < 0
        ]
        if require_basin_target_std and missing_std:
            raise KeyError(
                "the fold-local scaler has no basin target standard deviation for: "
                f"{missing_std[:10]}"
            )

        self.store = store
        self.mode = mode
        self.layout = layout
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = bool(shuffle)
        self.samples_per_epoch = samples_per_epoch
        self.drop_last = bool(drop_last)
        self.allow_observed_future_forcing = True
        self.require_basin_target_std = bool(require_basin_target_std)
        self.endpoint_indices = MappingProxyType(endpoints)
        self.station_ids = tuple(endpoints)
        self._station_positions = {
            station: position for position, station in enumerate(store)
        }
        self.available_samples = int(sum(len(values) for values in endpoints.values()))

    @property
    def epoch_samples(self) -> int:
        """Number of examples requested before optional last-batch dropping."""

        if self.samples_per_epoch is None:
            return self.available_samples
        return min(self.samples_per_epoch, self.available_samples)

    def __len__(self) -> int:
        if self.drop_last:
            return self.epoch_samples // self.batch_size
        return math.ceil(self.epoch_samples / self.batch_size)

    def __call__(self, epoch: int = 0) -> Iterator[dict[str, object]]:
        return self.iter_batches(epoch)

    def _random_references(
        self,
        count: int,
        rng: np.random.Generator,
    ) -> Iterator[tuple[str, int]]:
        """Sample endpoints basin-balanced without a cross-station pair table."""

        produced = 0
        while produced < count:
            for position in rng.permutation(len(self.station_ids)):
                station = self.station_ids[int(position)]
                available = self.endpoint_indices[station]
                endpoint = int(available[int(rng.integers(len(available)))])
                yield station, endpoint
                produced += 1
                if produced == count:
                    return

    def _ordered_references(self, count: int) -> Iterator[tuple[str, int]]:
        produced = 0
        for station in self.station_ids:
            for endpoint in self.endpoint_indices[station]:
                yield station, int(endpoint)
                produced += 1
                if produced == count:
                    return

    def iter_batches(self, epoch: int = 0) -> Iterator[dict[str, object]]:
        """Yield a fresh epoch of CPU tensors."""

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        count = self.epoch_samples
        if self.drop_last:
            count -= count % self.batch_size
        if count == 0:
            return
        if self.shuffle:
            mode_code = 0 if self.mode == "ungauged" else 1
            rng = np.random.default_rng(
                np.random.SeedSequence((self.seed, epoch, mode_code))
            )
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

    def _build_batch(self, references: Sequence[tuple[str, int]]) -> dict[str, object]:
        """Gather and aggregate one batch without retaining sample windows."""

        batch = len(references)
        layout = self.layout
        hourly = np.empty(
            (batch, layout.hourly_tokens, _N_FORCINGS), dtype=np.float32
        )
        six_hourly_raw = np.empty(
            (batch, layout.six_hourly_tokens * 6, _N_FORCINGS),
            dtype=np.float32,
        )
        daily = np.empty(
            (batch, layout.daily_tokens, _N_FORCINGS), dtype=np.float32
        )
        hourly_mask = np.empty((batch, layout.hourly_tokens), dtype=np.bool_)
        six_hourly_mask = np.empty(
            (batch, layout.six_hourly_tokens), dtype=np.bool_
        )
        daily_mask = np.empty((batch, layout.daily_tokens), dtype=np.bool_)
        future = np.empty((batch, _FUTURE_HOURS, _N_FORCINGS), dtype=np.float32)
        future_mask = np.empty((batch, _FUTURE_HOURS), dtype=np.bool_)
        static = np.empty((batch, _N_STATIC), dtype=np.float32)
        flow = np.zeros((batch, layout.hourly_tokens), dtype=np.float32)
        flow_mask = np.zeros((batch, layout.hourly_tokens), dtype=np.bool_)
        gauge_available = np.full(batch, self.mode == "gauged", dtype=np.bool_)
        target = np.empty((batch, len(_LEAD_INDICES)), dtype=np.float32)
        target_mask = np.empty((batch, len(_LEAD_INDICES)), dtype=np.bool_)
        basin_std = np.empty(batch, dtype=np.float32)
        station_index = np.empty(batch, dtype=np.int64)
        endpoint_index = np.empty(batch, dtype=np.int64)
        endpoint_time_ns = np.empty(batch, dtype=np.int64)

        for row, (station, endpoint) in enumerate(references):
            record = self.store[station]
            hourly_start = endpoint - layout.hourly_tokens + 1
            six_start = endpoint - layout.six_hourly_tokens * 6 + 1
            daily_start = endpoint - layout.daily_tokens * 24 + 1

            hourly[row] = record.forcing[hourly_start : endpoint + 1]
            hourly_mask[row] = np.isfinite(hourly[row]).all(axis=1)
            six_hourly_raw[row] = record.forcing[six_start : endpoint + 1]
            # ``HESSStationStore`` already retains a strict trailing 24-hour
            # mean at every hourly position.  Selecting the ends of the 365
            # non-overlapping blocks avoids rereading and reducing 8,760
            # hourly rows for every sampled window.  The established MFGAP-X
            # contract accumulates the two flux channels, so their block
            # means are multiplied by 24 after selection.
            daily_block_ends = np.arange(
                daily_start + 23,
                endpoint + 1,
                24,
                dtype=np.int64,
            )
            daily_values = record.forcing_24h_mean[daily_block_ends].copy()
            if len(_ACCUMULATED_POSITIONS):
                daily_values[:, _ACCUMULATED_POSITIONS] *= np.float32(24.0)
            daily[row] = daily_values
            daily_mask[row] = np.isfinite(daily_values).all(axis=1)
            future[row] = record.forcing[endpoint + 1 : endpoint + _FUTURE_HOURS + 1]
            future_mask[row] = np.isfinite(future[row]).all(axis=1)
            static[row] = record.static_attributes

            if self.mode == "gauged":
                selected_flow = record.target[hourly_start : endpoint + 1]
                selected_mask = record.target_mask[hourly_start : endpoint + 1]
                flow[row] = np.where(selected_mask, selected_flow, 0.0)
                flow_mask[row] = selected_mask

            target_positions = endpoint + _LEAD_INDICES
            target[row] = record.target[target_positions]
            target_mask[row] = record.target_mask[target_positions]
            basin_std[row] = record.basin_target_std
            station_index[row] = self._station_positions[station]
            endpoint_index[row] = endpoint
            endpoint_time_ns[row] = record.time[endpoint].astype(np.int64)

        # Every retained endpoint has complete forcing over its whole history
        # and future span.  Reducing all six-hour blocks in one NumPy call is
        # materially faster than invoking ``nanmean``/``nansum`` once per
        # sample (50,000 Python-level reductions per training epoch).
        six_blocks = six_hourly_raw.reshape(
            batch,
            layout.six_hourly_tokens,
            6,
            _N_FORCINGS,
        )
        six_hourly = six_blocks.mean(axis=2, dtype=np.float32)
        if len(_ACCUMULATED_POSITIONS):
            six_hourly[:, :, _ACCUMULATED_POSITIONS] = six_blocks[
                :, :, :, _ACCUMULATED_POSITIONS
            ].sum(axis=2, dtype=np.float32)
        six_hourly_mask[:] = np.isfinite(six_hourly).all(axis=2)

        return {
            "history_by_frequency": {
                "hourly": torch.from_numpy(hourly),
                "six_hourly": torch.from_numpy(six_hourly),
                "daily": torch.from_numpy(daily),
            },
            "history_masks": {
                "hourly": torch.from_numpy(hourly_mask),
                "six_hourly": torch.from_numpy(six_hourly_mask),
                "daily": torch.from_numpy(daily_mask),
            },
            "future_forcing": torch.from_numpy(future),
            "future_mask": torch.from_numpy(future_mask),
            "static_attributes": torch.from_numpy(static),
            "flow_history": torch.from_numpy(flow),
            "flow_mask": torch.from_numpy(flow_mask),
            "gauge_available": torch.from_numpy(gauge_available),
            "target": torch.from_numpy(target),
            "target_mask": torch.from_numpy(target_mask),
            "basin_target_std": torch.from_numpy(basin_std),
            "forcing_is_observed_oracle": torch.ones(batch, dtype=torch.bool),
            "station_index": torch.from_numpy(station_index),
            "endpoint_index": torch.from_numpy(endpoint_index),
            "endpoint_time_ns": torch.from_numpy(endpoint_time_ns),
        }


__all__ = [
    "MFGAPBatchFactory",
    "MFGAPMode",
    "OuterFoldRole",
    "outer_fold_station_ids",
]
