"""Leakage-safe split and paired-comparison utilities for Step 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


TEMPORAL_SPLITS: dict[str, tuple[str, str]] = {
    "train": ("1980-01-01T00:00:00", "2005-12-31T23:00:00"),
    "validation": ("2006-01-01T00:00:00", "2014-12-31T23:00:00"),
    "test": ("2015-01-01T00:00:00", "2025-12-31T23:00:00"),
}


def assign_spatial_folds(
    basin_table: pd.DataFrame,
    *,
    station_column: str = "station_id",
    ecoregion_column: str = "agg_ecoregion_code",
    area_column: str = "drainage_area_km2",
    n_folds: int = 10,
    seed: int = 1989,
) -> pd.DataFrame:
    """Assign reproducible basin-held-out folds stratified by region and area.

    Ten folds are the project default for the observed-forcing regional LSTM.
    Passing ``n_folds`` explicitly remains supported for other experiments.
    """

    required = {station_column, ecoregion_column, area_column}
    missing = required.difference(basin_table.columns)
    if missing:
        raise KeyError(f"basin_table is missing columns: {sorted(missing)}")
    table = basin_table.loc[:, list(required)].copy()
    if table[station_column].duplicated().any():
        raise ValueError("each station must occur exactly once.")
    if len(table) < n_folds:
        raise ValueError("number of basins must be at least n_folds.")

    area = pd.to_numeric(table[area_column], errors="coerce")
    if area.isna().any() or (area <= 0).any():
        raise ValueError("drainage areas must be finite and positive.")
    area_bin = pd.qcut(np.log1p(area), q=min(5, area.nunique()), labels=False, duplicates="drop")
    region = table[ecoregion_column].fillna("unknown").astype(str)
    detailed = region + "__" + area_bin.astype(str)
    # If any area cell is rare, use region-only stratification for that entire
    # region. Mixing detailed and fallback labels could itself leave a tiny
    # fallback cell and trigger unstable folds.
    counts = detailed.value_counts()
    rare_regions = set(region[detailed.map(counts) < n_folds])
    strata = detailed.where(~region.isin(rare_regions), region)
    if (strata.value_counts() < n_folds).any():
        raise ValueError("ecoregion strata are too small for the requested number of folds.")

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.empty(len(table), dtype=np.int64)
    dummy = np.zeros(len(table))
    for fold, (_, held_out) in enumerate(splitter.split(dummy, strata)):
        folds[held_out] = fold
    result = basin_table.copy()
    result["spatial_fold"] = folds
    return result


def spatial_fold_roles(
    fold_table: pd.DataFrame,
    held_out_fold: int,
    *,
    station_column: str = "station_id",
    fold_column: str = "spatial_fold",
) -> dict[str, tuple[str, ...]]:
    """Return leakage-safe basin roles for one outer spatial-CV fold.

    The same nine-fold basin set supplies the temporal training (1980--2005)
    and validation (2006--2014) records.  The held-out basin fold contributes
    neither fitted weights nor preprocessing statistics and is used only for
    the 2015--2025 out-of-fold test.
    """

    missing = {station_column, fold_column}.difference(fold_table.columns)
    if missing:
        raise KeyError(f"fold_table is missing columns: {sorted(missing)}")
    folds = pd.to_numeric(fold_table[fold_column], errors="raise").astype(int)
    available = set(folds.unique().tolist())
    if held_out_fold not in available:
        raise ValueError(f"held_out_fold must be one of {sorted(available)}")
    stations = fold_table[station_column].astype(str).str.zfill(8)
    development = tuple(stations[folds != held_out_fold])
    held_out = tuple(stations[folds == held_out_fold])
    return {
        "train_basins": development,
        "validation_basins": development,
        "test_basins": held_out,
    }


def common_verification_mask(
    times: np.ndarray,
    split: str,
    *,
    maximum_lead_hours: int = 240,
) -> np.ndarray:
    """Common valid-time support for lead-invariant ungauged evaluation.

    A continuous observed-forcing simulation produces one prediction for each
    verification time.  Trimming both split boundaries by the maximum lead
    lets the identical prediction/observation pairs be relabelled at every
    requested lead without boundary-driven changes in sample support.
    """

    if split not in TEMPORAL_SPLITS:
        raise KeyError(f"unknown split {split!r}.")
    if maximum_lead_hours < 0:
        raise ValueError("maximum_lead_hours must be non-negative.")
    start, end = (np.datetime64(value) for value in TEMPORAL_SPLITS[split])
    delta = np.timedelta64(maximum_lead_hours, "h")
    values = np.asarray(times).astype("datetime64[ns]")
    return (values >= start + delta) & (values <= end)


def temporal_split_mask(
    times: np.ndarray,
    split: str,
    *,
    max_lead_hours: int = 240,
) -> np.ndarray:
    """Return issue times whose full forecast horizon stays inside a split."""

    if split not in TEMPORAL_SPLITS:
        raise KeyError(f"unknown split {split!r}.")
    if max_lead_hours < 0:
        raise ValueError("max_lead_hours must be non-negative.")
    start, end = (np.datetime64(value) for value in TEMPORAL_SPLITS[split])
    latest_issue = end - np.timedelta64(max_lead_hours, "h")
    values = np.asarray(times).astype("datetime64[ns]")
    return (values >= start) & (values <= latest_issue)


@dataclass(frozen=True)
class BootstrapComparison:
    """Paired basin-bootstrap result expressed as positive = MFGAP-X better."""

    metric: str
    n_basins: int
    improvement: float
    confidence_low: float
    confidence_high: float
    probability_better: float
    higher_is_better: bool

    @property
    def significant_improvement(self) -> bool:
        return self.confidence_low > 0

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["significant_improvement"] = self.significant_improvement
        return result


def paired_basin_bootstrap(
    proposed: Sequence[float],
    lstm: Sequence[float],
    *,
    metric: str,
    higher_is_better: bool,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapComparison:
    """Compare paired per-basin scores using a robust median bootstrap."""

    proposed_array = np.asarray(proposed, dtype=np.float64)
    lstm_array = np.asarray(lstm, dtype=np.float64)
    if proposed_array.shape != lstm_array.shape or proposed_array.ndim != 1:
        raise ValueError("proposed and lstm must be paired one-dimensional arrays.")
    finite = np.isfinite(proposed_array) & np.isfinite(lstm_array)
    direction = 1.0 if higher_is_better else -1.0
    improvement = direction * (proposed_array[finite] - lstm_array[finite])
    if len(improvement) < 2:
        raise ValueError("at least two paired finite basins are required.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive.")
    rng = np.random.default_rng(seed)
    # Chunking avoids allocating n_resamples x n_basins for large experiments.
    bootstrap = np.empty(n_resamples, dtype=np.float64)
    chunk_size = 1_000
    for start in range(0, n_resamples, chunk_size):
        stop = min(start + chunk_size, n_resamples)
        indices = rng.integers(0, len(improvement), size=(stop - start, len(improvement)))
        bootstrap[start:stop] = np.median(improvement[indices], axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(bootstrap, [tail, 1.0 - tail])
    return BootstrapComparison(
        metric=metric,
        n_basins=int(len(improvement)),
        improvement=float(np.median(improvement)),
        confidence_low=float(low),
        confidence_high=float(high),
        probability_better=float(np.mean(bootstrap > 0)),
        higher_is_better=higher_is_better,
    )


def primary_success_gate(comparisons: Sequence[BootstrapComparison]) -> bool:
    """Apply the legacy NSE/CRPS gate retained for backward compatibility.

    This helper is not the active Step-2 acceptance gate. The current
    exact-common-support, all-lead protocol is implemented in
    :mod:`src.step2_comparison_gate`.

    Pass four comparisons: NSE and CRPS for gauged and ungauged tests. Labels
    may include the gauge mode, but the gate intentionally depends only on the
    predeclared directions and confidence intervals.
    """

    comparisons = tuple(comparisons)
    if len(comparisons) != 4:
        raise ValueError("the primary gate requires four paired comparisons.")
    return all(item.significant_improvement for item in comparisons)
