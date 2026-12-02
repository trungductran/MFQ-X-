"""Canonical basin cohort shared by every reporting and evaluation product.

The model checkpoints were developed from the frozen spatial-fold manifest.
For reporting, both gauged and ungauged experiments use the same basins: a
station must contain usable discharge in the training and validation blocks
and at least 365 valid hourly observations in the test block.  This is a
period-eligibility rule; it does not imply a complete, gap-free 1980--2025
record.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd


EXPECTED_ANALYSIS_COHORT_SIZE = 503
COHORT_FLAG_COLUMNS = (
    "training_eligible",
    "validation_eligible",
    "test_reportable",
)
COHORT_DEFINITION = (
    "Usable discharge in 1980-2005 and 2006-2014, plus at least 365 valid "
    "hourly discharge observations in 2015-2025."
)


def _boolean_series(values: pd.Series, *, name: str) -> pd.Series:
    """Parse a Boolean manifest column without treating ``'False'`` as true."""

    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "1": True, "false": False, "0": False}
    invalid = normalized[~normalized.isin(mapping)].dropna().unique().tolist()
    if invalid:
        raise ValueError(f"{name} contains invalid Boolean values: {invalid[:10]}")
    if normalized.isna().any():
        raise ValueError(f"{name} contains missing Boolean values")
    return normalized.map(mapping).astype(bool)


def analysis_cohort_mask(manifest: pd.DataFrame) -> pd.Series:
    """Return the common period-eligible basin mask for a fold manifest."""

    missing = sorted(set(COHORT_FLAG_COLUMNS).difference(manifest.columns))
    if missing:
        raise KeyError(f"cohort manifest is missing columns: {missing}")
    mask = pd.Series(True, index=manifest.index, dtype=bool)
    for column in COHORT_FLAG_COLUMNS:
        mask &= _boolean_series(manifest[column], name=column)
    return mask


def normalize_station_ids(values: Iterable[object]) -> pd.Series:
    """Normalize station identifiers while preserving leading zeros."""

    series = pd.Series(list(values), dtype="string").str.strip().str.zfill(8)
    if series.isna().any() or series.duplicated().any():
        raise ValueError("station IDs must be present and unique")
    return series


def analysis_station_ids(
    manifest: pd.DataFrame,
    *,
    spatial_fold: int | None = None,
    validate_size: bool = False,
) -> list[str]:
    """Return canonical cohort IDs, optionally restricted to one frozen fold."""

    if "station_id" not in manifest:
        raise KeyError("cohort manifest is missing station_id")
    normalized = manifest.copy()
    normalized["station_id"] = normalized["station_id"].astype("string").str.strip().str.zfill(8)
    keep = analysis_cohort_mask(normalized)
    if spatial_fold is not None:
        if isinstance(spatial_fold, bool) or spatial_fold not in range(10):
            raise ValueError("spatial_fold must be an integer from 0 through 9")
        if "spatial_fold" not in normalized:
            raise KeyError("cohort manifest is missing spatial_fold")
        keep &= pd.to_numeric(normalized["spatial_fold"], errors="raise").eq(spatial_fold)
    stations = normalized.loc[keep, "station_id"].tolist()
    if not stations or len(stations) != len(set(stations)):
        raise ValueError("canonical cohort station IDs must be non-empty and unique")
    if validate_size and spatial_fold is None and len(stations) != EXPECTED_ANALYSIS_COHORT_SIZE:
        raise ValueError(
            f"expected {EXPECTED_ANALYSIS_COHORT_SIZE} common-cohort basins, "
            f"observed {len(stations)}"
        )
    return stations


def load_analysis_cohort(
    results_dir: str | Path,
    *,
    validate_size: bool = True,
) -> pd.DataFrame:
    """Load the fold manifest and return the canonical reporting cohort."""

    results = Path(results_dir).expanduser().resolve()
    path = results / "step2_spatial_folds.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = pd.read_csv(path, dtype={"station_id": "string"})
    manifest["station_id"] = manifest["station_id"].str.strip().str.zfill(8)
    cohort = manifest.loc[analysis_cohort_mask(manifest)].copy()
    cohort["analysis_eligible"] = True
    cohort = cohort.sort_values("candidate_order", kind="stable").reset_index(drop=True)
    if validate_size and len(cohort) != EXPECTED_ANALYSIS_COHORT_SIZE:
        raise ValueError(
            f"expected {EXPECTED_ANALYSIS_COHORT_SIZE} common-cohort basins, "
            f"observed {len(cohort)}"
        )
    return cohort


def cohort_id_sha256(station_ids: Iterable[object]) -> str:
    """Return a stable digest for a sorted station-ID cohort."""

    normalized = sorted(str(value).strip().zfill(8) for value in station_ids)
    payload = "\n".join(normalized) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "COHORT_DEFINITION",
    "COHORT_FLAG_COLUMNS",
    "EXPECTED_ANALYSIS_COHORT_SIZE",
    "analysis_cohort_mask",
    "analysis_station_ids",
    "cohort_id_sha256",
    "load_analysis_cohort",
    "normalize_station_ids",
]
