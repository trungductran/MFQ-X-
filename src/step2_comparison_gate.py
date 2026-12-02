"""Acceptance gate for exact-common-support MFGAP-X/MF-LSTM summaries.

The validation and final evaluation runners use slightly different names for
error-metric improvements.  This module normalizes both schemas so that a
positive value always means that MFGAP-X is better than MF-LSTM.  A requested
gauge mode passes only when every metric is strictly better at every one of
the 39 prescribed forecast leads (and, when present, in every held-out fold).

By default the gate reads only an aggregate comparison summary.  Optionally,
it can also read the evaluator's per-basin common-support metrics and run a
paired-basin cluster bootstrap.  Basin IDs are resampled jointly across all
leads, and a single familywise lower band is constructed from the worst
centered fluctuation in each replicate.  The optional inference therefore
does not mistake 39 pointwise intervals for one all-lead confidence claim.

The module never loads model checkpoints, row-level predictions, forcings,
observations, or any temporal split.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .step2_model import LEAD_HOURS


GAUGE_MODES: tuple[str, ...] = ("gauged", "ungauged")
METRICS: tuple[str, ...] = ("nse", "kge", "rmse_mm_h", "mae_mm_h")


@dataclass(frozen=True)
class ImprovementColumn:
    """A source column and multiplier yielding positive-as-better margins."""

    name: str
    multiplier: float


IMPROVEMENT_COLUMNS: Mapping[str, tuple[ImprovementColumn, ...]] = {
    "nse": (ImprovementColumn("median_mfgap_minus_lstm_nse", 1.0),),
    "kge": (ImprovementColumn("median_mfgap_minus_lstm_kge", 1.0),),
    "rmse_mm_h": (
        ImprovementColumn("median_lstm_minus_mfgap_rmse_mm_h", 1.0),
        ImprovementColumn("median_mfgap_minus_lstm_rmse_mm_h", -1.0),
    ),
    "mae_mm_h": (
        ImprovementColumn("median_lstm_minus_mfgap_mae_mm_h", 1.0),
        ImprovementColumn("median_mfgap_minus_lstm_mae_mm_h", -1.0),
    ),
}

PER_BASIN_IMPROVEMENT_COLUMNS: Mapping[
    str, tuple[ImprovementColumn, ...]
] = {
    "nse": (ImprovementColumn("mfgap_minus_lstm_nse", 1.0),),
    "kge": (ImprovementColumn("mfgap_minus_lstm_kge", 1.0),),
    "rmse_mm_h": (
        ImprovementColumn("lstm_minus_mfgap_rmse_mm_h", 1.0),
        ImprovementColumn("mfgap_minus_lstm_rmse_mm_h", -1.0),
    ),
    "mae_mm_h": (
        ImprovementColumn("lstm_minus_mfgap_mae_mm_h", 1.0),
        ImprovementColumn("mfgap_minus_lstm_mae_mm_h", -1.0),
    ),
}


def _json_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return str(value)


def _fold_label(value: Any) -> int | float | str | None:
    normalized = _json_value(value)
    if isinstance(normalized, float) and normalized.is_integer():
        return int(normalized)
    return normalized


def _fold_mask(frame: pd.DataFrame, fold: Any) -> pd.Series:
    if "held_out_fold" not in frame:
        return pd.Series(True, index=frame.index, dtype=bool)
    if fold is None or pd.isna(fold):
        return frame["held_out_fold"].isna()
    return frame["held_out_fold"].eq(fold)


def _folds_for_mode(frame: pd.DataFrame) -> list[Any]:
    if frame.empty or "held_out_fold" not in frame:
        return [None]
    folds = frame["held_out_fold"].drop_duplicates().tolist()
    return sorted(
        folds,
        key=lambda value: (
            value is not None and not pd.isna(value),
            str(_fold_label(value)),
        ),
    )


def _requested_group_keys(
    frame: pd.DataFrame,
    gauge_modes: Sequence[str],
) -> set[tuple[str, str]]:
    """Return stable mode/fold identifiers, including absent-mode sentinels."""

    keys: set[tuple[str, str]] = set()
    normalized_modes = frame["gauge_mode"].astype("string").str.strip()
    for mode in gauge_modes:
        mode_frame = frame.loc[normalized_modes.eq(mode)]
        for fold in _folds_for_mode(mode_frame):
            keys.add((mode, str(_fold_label(fold))))
    return keys


def _normalized_improvement(
    frame: pd.DataFrame,
    metric: str,
) -> tuple[pd.Series, list[str]]:
    candidates = [
        candidate
        for candidate in IMPROVEMENT_COLUMNS[metric]
        if candidate.name in frame
    ]
    if not candidates:
        expected = [candidate.name for candidate in IMPROVEMENT_COLUMNS[metric]]
        raise KeyError(
            f"comparison summary has no supported {metric} improvement column; "
            f"expected one of {expected}"
        )

    normalized: list[tuple[str, pd.Series]] = []
    for candidate in candidates:
        values = pd.to_numeric(frame[candidate.name], errors="coerce")
        normalized.append((candidate.name, values * candidate.multiplier))
    reference_name, reference = normalized[0]
    for other_name, other in normalized[1:]:
        both = reference.notna() & other.notna()
        if both.any() and not np.allclose(
            reference.loc[both], other.loc[both], rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                f"normalized improvement columns disagree: {reference_name} and "
                f"{other_name}"
            )
        reference = reference.combine_first(other)
    return reference.astype(float), [name for name, _ in normalized]


def _normalized_per_basin_improvement(
    frame: pd.DataFrame,
    metric: str,
) -> tuple[pd.Series, list[str]]:
    """Normalize either evaluator's per-basin convention to positive-as-better."""

    candidates = [
        candidate
        for candidate in PER_BASIN_IMPROVEMENT_COLUMNS[metric]
        if candidate.name in frame
    ]
    if not candidates:
        expected = [
            candidate.name for candidate in PER_BASIN_IMPROVEMENT_COLUMNS[metric]
        ]
        raise KeyError(
            f"per-basin metrics have no supported {metric} improvement column; "
            f"expected one of {expected}"
        )

    normalized: list[tuple[str, pd.Series]] = []
    for candidate in candidates:
        values = pd.to_numeric(frame[candidate.name], errors="coerce")
        normalized.append((candidate.name, values * candidate.multiplier))
    reference_name, reference = normalized[0]
    for other_name, other in normalized[1:]:
        both = reference.notna() & other.notna()
        if both.any() and not np.allclose(
            reference.loc[both], other.loc[both], rtol=1e-9, atol=1e-12
        ):
            raise ValueError(
                "normalized per-basin improvement columns disagree: "
                f"{reference_name} and {other_name}"
            )
        reference = reference.combine_first(other)
    return reference.astype(float), [name for name, _ in normalized]


def _support_column(frame: pd.DataFrame) -> str:
    for column in ("n_common", "n_observations"):
        if column in frame:
            return column
    raise KeyError(
        "comparison summary requires n_common (validation) or n_observations "
        "(test) to verify non-empty exact-common support"
    )


def _per_basin_support_column(frame: pd.DataFrame) -> str:
    for column in ("n_common", "n", "n_observations"):
        if column in frame:
            return column
    raise KeyError(
        "per-basin metrics require n_common (validation) or n (test) to "
        "verify non-empty exact-common support"
    )


def _boolean_values(values: pd.Series, *, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "1": True, "false": False, "0": False}
    invalid = normalized[~normalized.isin(mapping)].dropna().unique().tolist()
    if invalid:
        raise ValueError(f"{name} contains invalid Boolean values: {invalid[:10]}")
    return normalized.map(mapping).fillna(False).astype(bool)


def _group_seed(
    seed: int,
    gauge_mode: str,
    held_out_fold: Any,
    metric: str,
) -> int:
    label = f"{seed}|{gauge_mode}|{_fold_label(held_out_fold)}|{metric}"
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def _simultaneous_median_lower_band(
    matrix: np.ndarray,
    *,
    replicates: int,
    confidence: float,
    seed: int,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return medians and an unstudentized familywise one-sided lower band.

    Each bootstrap draw samples rows (basins) once, retaining that exact draw
    for every lead.  If ``d[b, l] = median_b[l] - observed_median[l]``, the
    alpha quantile of ``min_l d[b, l]`` is added to every observed margin.
    This controls the whole lead family in one operation.  The quantile is
    capped at zero so sampling discreteness can never raise a lower bound
    above its point estimate.
    """

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("bootstrap matrix requires at least two basins and one lead.")
    if not np.isfinite(values).all():
        raise ValueError("bootstrap matrix must be finite and complete.")
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive.")
    if not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap confidence must lie strictly between 0 and 1.")
    if chunk_size <= 0:
        raise ValueError("bootstrap chunk_size must be positive.")

    observed = np.median(values, axis=0)
    minimum_centered = np.empty(replicates, dtype=np.float64)
    generator = np.random.default_rng(seed)
    n_basins = values.shape[0]
    for start in range(0, replicates, chunk_size):
        stop = min(start + chunk_size, replicates)
        indices = generator.integers(
            0, n_basins, size=(stop - start, n_basins), endpoint=False
        )
        bootstrap_medians = np.median(values[indices, :], axis=1)
        minimum_centered[start:stop] = np.min(
            bootstrap_medians - observed[None, :], axis=1
        )
    alpha = 1.0 - confidence
    centered_quantile = float(
        np.quantile(minimum_centered, alpha, method="lower")
    )
    centered_quantile = min(0.0, centered_quantile)
    return observed, observed + centered_quantile, centered_quantile


def _failure(
    *,
    gauge_mode: str,
    metric: str,
    held_out_fold: Any,
    lead_hours: int,
    reason: str,
    improvement: float | None = None,
    minimum_improvement: float,
) -> dict[str, Any]:
    return {
        "gauge_mode": gauge_mode,
        "metric": metric,
        "held_out_fold": _fold_label(held_out_fold),
        "lead_hours": int(lead_hours),
        "reason": reason,
        "normalized_improvement": improvement,
        "required_strictly_greater_than": float(minimum_improvement),
    }


def evaluate_comparison_gate(
    summary: pd.DataFrame,
    *,
    gauge_modes: Sequence[str] = GAUGE_MODES,
    metrics: Sequence[str] = METRICS,
    expected_leads: Sequence[int] = LEAD_HOURS,
    minimum_improvement: float = 0.0,
    source_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate strict all-lead superiority from a comparison summary.

    The returned table has one row per requested gauge mode and metric.  The
    JSON-ready dictionary additionally contains every failed cell.  Strict
    superiority is intentional: a tie at ``minimum_improvement`` fails.
    """

    required = {"gauge_mode", "lead_hours", "n_basins"}
    missing = required.difference(summary.columns)
    if missing:
        raise KeyError(f"comparison summary is missing columns: {sorted(missing)}")
    requested_modes = tuple(dict.fromkeys(str(mode) for mode in gauge_modes))
    requested_metrics = tuple(dict.fromkeys(str(metric) for metric in metrics))
    invalid_modes = sorted(set(requested_modes).difference(GAUGE_MODES))
    if invalid_modes:
        raise ValueError(f"unsupported gauge modes: {invalid_modes}")
    invalid_metrics = sorted(set(requested_metrics).difference(METRICS))
    if invalid_metrics:
        raise ValueError(f"unsupported metrics: {invalid_metrics}")
    if not requested_modes or not requested_metrics:
        raise ValueError("at least one gauge mode and metric must be requested.")
    if not math.isfinite(minimum_improvement):
        raise ValueError("minimum_improvement must be finite.")

    leads = tuple(int(lead) for lead in expected_leads)
    if not leads or len(set(leads)) != len(leads):
        raise ValueError("expected_leads must be non-empty and unique.")
    if any(lead <= 0 for lead in leads):
        raise ValueError("expected_leads must contain positive hours.")

    frame = summary.copy()
    frame["gauge_mode"] = frame["gauge_mode"].astype("string").str.strip()
    present_modes = set(frame["gauge_mode"].dropna().astype(str))
    unknown_modes = sorted(present_modes.difference(GAUGE_MODES))
    if unknown_modes:
        raise ValueError(f"comparison summary contains unknown gauge modes: {unknown_modes}")
    numeric_leads = pd.to_numeric(frame["lead_hours"], errors="coerce")
    noninteger = numeric_leads.notna() & numeric_leads.mod(1).ne(0)
    if numeric_leads.isna().any() or noninteger.any():
        raise ValueError("lead_hours must contain finite integer values.")
    frame["lead_hours"] = numeric_leads.astype(int)
    support_column = _support_column(frame)
    frame["_support"] = pd.to_numeric(frame[support_column], errors="coerce")
    frame["_n_basins"] = pd.to_numeric(frame["n_basins"], errors="coerce")

    normalized_columns: dict[str, list[str]] = {}
    for metric in requested_metrics:
        frame[f"_improvement_{metric}"], columns = _normalized_improvement(
            frame, metric
        )
        normalized_columns[metric] = columns

    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    expected_set = set(leads)
    for gauge_mode in requested_modes:
        mode_frame = frame.loc[frame["gauge_mode"].eq(gauge_mode)]
        folds = _folds_for_mode(mode_frame)
        for metric in requested_metrics:
            cell_outcomes: dict[tuple[str, int], bool] = {}
            improvements: list[tuple[float, int, Any]] = []
            failure_counts = {
                "missing": 0,
                "duplicate": 0,
                "invalid": 0,
                "not_superior": 0,
            }
            unexpected = 0
            for fold in folds:
                fold_frame = mode_frame.loc[_fold_mask(mode_frame, fold)]
                extras = sorted(set(fold_frame["lead_hours"]).difference(expected_set))
                unexpected += len(extras)
                for lead in extras:
                    failures.append(
                        _failure(
                            gauge_mode=gauge_mode,
                            metric=metric,
                            held_out_fold=fold,
                            lead_hours=lead,
                            reason="unexpected_lead",
                            minimum_improvement=minimum_improvement,
                        )
                    )
                for lead in leads:
                    key = (str(_fold_label(fold)), lead)
                    rows = fold_frame.loc[fold_frame["lead_hours"].eq(lead)]
                    if rows.empty:
                        failure_counts["missing"] += 1
                        cell_outcomes[key] = False
                        failures.append(
                            _failure(
                                gauge_mode=gauge_mode,
                                metric=metric,
                                held_out_fold=fold,
                                lead_hours=lead,
                                reason="missing_lead",
                                minimum_improvement=minimum_improvement,
                            )
                        )
                        continue
                    if len(rows) != 1:
                        failure_counts["duplicate"] += 1
                        cell_outcomes[key] = False
                        failures.append(
                            _failure(
                                gauge_mode=gauge_mode,
                                metric=metric,
                                held_out_fold=fold,
                                lead_hours=lead,
                                reason="duplicate_lead",
                                minimum_improvement=minimum_improvement,
                            )
                        )
                        continue
                    row = rows.iloc[0]
                    improvement = float(row[f"_improvement_{metric}"])
                    valid_support = (
                        math.isfinite(float(row["_support"]))
                        and float(row["_support"]) > 0
                        and math.isfinite(float(row["_n_basins"]))
                        and float(row["_n_basins"]) > 0
                    )
                    if not math.isfinite(improvement) or not valid_support:
                        failure_counts["invalid"] += 1
                        cell_outcomes[key] = False
                        failures.append(
                            _failure(
                                gauge_mode=gauge_mode,
                                metric=metric,
                                held_out_fold=fold,
                                lead_hours=lead,
                                reason=(
                                    "non_finite_improvement"
                                    if not math.isfinite(improvement)
                                    else "non_positive_support"
                                ),
                                minimum_improvement=minimum_improvement,
                            )
                        )
                        continue
                    improvements.append((improvement, lead, fold))
                    passed = improvement > minimum_improvement
                    cell_outcomes[key] = passed
                    if not passed:
                        failure_counts["not_superior"] += 1
                        failures.append(
                            _failure(
                                gauge_mode=gauge_mode,
                                metric=metric,
                                held_out_fold=fold,
                                lead_hours=lead,
                                reason="not_strictly_superior",
                                improvement=improvement,
                                minimum_improvement=minimum_improvement,
                            )
                        )

            expected_cells = len(folds) * len(leads)
            passed_cells = sum(cell_outcomes.values())
            failed_cells = expected_cells - passed_cells
            leads_passing_all = sum(
                all(
                    cell_outcomes.get((str(_fold_label(fold)), lead), False)
                    for fold in folds
                )
                for lead in leads
            )
            worst = min(improvements, default=None, key=lambda item: item[0])
            worst_improvement = None if worst is None else float(worst[0])
            worst_deficit = (
                None
                if worst_improvement is None
                else max(0.0, minimum_improvement - worst_improvement)
            )
            passed = failed_cells == 0 and unexpected == 0
            results.append(
                {
                    "gauge_mode": gauge_mode,
                    "metric": metric,
                    "status": "pass" if passed else "fail",
                    "n_evaluation_groups": len(folds),
                    "n_expected_leads_per_group": len(leads),
                    "n_expected_cells": expected_cells,
                    "n_passed_cells": passed_cells,
                    "n_failed_cells": failed_cells,
                    "n_missing_cells": failure_counts["missing"],
                    "n_duplicate_cells": failure_counts["duplicate"],
                    "n_invalid_cells": failure_counts["invalid"],
                    "n_not_superior_cells": failure_counts["not_superior"],
                    "n_unexpected_leads": unexpected,
                    "n_leads_passing_all_groups": leads_passing_all,
                    "n_leads_failed_any_group": len(leads) - leads_passing_all,
                    "minimum_required_improvement": minimum_improvement,
                    "worst_normalized_improvement": worst_improvement,
                    "worst_deficit": worst_deficit,
                    "worst_lead_hours": None if worst is None else int(worst[1]),
                    "worst_held_out_fold": (
                        None if worst is None else _fold_label(worst[2])
                    ),
                }
            )

    report = pd.DataFrame(results)
    overall_passed = bool(report["status"].eq("pass").all())
    split_values: list[str] = []
    if "split" in frame:
        split_values = sorted(frame["split"].dropna().astype(str).unique().tolist())
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_csv": None if source_csv is None else str(source_csv),
        "source_split_labels": split_values,
        "overall_status": "pass" if overall_passed else "fail",
        "criterion": (
            "Every normalized paired median improvement must be strictly greater "
            "than minimum_improvement at every expected lead and evaluation group."
        ),
        "tie_policy": "fail",
        "minimum_improvement": float(minimum_improvement),
        "expected_lead_hours": list(leads),
        "requested_gauge_modes": list(requested_modes),
        "requested_metrics": list(requested_metrics),
        "support_column": support_column,
        "normalized_source_columns": normalized_columns,
        "summary": [
            {key: _json_value(value) for key, value in record.items()}
            for record in report.to_dict(orient="records")
        ],
        "failures": failures,
    }
    return report, payload


def evaluate_paired_basin_bootstrap(
    per_basin: pd.DataFrame,
    *,
    gauge_modes: Sequence[str] = GAUGE_MODES,
    metrics: Sequence[str] = METRICS,
    expected_leads: Sequence[int] = LEAD_HOURS,
    minimum_improvement: float = 0.0,
    replicates: int = 2_000,
    confidence: float = 0.95,
    seed: int = 110,
    source_csv: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run a joint-lead paired-basin bootstrap for every mode/fold/metric.

    The resampling unit is one basin.  Only basins with finite, positive-
    support paired improvements at every expected lead enter a group-specific
    bootstrap.  This complete-panel rule makes each replicate use the same
    basin draw for all leads and is reported explicitly in the output.
    """

    required = {"gauge_mode", "station_id", "lead_hours"}
    missing = required.difference(per_basin.columns)
    if missing:
        raise KeyError(f"per-basin metrics are missing columns: {sorted(missing)}")
    requested_modes = tuple(dict.fromkeys(str(mode) for mode in gauge_modes))
    requested_metrics = tuple(dict.fromkeys(str(metric) for metric in metrics))
    invalid_modes = sorted(set(requested_modes).difference(GAUGE_MODES))
    invalid_metrics = sorted(set(requested_metrics).difference(METRICS))
    if invalid_modes:
        raise ValueError(f"unsupported gauge modes: {invalid_modes}")
    if invalid_metrics:
        raise ValueError(f"unsupported metrics: {invalid_metrics}")
    if not requested_modes or not requested_metrics:
        raise ValueError("at least one gauge mode and metric must be requested.")
    if isinstance(replicates, bool) or not isinstance(replicates, int):
        raise TypeError("bootstrap replicates must be an integer.")
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("bootstrap seed must be a non-negative integer.")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("bootstrap confidence must lie strictly between 0 and 1.")
    if not math.isfinite(minimum_improvement):
        raise ValueError("minimum_improvement must be finite.")

    leads = tuple(int(lead) for lead in expected_leads)
    if not leads or len(leads) != len(set(leads)) or any(lead <= 0 for lead in leads):
        raise ValueError("expected_leads must contain unique positive hours.")
    expected_set = set(leads)

    frame = per_basin.copy()
    frame["gauge_mode"] = frame["gauge_mode"].astype("string").str.strip()
    present_modes = set(frame["gauge_mode"].dropna().astype(str))
    unknown_modes = sorted(present_modes.difference(GAUGE_MODES))
    if unknown_modes:
        raise ValueError(f"per-basin metrics contain unknown gauge modes: {unknown_modes}")
    frame["station_id"] = frame["station_id"].astype("string").str.strip().str.zfill(8)
    if frame["station_id"].isna().any() or frame["station_id"].eq("").any():
        raise ValueError("per-basin station_id values must be present.")
    numeric_leads = pd.to_numeric(frame["lead_hours"], errors="coerce")
    noninteger = numeric_leads.notna() & numeric_leads.mod(1).ne(0)
    if numeric_leads.isna().any() or noninteger.any():
        raise ValueError("per-basin lead_hours must contain finite integers.")
    frame["lead_hours"] = numeric_leads.astype(int)
    support_column = _per_basin_support_column(frame)
    frame["_support"] = pd.to_numeric(frame[support_column], errors="coerce")
    frame["_reportable"] = (
        _boolean_values(frame["metric_reportable"], name="metric_reportable")
        if "metric_reportable" in frame
        else True
    )

    normalized_columns: dict[str, list[str]] = {}
    for metric in requested_metrics:
        frame[f"_improvement_{metric}"], columns = (
            _normalized_per_basin_improvement(frame, metric)
        )
        normalized_columns[metric] = columns

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for gauge_mode in requested_modes:
        mode_frame = frame.loc[frame["gauge_mode"].eq(gauge_mode)]
        folds = _folds_for_mode(mode_frame)
        for fold in folds:
            group = mode_frame.loc[_fold_mask(mode_frame, fold)].copy()
            present_leads = set(group["lead_hours"])
            missing_leads = sorted(expected_set.difference(present_leads))
            unexpected_leads = sorted(present_leads.difference(expected_set))
            duplicate_count = int(
                group.duplicated(["station_id", "lead_hours"], keep=False).sum()
            )
            total_basins = int(group["station_id"].nunique())
            for metric in requested_metrics:
                reasons: list[str] = []
                if group.empty:
                    reasons.append("missing_gauge_mode_or_fold")
                if missing_leads:
                    reasons.append("missing_expected_leads")
                if unexpected_leads:
                    reasons.append("unexpected_leads")
                if duplicate_count:
                    reasons.append("duplicate_station_lead_rows")

                complete_basins = 0
                observed: np.ndarray | None = None
                lower: np.ndarray | None = None
                centered_quantile: float | None = None
                derived_seed = _group_seed(seed, gauge_mode, fold, metric)
                if not duplicate_count and not group.empty:
                    valid = (
                        group["_reportable"].astype(bool)
                        & np.isfinite(group["_support"].to_numpy(dtype=float))
                        & group["_support"].gt(0)
                        & np.isfinite(
                            group[f"_improvement_{metric}"].to_numpy(dtype=float)
                        )
                    )
                    usable = group.loc[
                        valid & group["lead_hours"].isin(leads),
                        ["station_id", "lead_hours", f"_improvement_{metric}"],
                    ]
                    wide = usable.pivot(
                        index="station_id",
                        columns="lead_hours",
                        values=f"_improvement_{metric}",
                    ).reindex(columns=leads)
                    complete = wide.dropna(axis=0, how="any")
                    complete_basins = int(len(complete))
                    if complete_basins >= 2 and not missing_leads:
                        observed, lower, centered_quantile = (
                            _simultaneous_median_lower_band(
                                complete.to_numpy(dtype=np.float64),
                                replicates=replicates,
                                confidence=confidence,
                                seed=derived_seed,
                            )
                        )
                    else:
                        reasons.append("fewer_than_two_complete_basins")

                if lower is None:
                    n_leads_pass = 0
                    worst_observed = None
                    worst_observed_lead = None
                    worst_lower = None
                    worst_lower_lead = None
                    worst_deficit = None
                else:
                    n_leads_pass = int(np.sum(lower > minimum_improvement))
                    observed_index = int(np.argmin(observed))
                    lower_index = int(np.argmin(lower))
                    worst_observed = float(observed[observed_index])
                    worst_observed_lead = int(leads[observed_index])
                    worst_lower = float(lower[lower_index])
                    worst_lower_lead = int(leads[lower_index])
                    worst_deficit = max(0.0, minimum_improvement - worst_lower)
                    if n_leads_pass != len(leads):
                        reasons.append("simultaneous_lower_bound_not_superior")

                passed = not reasons and n_leads_pass == len(leads)
                record = {
                    "gauge_mode": gauge_mode,
                    "held_out_fold": _fold_label(fold),
                    "metric": metric,
                    "status": "pass" if passed else "fail",
                    "failure_reasons": ";".join(dict.fromkeys(reasons)),
                    "n_total_basins": total_basins,
                    "n_complete_basins": complete_basins,
                    "n_excluded_basins": total_basins - complete_basins,
                    "n_expected_leads": len(leads),
                    "n_missing_leads": len(missing_leads),
                    "n_unexpected_leads": len(unexpected_leads),
                    "n_duplicate_rows": duplicate_count,
                    "n_leads_with_lower_bound_above_threshold": n_leads_pass,
                    "replicates": replicates,
                    "confidence": confidence,
                    "seed": seed,
                    "derived_group_seed": derived_seed,
                    "minimum_required_improvement": minimum_improvement,
                    "minimum_observed_median_improvement": worst_observed,
                    "minimum_observed_lead_hours": worst_observed_lead,
                    "minimum_simultaneous_lower_bound": worst_lower,
                    "minimum_lower_bound_lead_hours": worst_lower_lead,
                    "worst_simultaneous_deficit": worst_deficit,
                    "minimum_centered_bootstrap_quantile": centered_quantile,
                }
                rows.append(record)
                if not passed:
                    failures.append(
                        {
                            key: _json_value(value)
                            for key, value in record.items()
                            if key
                            in {
                                "gauge_mode",
                                "held_out_fold",
                                "metric",
                                "failure_reasons",
                                "n_complete_basins",
                                "minimum_simultaneous_lower_bound",
                                "minimum_lower_bound_lead_hours",
                                "worst_simultaneous_deficit",
                            }
                        }
                    )

    report = pd.DataFrame(rows)
    overall_passed = bool(report["status"].eq("pass").all())
    payload: dict[str, Any] = {
        "enabled": True,
        "method": "paired-basin joint-lead unstudentized simultaneous bootstrap",
        "resampling_unit": "basin",
        "joint_resampling": "one basin draw is reused across every expected lead",
        "simultaneous_band": (
            "observed median plus the alpha quantile of each replicate's "
            "minimum lead-wise centered median"
        ),
        "complete_panel_policy": (
            "a basin must have finite positive-support paired improvements at "
            "every expected lead within its gauge-mode/fold group"
        ),
        "source_csv": None if source_csv is None else str(source_csv),
        "overall_status": "pass" if overall_passed else "fail",
        "replicates": replicates,
        "confidence": confidence,
        "alpha": 1.0 - confidence,
        "seed": seed,
        "minimum_improvement": minimum_improvement,
        "expected_lead_hours": list(leads),
        "requested_gauge_modes": list(requested_modes),
        "requested_metrics": list(requested_metrics),
        "support_column": support_column,
        "normalized_source_columns": normalized_columns,
        "groups": [
            {key: _json_value(value) for key, value in record.items()}
            for record in report.to_dict(orient="records")
        ],
        "failures": failures,
    }
    return report, payload


def _merge_bootstrap_report(
    point_report: pd.DataFrame,
    bootstrap_report: pd.DataFrame,
) -> pd.DataFrame:
    """Attach groupwise simultaneous results to the concise point report."""

    aggregate_rows: list[dict[str, Any]] = []
    for (mode, metric), group in bootstrap_report.groupby(
        ["gauge_mode", "metric"], sort=False, observed=True
    ):
        finite_lower = group.loc[
            np.isfinite(
                pd.to_numeric(
                    group["minimum_simultaneous_lower_bound"], errors="coerce"
                )
            )
        ]
        worst = (
            None
            if finite_lower.empty
            else finite_lower.sort_values(
                "minimum_simultaneous_lower_bound", kind="stable"
            ).iloc[0]
        )
        aggregate_rows.append(
            {
                "gauge_mode": mode,
                "metric": metric,
                "bootstrap_status": (
                    "pass" if group["status"].eq("pass").all() else "fail"
                ),
                "n_bootstrap_groups": len(group),
                "n_bootstrap_groups_passed": int(group["status"].eq("pass").sum()),
                "minimum_complete_basins": int(group["n_complete_basins"].min()),
                "maximum_excluded_basins": int(group["n_excluded_basins"].max()),
                "minimum_simultaneous_lower_bound": (
                    None
                    if worst is None
                    else float(worst["minimum_simultaneous_lower_bound"])
                ),
                "worst_bootstrap_deficit": (
                    None
                    if worst is None
                    else float(worst["worst_simultaneous_deficit"])
                ),
                "worst_bootstrap_lead_hours": (
                    None
                    if worst is None
                    else int(worst["minimum_lower_bound_lead_hours"])
                ),
                "worst_bootstrap_held_out_fold": (
                    None if worst is None else _fold_label(worst["held_out_fold"])
                ),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows)
    merged = point_report.rename(columns={"status": "point_estimate_status"}).merge(
        aggregate,
        on=["gauge_mode", "metric"],
        how="left",
        validate="one_to_one",
    )
    merged.insert(
        2,
        "status",
        np.where(
            merged["point_estimate_status"].eq("pass")
            & merged["bootstrap_status"].eq("pass"),
            "pass",
            "fail",
        ),
    )
    return merged


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_comparison_gate(
    report: pd.DataFrame,
    payload: Mapping[str, Any],
    *,
    csv_path: str | Path,
    json_path: str | Path,
) -> None:
    """Atomically write the concise CSV and detailed machine-readable JSON."""

    csv_target = Path(csv_path)
    json_target = Path(json_path)
    _atomic_text(csv_target, report.to_csv(index=False))
    _atomic_text(json_target, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run_comparison_gate(
    summary_csv: str | Path,
    *,
    output_csv: str | Path,
    output_json: str | Path,
    per_basin_csv: str | Path | None = None,
    gauge_modes: Sequence[str] = GAUGE_MODES,
    metrics: Sequence[str] = METRICS,
    minimum_improvement: float = 0.0,
    bootstrap_replicates: int = 2_000,
    bootstrap_confidence: float = 0.95,
    bootstrap_seed: int = 110,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate point estimates and an optional simultaneous basin bootstrap."""

    source = Path(summary_csv)
    summary = pd.read_csv(source)
    report, payload = evaluate_comparison_gate(
        summary,
        gauge_modes=gauge_modes,
        metrics=metrics,
        minimum_improvement=minimum_improvement,
        source_csv=source,
    )
    if per_basin_csv is not None:
        per_basin_source = Path(per_basin_csv)
        per_basin = pd.read_csv(per_basin_source, dtype={"station_id": "string"})
        summary_groups = _requested_group_keys(summary, gauge_modes)
        per_basin_groups = _requested_group_keys(per_basin, gauge_modes)
        if summary_groups != per_basin_groups:
            raise ValueError(
                "summary and per-basin CSVs contain different gauge-mode/fold "
                f"groups: summary={sorted(summary_groups)}, "
                f"per_basin={sorted(per_basin_groups)}"
            )
        bootstrap_report, bootstrap_payload = evaluate_paired_basin_bootstrap(
            per_basin,
            gauge_modes=gauge_modes,
            metrics=metrics,
            minimum_improvement=minimum_improvement,
            replicates=bootstrap_replicates,
            confidence=bootstrap_confidence,
            seed=bootstrap_seed,
            source_csv=per_basin_source,
        )
        point_status = payload["overall_status"]
        report = _merge_bootstrap_report(report, bootstrap_report)
        overall_passed = bool(report["status"].eq("pass").all())
        payload["schema_version"] = 2
        payload["point_estimate_overall_status"] = point_status
        payload["bootstrap"] = bootstrap_payload
        payload["overall_status"] = "pass" if overall_passed else "fail"
        payload["criterion"] = (
            f"{payload['criterion']} When per-basin metrics are supplied, every "
            "familywise simultaneous lower bound must also be strictly greater "
            "than minimum_improvement."
        )
        payload["summary"] = [
            {key: _json_value(value) for key, value in record.items()}
            for record in report.to_dict(orient="records")
        ]
    write_comparison_gate(
        report,
        payload,
        csv_path=output_csv,
        json_path=output_json,
    )
    return report, payload


def _parse_csv_list(values: Iterable[str]) -> tuple[str, ...]:
    parsed: list[str] = []
    for value in values:
        parsed.extend(part.strip() for part in value.split(",") if part.strip())
    return tuple(dict.fromkeys(parsed))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--per-basin-csv",
        type=Path,
        default=None,
        help=(
            "Optional exact-common-support per-basin metrics CSV. Supplying it "
            "adds a joint-lead paired-basin simultaneous bootstrap to the gate."
        ),
    )
    parser.add_argument(
        "--gauge-mode",
        action="append",
        choices=GAUGE_MODES,
        dest="gauge_modes",
        help="Mode to require; repeat as needed. Defaults to both modes.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(METRICS),
        help="Metrics to require (space- or comma-separated).",
    )
    parser.add_argument(
        "--minimum-improvement",
        type=float,
        default=0.0,
        help="Strict lower bound on every positive-as-better paired median margin.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=2_000,
        help="Basin bootstrap replicates when --per-basin-csv is supplied.",
    )
    parser.add_argument(
        "--bootstrap-confidence",
        type=float,
        default=0.95,
        help="One-sided familywise confidence level (default: 0.95).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=110,
        help="Deterministic base seed for basin resampling.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    gauge_modes = GAUGE_MODES if args.gauge_modes is None else tuple(args.gauge_modes)
    metrics = _parse_csv_list(args.metrics)
    report, payload = run_comparison_gate(
        args.summary_csv,
        output_csv=args.output_csv,
        output_json=args.output_json,
        per_basin_csv=args.per_basin_csv,
        gauge_modes=gauge_modes,
        metrics=metrics,
        minimum_improvement=args.minimum_improvement,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_confidence=args.bootstrap_confidence,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(report.to_string(index=False), flush=True)
    return 0 if payload["overall_status"] == "pass" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "GAUGE_MODES",
    "IMPROVEMENT_COLUMNS",
    "METRICS",
    "PER_BASIN_IMPROVEMENT_COLUMNS",
    "evaluate_comparison_gate",
    "evaluate_paired_basin_bootstrap",
    "run_comparison_gate",
    "write_comparison_gate",
]
