"""Publication figures 8--11 for uncertainty, flood frequency, and mechanism.

The functions in this module are intentionally independent from the earlier
Step 3 figure suite so each corresponding notebook can be edited and rerun in
isolation.  No synthetic scores are used:

* Figure 8 reads the frozen, calibrated test-period probabilistic summaries.
* Figure 9 derives annual maxima and GEV return levels from observed CAMELS-H
  discharge only.  Discrete daily forecast issue times are not misrepresented
  as a continuous annual-maximum series.
* Figure 10 reruns the ten held-out ungauged checkpoints and ablates one
  standardized basin attribute at a time (zero is the fold-development mean).
* Figure 11 reruns the same checkpoints and computes exact grouped Shapley
  values for six non-overlapping historical-forcing lag windows.

The interpretability diagnostics explain this trained model on a reproducible
test subset; they are predictive attributions, not causal effects.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import genextreme
import torch
from torch import Tensor
import xarray as xr

from .paths import CAMELSH_ROOT

from .analysis_cohort import (
    EXPECTED_ANALYSIS_COHORT_SIZE,
    cohort_id_sha256,
    load_analysis_cohort,
)
from .figure_style import (
    COLORS,
    DIVERGING_CMAP,
    ECOREGION_COLORS,
    ECOREGION_LABELS,
    ECOREGION_ORDER,
    MODE_COLORS,
    WARM_CMAP,
    apply_reference_style,
    clean_axis,
    lead_background,
    panel_title,
)
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_data import (
    DIRECT_LEAD_HOURS,
    HESS_STATIC_ATTRIBUTES,
    HESS_TEMPORAL_SPLITS,
    load_camels_v2_attributes,
)
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_evaluate_run import (
    _checkpoint_directory,
    _load_checkpoint_model,
    _load_manifest,
    _test_station_ids,
)
from .step2_mfgap_training import prepare_mfgap_inputs
from .step3_model_comparison_figures import validate_frozen_test_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "Results"
DEFAULT_OUTPUT = RESULTS / "figures" / "step3_main"
DEFAULT_CACHE = RESULTS / "step3_cache"
DEFAULT_CAMELSH = CAMELSH_ROOT
DEFAULT_CHECKPOINTS = RESULTS / "step2_mfgap_checkpoints"
DIAGNOSTIC_ISSUE_STRIDE_HOURS = 24

MFQ_COLOR = COLORS["terracotta"]
GAUGED_COLOR = MODE_COLORS["gauged"]
UNGAUGED_COLOR = MODE_COLORS["ungauged"]
INK = COLORS["ink"]

ECOREGION_PLOT_COLORS = {
    **ECOREGION_COLORS,
    **{
        ECOREGION_LABELS[code]: ECOREGION_COLORS[code]
        for code in ECOREGION_ORDER
    },
}

LAG_WINDOWS: tuple[tuple[int, int, str], ...] = (
    (0, 24, "0-24 h"),
    (24, 72, "1-3 d"),
    (72, 168, "3-7 d"),
    (168, 720, "7-30 d"),
    (720, 2160, "1-3 mo"),
    (2160, 8760, "3-12 mo"),
)

ATTRIBUTE_LABELS: Mapping[str, str] = {
    "elev_mean": "Mean elevation",
    "slope_mean": "Mean slope",
    "area_gages2": "Drainage area",
    "frac_forest": "Forest fraction",
    "lai_max": "Maximum leaf-area index",
    "lai_diff": "Leaf-area index range",
    "gvf_max": "Maximum green-vegetation fraction",
    "gvf_diff": "Green-vegetation fraction range",
    "soil_depth_pelletier": "Depth to bedrock",
    "soil_depth_statsgo": "Soil depth",
    "soil_porosity": "Soil porosity",
    "soil_conductivity": "Hydraulic conductivity",
    "max_water_content": "Maximum soil-water content",
    "sand_frac": "Sand fraction",
    "silt_frac": "Silt fraction",
    "clay_frac": "Clay fraction",
    "carbonate_rocks_frac": "Carbonate-rock fraction",
    "geol_permeability": "Geologic permeability",
    "p_mean": "Mean precipitation",
    "pet_mean": "Mean potential evapotranspiration",
    "aridity": "Aridity index",
    "frac_snow": "Snow fraction",
    "high_prec_freq": "High-precipitation frequency",
    "high_prec_dur": "High-precipitation duration",
    "low_prec_freq": "Dry-day frequency",
    "low_prec_dur": "Dry-spell duration",
    "p_seasonality": "Precipitation seasonality",
    "glim_1st_class_frac": "Dominant geology fraction",
    "glim_2nd_class_frac": "Secondary geology fraction",
    "water_frac": "Water-layer fraction",
    "organic_frac": "Organic-layer fraction",
    "other_frac": "Other soil-material fraction",
    "dom_land_cover_frac": "Dominant land-cover fraction",
}


def apply_style() -> None:
    """Apply the shared reference-paper style with editable vector text."""

    apply_reference_style()


def _panel(ax: mpl.axes.Axes, letter: str, title: str) -> None:
    panel_title(ax, letter, title)


def _tidy(ax: mpl.axes.Axes, *, grid_axis: str = "y") -> None:
    clean_axis(ax, grid_axis=grid_axis)


def _save(fig: mpl.figure.Figure, stem: str, output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    png = output / f"{stem}.png"
    pdf = output / f"{stem}.pdf"
    metadata = {
        "Title": stem,
        "Author": "MFQ-X Step 3 analysis",
        "Subject": "Frozen 2015-2025 test analysis",
    }
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white", metadata=metadata)
    plt.close(fig)
    return png, pdf


def _lead_background(ax: mpl.axes.Axes) -> None:
    lead_background(ax)


def _station_id(values: pd.Series) -> pd.Series:
    return values.astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(8)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _analysis_cohort() -> tuple[tuple[str, ...], set[str], str]:
    """Return the ordered canonical station IDs, their set, and stable digest."""

    cohort = load_analysis_cohort(RESULTS, validate_size=True)
    station_ids = tuple(_station_id(cohort["station_id"]).astype(str))
    station_set = set(station_ids)
    if len(station_set) != EXPECTED_ANALYSIS_COHORT_SIZE:
        raise ValueError("canonical analysis cohort contains duplicate station IDs")
    return station_ids, station_set, cohort_id_sha256(station_ids)


def _filter_exact_cohort(
    frame: pd.DataFrame,
    *,
    context: str,
) -> pd.DataFrame:
    """Filter a basin-level table and require all 503 canonical stations."""

    if "station_id" not in frame:
        raise KeyError(f"{context} is missing station_id")
    _, station_set, _ = _analysis_cohort()
    filtered = frame.copy()
    filtered["station_id"] = _station_id(filtered["station_id"])
    filtered = filtered.loc[filtered["station_id"].isin(station_set)].copy()
    observed = set(filtered["station_id"].astype(str))
    missing = sorted(station_set.difference(observed))
    if missing:
        raise ValueError(
            f"{context} is missing {len(missing)} canonical basins; "
            f"examples: {missing[:5]}"
        )
    if observed != station_set:
        raise ValueError(f"{context} does not match the canonical analysis cohort")
    return filtered


def _filter_exact_mode_cohorts(
    frame: pd.DataFrame,
    *,
    context: str,
) -> pd.DataFrame:
    """Filter a two-mode table and require the exact cohort in each mode."""

    if "gauge_mode" not in frame:
        raise KeyError(f"{context} is missing gauge_mode")
    _, station_set, _ = _analysis_cohort()
    filtered = frame.copy()
    filtered["station_id"] = _station_id(filtered["station_id"])
    filtered = filtered.loc[filtered["station_id"].isin(station_set)].copy()
    modes = set(filtered["gauge_mode"].astype(str))
    if modes != {"gauged", "ungauged"}:
        raise ValueError(f"{context} requires gauged and ungauged rows")
    for mode, group in filtered.groupby("gauge_mode", observed=True):
        observed = set(group["station_id"].astype(str))
        missing = sorted(station_set.difference(observed))
        if observed != station_set:
            raise ValueError(
                f"{context} {mode} rows do not match the canonical cohort; "
                f"missing {len(missing)} basins (examples: {missing[:5]})"
            )
    return filtered


def _validate_cohort_subset(frame: pd.DataFrame, *, context: str) -> pd.DataFrame:
    """Normalize IDs and reject diagnostic samples outside the 503-basin frame."""

    if "station_id" not in frame:
        raise KeyError(f"{context} is missing station_id")
    _, station_set, _ = _analysis_cohort()
    validated = frame.copy()
    validated["station_id"] = _station_id(validated["station_id"])
    extras = sorted(set(validated["station_id"].astype(str)).difference(station_set))
    if extras:
        raise ValueError(
            f"{context} contains {len(extras)} stations outside the canonical cohort; "
            f"examples: {extras[:5]}"
        )
    return validated


def _manifest_prediction_parts(root: Path, manifest: Mapping[str, Any]) -> list[Path]:
    """Resolve only parquet parts declared by completed manifest jobs."""

    _require_daily_prediction_manifest(manifest)
    jobs = manifest.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("calibrated prediction manifest has no jobs")
    if int(manifest.get("job_count", -1)) != len(jobs):
        raise ValueError("calibrated prediction manifest job count is inconsistent")
    files: list[Path] = []
    job_keys: set[tuple[str, int | None]] = set()
    for job in jobs:
        mode = str(job.get("gauge_mode"))
        fold = job.get("held_out_fold")
        if mode not in {"gauged", "ungauged"}:
            raise ValueError(f"unsupported prediction-cache mode: {mode}")
        fold_value = None if fold is None else int(fold)
        key = (mode, fold_value)
        if key in job_keys:
            raise ValueError(f"duplicate prediction-cache job in manifest: {key}")
        job_keys.add(key)
        fold_label = "none" if fold_value is None else str(fold_value)
        directory = root / f"gauge_mode={mode}" / f"held_out_fold={fold_label}"
        completion_path = directory / "completion.json"
        if not completion_path.is_file():
            raise FileNotFoundError(completion_path)
        completion = json.loads(completion_path.read_text())
        if completion.get("status") != "complete":
            raise ValueError(f"prediction-cache job is not complete: {directory}")
        if int(completion.get("issue_stride_hours", -1)) != DIAGNOSTIC_ISSUE_STRIDE_HOURS:
            raise ValueError(f"prediction-cache job does not use daily issues: {directory}")
        entries = completion.get("parts")
        if not isinstance(entries, list):
            raise ValueError(f"prediction-cache completion has no part list: {directory}")
        declared_count = int(job.get("part_count", -1))
        if len(entries) != declared_count or int(completion.get("part_count", -1)) != declared_count:
            raise ValueError(f"prediction-cache part count is inconsistent: {directory}")
        for entry in entries:
            name = str(entry.get("part", ""))
            if not name or Path(name).name != name:
                raise ValueError(f"unsafe prediction-cache part name: {name!r}")
            path = directory / name
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append(path)
    expected_jobs = {("gauged", None)} | {
        ("ungauged", fold) for fold in range(10)
    }
    if job_keys != expected_jobs:
        missing = sorted(expected_jobs.difference(job_keys), key=str)
        extra = sorted(job_keys.difference(expected_jobs), key=str)
        raise ValueError(
            "prediction-cache manifest does not contain the required gauged job "
            f"and ten ungauged folds; missing={missing}, extra={extra}"
        )
    if len(files) != len(set(files)):
        raise ValueError("prediction-cache manifest declares duplicate parquet parts")
    return files


def _require_daily_prediction_manifest(manifest: Mapping[str, Any]) -> None:
    """Reject row caches that do not use the declared 24 h issue grid."""

    if manifest.get("status") != "complete":
        raise ValueError("calibrated prediction manifest is not complete")
    if int(manifest.get("issue_stride_hours", -1)) != DIAGNOSTIC_ISSUE_STRIDE_HOURS:
        raise ValueError(
            "probabilistic figures require a calibrated prediction cache with "
            f"one issue every {DIAGNOSTIC_ISSUE_STRIDE_HOURS} hours"
        )


# ---------------------------------------------------------------------------
# Figure 8: probabilistic value


def load_probabilistic_metrics(
    path: str | Path = RESULTS / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv",
) -> pd.DataFrame:
    """Load and validate frozen per-basin probabilistic metrics."""

    source = Path(path).expanduser().resolve()
    freeze_path = source.parent / "step2_test_freeze.json"
    if freeze_path.is_file() or source == (
        RESULTS / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv"
    ).resolve():
        validate_frozen_test_manifest(source.parent)
    frame = pd.read_csv(source, dtype={"station_id": "string"})
    required = {
        "gauge_mode",
        "station_id",
        "lead_hours",
        "n",
        "mean_crps_mm_h",
        "coverage_90",
        "mean_width_90_mm_h",
        "coverage_50",
        "mean_width_50_mm_h",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"probabilistic metrics missing columns: {missing}")
    if "metric_reportable" in frame:
        frame = frame.loc[frame["metric_reportable"].astype(bool)].copy()
    frame = _filter_exact_mode_cohorts(
        frame,
        context="probabilistic metrics",
    )
    if frame.duplicated(["gauge_mode", "station_id", "lead_hours"]).any():
        raise ValueError("probabilistic metrics contain duplicate basin-lead rows")
    expected_leads = set(DIRECT_LEAD_HOURS)
    for mode, group in frame.groupby("gauge_mode", observed=True):
        if set(group["lead_hours"].astype(int)) != expected_leads:
            raise ValueError(f"{mode} probabilistic metrics have an incomplete lead lattice")
        lead_counts = group.groupby("station_id", observed=True)["lead_hours"].nunique()
        if not lead_counts.eq(len(expected_leads)).all():
            incomplete = lead_counts.loc[~lead_counts.eq(len(expected_leads))].index.tolist()
            raise ValueError(
                f"{mode} probabilistic metrics have incomplete basin lead lattices; "
                f"examples: {incomplete[:5]}"
            )
    numeric = list(required - {"gauge_mode", "station_id"})
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("probabilistic metrics contain non-finite values")
    return frame


def _lead_quantiles(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        frame.groupby("lead_hours", observed=True)[column]
        .quantile([0.25, 0.5, 0.75])
        .unstack()
        .rename(columns={0.25: "q25", 0.5: "median", 0.75: "q75"})
        .reset_index()
        .sort_values("lead_hours")
    )


def _threshold_exceedance_probability(
    predicted_quantiles: np.ndarray,
    threshold: np.ndarray,
    levels: np.ndarray,
) -> np.ndarray:
    """Invert row-wise quantiles into threshold exceedance probabilities."""

    values = np.asarray(predicted_quantiles, dtype=np.float64)
    threshold = np.asarray(threshold, dtype=np.float64)
    levels = np.asarray(levels, dtype=np.float64)
    lower_index = (values <= threshold[:, None]).sum(axis=1) - 1
    cdf = np.empty(len(values), dtype=np.float64)
    below = lower_index < 0
    above = lower_index >= len(levels) - 1
    # The model does not identify tails beyond Q01/Q99. Clamping at the
    # available probability support avoids inventing zero or unit certainty.
    cdf[below] = levels[0]
    cdf[above] = levels[-1]
    middle = ~(below | above)
    rows = np.flatnonzero(middle)
    left = lower_index[middle]
    x0 = values[rows, left]
    x1 = values[rows, left + 1]
    q0 = levels[left]
    q1 = levels[left + 1]
    fraction = np.divide(
        threshold[middle] - x0,
        x1 - x0,
        out=np.ones_like(x0),
        where=(x1 - x0) > np.finfo(float).eps,
    )
    cdf[middle] = q0 + np.clip(fraction, 0.0, 1.0) * (q1 - q0)
    return np.clip(1.0 - cdf, 0.0, 1.0)


def build_q95_brier_cache(
    *,
    prediction_root: str | Path = DEFAULT_CACHE / "mfgap_calibrated_predictions",
    threshold_csv: str | Path = DEFAULT_CACHE / "pretest_flow_thresholds.csv",
    cache_dir: str | Path = DEFAULT_CACHE,
    force: bool = False,
) -> pd.DataFrame:
    """Score Q95 event probabilities against leakage-free pretest thresholds."""

    import pyarrow.parquet as pq

    root = Path(prediction_root).expanduser().resolve()
    manifest_path = root / "_MANIFEST.json"
    threshold_path = Path(threshold_csv).expanduser().resolve()
    if not manifest_path.is_file() or not threshold_path.is_file():
        raise FileNotFoundError(
            "Q95 Brier scoring requires the completed calibrated row cache and "
            "pretest_flow_thresholds.csv"
        )
    _, cohort_set, cohort_hash = _analysis_cohort()
    prediction_manifest = json.loads(manifest_path.read_text())
    _require_daily_prediction_manifest(prediction_manifest)
    cache = Path(cache_dir).expanduser().resolve()
    output_path = cache / "figure08_q95_brier_per_basin.csv"
    metadata_path = cache / "figure08_q95_brier_metadata.json"
    expected = {
        "schema_version": 3,
        "prediction_manifest_sha256": _sha256(manifest_path),
        "threshold_sha256": _sha256(threshold_path),
        "issue_stride_hours": DIAGNOSTIC_ISSUE_STRIDE_HOURS,
        "issue_lattice": "daily",
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": cohort_hash,
        "threshold": "q95_mm_h",
        "reference_probability": 0.05,
    }
    if not force and output_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if all(metadata.get(key) == value for key, value in expected.items()):
            frame = pd.read_csv(output_path, dtype={"station_id": "string"})
            return _filter_exact_mode_cohorts(
                frame,
                context="Q95 Brier cache",
            )

    thresholds = pd.read_csv(threshold_path, dtype={"station_id": "string"})
    thresholds = _filter_exact_cohort(
        thresholds,
        context="pretest flow thresholds",
    )
    if thresholds["station_id"].duplicated().any():
        raise ValueError("pretest flow thresholds contain duplicate canonical basins")
    threshold_lookup = thresholds.set_index("station_id").q95_mm_h
    levels = np.asarray([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    quantile_columns = [
        "prediction_q_0p01_mm_h",
        "prediction_q_0p05_mm_h",
        "prediction_q_0p1_mm_h",
        "prediction_q_0p25_mm_h",
        "prediction_q_0p5_mm_h",
        "prediction_q_0p75_mm_h",
        "prediction_q_0p9_mm_h",
        "prediction_q_0p95_mm_h",
        "prediction_q_0p99_mm_h",
    ]
    columns = [
        "gauge_mode",
        "station_id",
        "lead_hours",
        "observation_mm_h",
        "valid_pair",
        *quantile_columns,
    ]
    partial: list[pd.DataFrame] = []
    files = _manifest_prediction_parts(root, prediction_manifest)
    if not files:
        raise FileNotFoundError(f"no calibrated prediction parts below {root}")
    for number, path in enumerate(files, start=1):
        parquet = pq.ParquetFile(path)
        for arrow_batch in parquet.iter_batches(columns=columns, batch_size=250_000):
            frame = arrow_batch.to_pandas()
            frame["station_id"] = _station_id(frame.station_id)
            frame = frame.loc[frame["station_id"].isin(cohort_set)].copy()
            if frame.empty:
                continue
            frame["threshold"] = frame.station_id.map(threshold_lookup)
            valid = (
                frame.valid_pair.astype(bool)
                & np.isfinite(frame.observation_mm_h)
                & np.isfinite(frame.threshold)
                & np.isfinite(frame[quantile_columns]).all(axis=1)
            )
            frame = frame.loc[valid].copy()
            if frame.empty:
                continue
            probability = _threshold_exceedance_probability(
                frame[quantile_columns].to_numpy(),
                frame.threshold.to_numpy(),
                levels,
            )
            event = (frame.observation_mm_h.to_numpy() > frame.threshold.to_numpy()).astype(float)
            frame["brier"] = (probability - event) ** 2
            frame["reference_brier"] = (0.05 - event) ** 2
            frame["predicted_probability"] = probability
            frame["event"] = event
            grouped = (
                frame.groupby(["gauge_mode", "station_id", "lead_hours"], observed=True)
                .agg(
                    n=("event", "size"),
                    brier_sum=("brier", "sum"),
                    reference_brier_sum=("reference_brier", "sum"),
                    probability_sum=("predicted_probability", "sum"),
                    event_sum=("event", "sum"),
                )
                .reset_index()
            )
            partial.append(grouped)
        if number % 10 == 0:
            print(f"Figure 8 Q95 Brier cache: processed {number}/{len(files)} parts", flush=True)

    if not partial:
        raise ValueError("Q95 Brier cache has no valid canonical-cohort rows")
    combined = pd.concat(partial, ignore_index=True)
    combined = (
        combined.groupby(["gauge_mode", "station_id", "lead_hours"], observed=True)
        .sum(numeric_only=True)
        .reset_index()
    )
    combined["mean_brier"] = combined.brier_sum / combined.n
    combined["mean_reference_brier"] = combined.reference_brier_sum / combined.n
    combined["brier_skill"] = 1.0 - combined.brier_sum / combined.reference_brier_sum
    combined["mean_probability"] = combined.probability_sum / combined.n
    combined["event_rate"] = combined.event_sum / combined.n
    combined = _filter_exact_mode_cohorts(
        combined,
        context="Q95 Brier cache",
    )
    expected_leads = set(DIRECT_LEAD_HOURS)
    for mode, group in combined.groupby("gauge_mode", observed=True):
        if set(group["lead_hours"].astype(int)) != expected_leads:
            raise ValueError(f"{mode} Q95 Brier cache has an incomplete lead lattice")
    cache.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                **expected,
                "probability_method": "piecewise-linear inversion of nine calibrated quantiles; tails clamped to the Q01-Q99 probability support",
                "reference": "constant 0.05 exceedance probability implied by each basin's pre-2015 Q95",
                "replication_unit": "basin-lead; plotted summaries use basin medians and IQR",
                "n_prediction_parts": len(files),
                "n_basin_lead_rows": int(len(combined)),
                "n_analysis_basins_per_mode": {
                    str(mode): int(group.station_id.nunique())
                    for mode, group in combined.groupby("gauge_mode", observed=True)
                },
            },
            indent=2,
        )
    )
    return combined


def plot_figure_08(
    metrics: pd.DataFrame | None = None,
    event_brier: pd.DataFrame | None = None,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT,
) -> tuple[Path, Path]:
    """Plot probabilistic accuracy, reliability, and sharpness."""

    data = load_probabilistic_metrics() if metrics is None else metrics.copy()
    events = build_q95_brier_cache() if event_brier is None else event_brier.copy()
    data = _filter_exact_mode_cohorts(data, context="Figure 8 probabilistic metrics")
    events = _filter_exact_mode_cohorts(events, context="Figure 8 Brier metrics")
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.65), constrained_layout=True)
    modes = (
        ("gauged", "Gauged", GAUGED_COLOR),
        ("ungauged", "Ungauged", UNGAUGED_COLOR),
    )

    ax = axes[0, 0]
    for mode, label, color in modes:
        summary = _lead_quantiles(data.loc[data.gauge_mode.eq(mode)], "mean_crps_mm_h")
        x = summary.lead_hours.to_numpy()
        ax.fill_between(x, summary.q25, summary.q75, color=color, alpha=0.14, lw=0)
        ax.plot(x, summary["median"], color=color, lw=1.7, label=label)
    _lead_background(ax)
    _tidy(ax)
    ax.set_xlabel("Forecast lead [h]")
    ax.set_ylabel(r"CRPS [mm h$^{-1}$]")
    _panel(ax, "a", "Distributional accuracy")

    ax = axes[0, 1]
    markers = {0.5: "o", 0.9: "s"}
    offsets = {"gauged": -0.008, "ungauged": 0.008}
    for mode, label, color in modes:
        subset = data.loc[data.gauge_mode.eq(mode)]
        for nominal in (0.5, 0.9):
            values = subset.groupby("lead_hours", observed=True)[
                f"coverage_{int(nominal * 100)}"
            ].median()
            ax.scatter(
                np.full(len(values), nominal + offsets[mode]),
                values,
                s=13,
                marker=markers[nominal],
                color=color,
                alpha=0.72,
                edgecolor="white",
                linewidth=0.3,
                label=f"{label}, {int(nominal * 100)}%" if nominal == 0.9 else None,
            )
    ax.plot([0.42, 0.98], [0.42, 0.98], color=INK, lw=0.8, ls="--")
    ax.set_xlim(0.42, 0.98)
    ax.set_ylim(0.28, 1.0)
    ax.set_xticks([0.5, 0.9], ["50", "90"])
    ax.set_xlabel("Nominal central interval [%]")
    ax.set_ylabel("Basin-median empirical coverage [-]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "b", "Reliability across all 39 leads")

    ax = axes[1, 0]
    interval_styles = {90: "-", 50: (0, (3, 2))}
    for mode, _, color in modes:
        subset = data.loc[data.gauge_mode.eq(mode)]
        for level in (90, 50):
            summary = _lead_quantiles(subset, f"mean_width_{level}_mm_h")
            ax.plot(
                summary.lead_hours,
                summary["median"],
                color=color,
                ls=interval_styles[level],
                lw=1.55,
            )
    _lead_background(ax)
    _tidy(ax)
    ax.set_xlabel("Forecast lead [h]")
    ax.set_ylabel(r"Median interval width [mm h$^{-1}$]")
    _panel(ax, "c", "Sharpness")
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=COLORS["ink"],
                lw=1.55,
                ls=interval_styles[90],
                label="90% interval",
            ),
            Line2D(
                [0],
                [0],
                color=COLORS["ink"],
                lw=1.55,
                ls=interval_styles[50],
                label="50% interval",
            ),
        ],
        loc="best",
        title="Interval width",
    )

    ax = axes[1, 1]
    for mode, label, color in modes:
        summary = _lead_quantiles(
            events.loc[events.gauge_mode.eq(mode)], "brier_skill"
        )
        x = summary.lead_hours.to_numpy()
        ax.fill_between(x, summary.q25, summary.q75, color=color, alpha=0.14, lw=0)
        ax.plot(x, summary["median"], color=color, lw=1.7, label=label)
    ax.axhline(0, color=COLORS["warm_grey"], lw=0.75, ls="--")
    _lead_background(ax)
    _tidy(ax)
    ax.set_xlabel("Forecast lead [h]")
    ax.set_ylabel("Q95 Brier skill score [-]")
    _panel(ax, "d", "Extreme-event probability value")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.025), ncol=2, frameon=False)
    return _save(fig, "Figure_08_probabilistic_value", output_dir)


# ---------------------------------------------------------------------------
# Figure 9: observed flood-frequency context


def _water_year_daily_maxima(
    time: np.ndarray,
    discharge_m3s: np.ndarray,
    area_km2: float,
    *,
    minimum_hours_per_day: int = 18,
    minimum_days_per_water_year: int = 330,
) -> pd.DataFrame:
    """Return complete-water-year maxima of daily mean specific discharge."""

    index = pd.DatetimeIndex(np.asarray(time).astype("datetime64[ns]"))
    values = np.asarray(discharge_m3s, dtype=np.float64) * (3.6 / float(area_km2))
    series = pd.Series(values, index=index)
    series = series.loc["1980-10-01":"2025-09-30"]
    series = series.where(np.isfinite(series) & (series >= 0))
    daily = series.resample("D").agg(["mean", "count"])
    daily.loc[daily["count"] < minimum_hours_per_day, "mean"] = np.nan
    water_year = daily.index.year + (daily.index.month >= 10).astype(int)
    grouped = daily.assign(water_year=water_year).groupby("water_year", observed=True)
    maxima = grouped["mean"].max()
    valid_days = grouped["mean"].count()
    output = pd.DataFrame(
        {
            "water_year": maxima.index.astype(int),
            "annual_max_daily_mm_h": maxima.to_numpy(dtype=float),
            "valid_days": valid_days.to_numpy(dtype=int),
        }
    )
    output = output.loc[
        output.water_year.between(1981, 2025)
        & output.valid_days.ge(minimum_days_per_water_year)
        & np.isfinite(output.annual_max_daily_mm_h)
        & output.annual_max_daily_mm_h.gt(0)
    ].reset_index(drop=True)
    return output


def _fit_gev(maxima: np.ndarray, return_periods: Sequence[int]) -> dict[str, float]:
    values = np.asarray(maxima, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 20 or np.unique(values).size < 5:
        return {"gev_valid": False}
    try:
        c, loc, scale = genextreme.fit(values)
        probabilities = 1.0 - 1.0 / np.asarray(return_periods, dtype=float)
        levels = genextreme.ppf(probabilities, c, loc=loc, scale=scale)
    except (ValueError, FloatingPointError, RuntimeError):
        return {"gev_valid": False}
    xi = float(-c)
    # With only a few decades of annual maxima, unconstrained MLE can return
    # extremely heavy tails and meaningless 20--50 year extrapolations.  The
    # finite-variance screen (xi < 0.5) plus a symmetric lower guard is an
    # explicit fit-quality rule, not post-hoc graphical clipping.
    valid = bool(
        np.isfinite([c, loc, scale, *levels]).all()
        and scale > 0
        and -0.5 < xi < 0.5
        and np.all(levels > 0)
        and np.all(np.diff(levels) > 0)
        and levels[-1] < 10.0 * np.nanmax(values)
    )
    result: dict[str, float] = {
        "gev_valid": valid,
        "gev_shape_xi": xi,
        "gev_location": float(loc),
        "gev_scale": float(scale),
    }
    for period, level in zip(return_periods, levels, strict=True):
        result[f"q{period}_mm_h"] = float(level)
    return result


def build_flood_frequency_cache(
    *,
    camels_root: str | Path = DEFAULT_CAMELSH,
    selected_basins_csv: str | Path = RESULTS / "step2_analysis_cohort_503.csv",
    cache_dir: str | Path = DEFAULT_CACHE,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build observed annual-maxima and GEV caches for the common cohort."""

    cache = Path(cache_dir).expanduser().resolve()
    metrics_path = cache / "figure09_flood_frequency_metrics.csv"
    annual_path = cache / "figure09_annual_maxima.csv"
    metadata_path = cache / "figure09_flood_frequency_metadata.json"
    source = Path(selected_basins_csv).expanduser().resolve()
    _, cohort_set, cohort_hash = _analysis_cohort()
    expected = {
        "schema_version": 2,
        "selected_basins_sha256": _sha256(source),
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": cohort_hash,
    }
    if not force and metrics_path.is_file() and annual_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if all(metadata.get(key) == value for key, value in expected.items()):
            metrics = _filter_exact_cohort(
                pd.read_csv(metrics_path, dtype={"station_id": "string"}),
                context="flood-frequency metrics cache",
            )
            annual = pd.read_csv(annual_path, dtype={"station_id": "string"})
            if not annual.empty:
                annual = _validate_cohort_subset(
                    annual,
                    context="annual-maxima cache",
                )
            return metrics, annual

    root = Path(camels_root).expanduser().resolve()
    basins = pd.read_csv(source, dtype={"station_id": "string"})
    basins = _filter_exact_cohort(
        basins,
        context="flood-frequency basin source",
    )
    if basins["station_id"].duplicated().any():
        raise ValueError("flood-frequency basin source contains duplicate stations")
    basins = basins.loc[basins["station_id"].isin(cohort_set)].copy()
    required = {"station_id", "drainage_area_km2", "agg_ecoregion_name"}
    missing = sorted(required.difference(basins.columns))
    if missing:
        raise KeyError(f"selected basin table missing columns: {missing}")
    periods = (2, 5, 10, 20, 50)
    metric_rows: list[dict[str, Any]] = []
    annual_rows: list[pd.DataFrame] = []
    for position, row in enumerate(basins.itertuples(index=False), start=1):
        station = str(row.station_id).zfill(8)
        path = root / "Hourly" / f"{station}_hourly.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as dataset:
            observed = dataset["streamflow"].sel(time=slice("1980-10-01", "2025-09-30"))
            time = observed.time.values
            discharge = observed.values
        maxima = _water_year_daily_maxima(time, discharge, float(row.drainage_area_km2))
        if not maxima.empty:
            maxima.insert(0, "station_id", station)
            annual_rows.append(maxima)
        fit = _fit_gev(maxima.annual_max_daily_mm_h.to_numpy(), periods)
        metric_rows.append(
            {
                "station_id": station,
                "drainage_area_km2": float(row.drainage_area_km2),
                "agg_ecoregion_name": str(row.agg_ecoregion_name),
                "n_complete_water_years": int(len(maxima)),
                "first_water_year": int(maxima.water_year.min()) if len(maxima) else np.nan,
                "last_water_year": int(maxima.water_year.max()) if len(maxima) else np.nan,
                "observed_max_mm_h": float(maxima.annual_max_daily_mm_h.max()) if len(maxima) else np.nan,
                **fit,
            }
        )
        if position % 50 == 0:
            print(f"Figure 9 cache: processed {position}/{len(basins)} basins", flush=True)

    metrics = pd.DataFrame(metric_rows)
    annual = pd.concat(annual_rows, ignore_index=True) if annual_rows else pd.DataFrame()
    cache.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    annual.to_csv(annual_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                **expected,
                "period": ["1980-10-01", "2025-09-30"],
                "water_years": [1981, 2025],
                "daily_mean_rule": "at least 18 valid hourly observations",
                "water_year_rule": "at least 330 valid daily means",
                "gev_fit": "SciPy maximum-likelihood GEV; at least 20 complete years; -0.5 < xi < 0.5; Q50 < 10 times observed annual maximum",
                "return_periods_years": list(periods),
                "n_selected_basins": int(len(basins)),
                "n_valid_gev": int(metrics.gev_valid.fillna(False).astype(bool).sum()),
            },
            indent=2,
        )
    )
    return metrics, annual


def plot_figure_09(
    metrics: pd.DataFrame | None = None,
    annual_maxima: pd.DataFrame | None = None,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT,
) -> tuple[Path, Path]:
    """Plot observed flood-frequency context without inventing forecast AMS."""

    if metrics is None or annual_maxima is None:
        metrics, annual_maxima = build_flood_frequency_cache()
    metrics = _filter_exact_cohort(metrics, context="Figure 9 flood-frequency metrics")
    if not annual_maxima.empty:
        annual_maxima = _validate_cohort_subset(
            annual_maxima,
            context="Figure 9 annual maxima",
        )
    data = metrics.loc[metrics.gev_valid.fillna(False).astype(bool)].copy()
    if data.empty:
        raise ValueError("no valid GEV fits are available")
    data["q20_over_q2"] = data.q20_mm_h / data.q2_mm_h
    region_counts = data.agg_ecoregion_name.value_counts()
    # Retain every ecoregion represented among the quality-screened fits.  A
    # previous plotting-only n >= 10 filter made panels a--c show 245 of the
    # 265 valid fits while panel d showed all 265, creating an avoidable sample
    # count mismatch.  Region-level n is printed in the legend so sparse
    # groups remain visible and appropriately qualified.
    eligible_regions = set(region_counts.index.astype(str))
    fixed_order = [ECOREGION_LABELS[code] for code in ECOREGION_ORDER]
    regions = [region for region in fixed_order if region in eligible_regions]
    regions.extend(sorted(eligible_regions.difference(regions)))
    palette = {
        region: ECOREGION_PLOT_COLORS.get(region, COLORS["warm_grey"])
        for region in regions
    }

    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.25, 5.75), constrained_layout=True)

    ax = axes[0, 0]
    periods = np.array([2, 5, 10, 20, 50], dtype=float)
    for region in regions:
        subset = data.loc[data.agg_ecoregion_name.eq(region)]
        growth = np.column_stack([subset[f"q{int(period)}_mm_h"] / subset.q2_mm_h for period in periods])
        median = np.nanmedian(growth, axis=0)
        ax.plot(
            periods,
            median,
            marker="o",
            ms=3,
            lw=1.25,
            color=palette[region],
            label=f"{region} (n={int(region_counts.loc[region])})",
        )
    ax.set_xscale("log")
    ax.set_xticks(periods, [str(int(value)) for value in periods])
    ax.set_xlabel("Return period [years]")
    ax.set_ylabel(r"Regional median $Q_T/Q_2$ [-]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "a", "Regional flood-growth curves")

    ax = axes[0, 1]
    for region in regions:
        subset = data.loc[data.agg_ecoregion_name.eq(region)]
        ax.scatter(
            subset.drainage_area_km2,
            subset.q20_mm_h,
            s=12,
            color=palette[region],
            alpha=0.62,
            edgecolor="none",
            label=region,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Drainage area [km$^2$]")
    ax.set_ylabel(r"20-year daily-mean flood [mm h$^{-1}$]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "b", "Flood magnitude and basin scale")

    ax = axes[1, 0]
    ordered = sorted(regions, key=lambda region: data.loc[data.agg_ecoregion_name.eq(region), "q20_over_q2"].median())
    values = [data.loc[data.agg_ecoregion_name.eq(region), "q20_over_q2"].to_numpy() for region in ordered]
    rng = np.random.default_rng(110)
    for index, (region, region_values) in enumerate(zip(ordered, values, strict=True), start=1):
        jitter = rng.normal(0.0, 0.045, size=len(region_values))
        ax.scatter(
            region_values,
            index + jitter,
            s=5,
            color=palette[region],
            alpha=0.28,
            edgecolor="none",
            zorder=1,
        )
    boxes = ax.boxplot(values, vert=False, patch_artist=True, widths=0.62, showfliers=False)
    for patch, region in zip(boxes["boxes"], ordered, strict=True):
        patch.set_facecolor(palette[region])
        patch.set_alpha(0.72)
        patch.set_edgecolor(COLORS["warm_grey"])
    for median in boxes["medians"]:
        median.set_color("white")
        median.set_linewidth(1.2)
    ax.set_yticks(np.arange(1, len(ordered) + 1), ordered)
    ax.set_xlabel(r"Flood amplification $Q_{20}/Q_2$ [-]")
    _tidy(ax, grid_axis="x")
    _panel(ax, "c", "Regional flood amplification")

    ax = axes[1, 1]
    sc = ax.scatter(
        data.n_complete_water_years,
        data.gev_shape_xi,
        c=np.log10(data.drainage_area_km2),
        cmap=WARM_CMAP,
        s=15,
        alpha=0.70,
        edgecolor="white",
        linewidth=0.25,
    )
    ax.axhline(0, color=COLORS["warm_grey"], lw=0.75, ls="--")
    ax.set_xlabel("Complete record length [years]")
    ax.set_ylabel(r"GEV shape $\xi$ [-]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "d", "Tail behavior and record support")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label(r"log$_{10}$(drainage area / km$^2$) [-]")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    # ``outside`` participates in constrained layout, reserving a dedicated
    # legend band instead of allowing it to collide with the top-row titles.
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=min(4, len(labels)),
        frameon=False,
        title=(
            f"Common input cohort: {len(metrics)} basins; "
            f"quality-screened GEV fits: {len(data)}"
        ),
        columnspacing=1.5,
        handletextpad=0.5,
    )
    return _save(fig, "Figure_09_flood_frequency", output_dir)


# ---------------------------------------------------------------------------
# Shared interpretability inference helpers


def _device(value: str | None) -> torch.device:
    if value is not None:
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _clone_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in inputs.items():
        if isinstance(value, Tensor):
            output[key] = value.clone()
        elif isinstance(value, Mapping):
            output[key] = {
                name: item.clone() if isinstance(item, Tensor) else item
                for name, item in value.items()
            }
        else:
            output[key] = value
    return output


def _pinball_by_sample_lead(
    prediction: Tensor,
    target: Tensor,
    target_mask: Tensor,
    quantiles: Sequence[float],
) -> np.ndarray:
    levels = torch.as_tensor(quantiles, dtype=prediction.dtype, device=prediction.device)
    error = target.unsqueeze(-1) - prediction
    loss = torch.maximum(levels * error, (levels - 1.0) * error).mean(dim=-1)
    result = loss.detach().cpu().numpy().astype(np.float64)
    result[~target_mask.detach().cpu().numpy().astype(bool)] = np.nan
    return result


def _provenance(batch: Mapping[str, Any], store: HESSStationStore) -> tuple[list[str], np.ndarray]:
    positions = batch["station_index"].detach().cpu().numpy().astype(int)
    issue_ns = batch["endpoint_time_ns"].detach().cpu().numpy().astype(np.int64)
    lookup = tuple(store)
    stations = [lookup[position] for position in positions]
    return stations, issue_ns.astype("datetime64[ns]")


def _chunked(values: Sequence[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield list(values[start : start + size])


def _meteorological_season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def _seasonal_references(
    factory: MFGAPBatchFactory,
    *,
    samples_per_basin: int,
    seed: int,
) -> list[tuple[str, int]]:
    """Select basin-balanced endpoints cycling through four seasons."""

    seasons = ("DJF", "MAM", "JJA", "SON")
    rng = np.random.default_rng(seed)
    references: list[tuple[str, int]] = []
    for station in factory.station_ids:
        endpoints = np.asarray(factory.endpoint_indices[station], dtype=np.int64)
        months = pd.DatetimeIndex(factory.store[station].time[endpoints]).month.to_numpy()
        selected: list[int] = []
        for draw in range(samples_per_basin):
            season = seasons[draw % len(seasons)]
            candidates = endpoints[
                np.asarray([_meteorological_season(int(month)) == season for month in months])
            ]
            if not len(candidates):
                candidates = endpoints
            unused = np.setdiff1d(candidates, np.asarray(selected, dtype=np.int64), assume_unique=False)
            pool = unused if len(unused) else candidates
            endpoint = int(pool[int(rng.integers(len(pool)))])
            selected.append(endpoint)
        references.extend((station, endpoint) for endpoint in selected)
    return references


# ---------------------------------------------------------------------------
# Figure 10: ungauged attribute ablation


def build_attribute_importance_cache(
    *,
    camels_root: str | Path = DEFAULT_CAMELSH,
    checkpoint_root: str | Path = DEFAULT_CHECKPOINTS,
    cache_dir: str | Path = DEFAULT_CACHE,
    seed: int = 110,
    samples_per_basin: int = 4,
    station_chunk_size: int = 8,
    device: str | None = None,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute test-fold mean-attribute ablation for all 33 static attributes.

    Each standardized attribute is replaced by zero, the fold-development
    mean.  Positive loss change means the intact attribute improves the model.
    The default selects one deterministic daily issue from each meteorological
    season per basin. Replication and bootstrap aggregation are at basin level.
    """

    if samples_per_basin <= 0 or station_chunk_size <= 0:
        raise ValueError("samples_per_basin and station_chunk_size must be positive")
    cache = Path(cache_dir).expanduser().resolve()
    basin_path = cache / "figure10_attribute_ablation_basin.parquet"
    lead_path = cache / "figure10_attribute_ablation_lead.parquet"
    metadata_path = cache / "figure10_attribute_ablation_metadata.json"
    _, cohort_set, cohort_hash = _analysis_cohort()
    cache_definition = {
        "seed": seed,
        "samples_per_basin": samples_per_basin,
        "attributes": list(HESS_STATIC_ATTRIBUTES),
        "target": "ungauged held-out 2015-2025 folds",
        "issue_stride_hours": DIAGNOSTIC_ISSUE_STRIDE_HOURS,
        "issue_lattice": "daily",
    }
    expected = {
        "schema_version": 4,
        **cache_definition,
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": cohort_hash,
    }
    if not force and basin_path.is_file() and lead_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        definition_matches = (
            metadata.get("schema_version") == expected["schema_version"]
            and all(
                metadata.get(key) == value
                for key, value in cache_definition.items()
            )
        )
        if definition_matches:
            cached_basin = pd.read_parquet(basin_path)
            cached_lead = pd.read_parquet(lead_path)
            try:
                basin = _filter_exact_cohort(
                    cached_basin,
                    context="attribute-ablation basin cache",
                )
                lead = _filter_exact_cohort(
                    cached_lead,
                    context="attribute-ablation lead cache",
                )
            except ValueError as error:
                print(
                    f"Figure 10 cache cannot be cohort-filtered ({error}); rebuilding",
                    flush=True,
                )
            else:
                metadata_matches = all(
                    metadata.get(key) == value for key, value in expected.items()
                )
                content_was_filtered = (
                    len(basin) != len(cached_basin) or len(lead) != len(cached_lead)
                )
                if not metadata_matches or content_was_filtered:
                    # Attribute ablations are independent by basin. Existing
                    # deterministic rows can therefore be migrated exactly by
                    # filtering; no checkpoint rerun or resampling is needed.
                    basin.to_parquet(basin_path, index=False)
                    lead.to_parquet(lead_path, index=False)
                    metadata.update(expected)
                    metadata.update(
                        {
                            "n_basin_attribute_rows": int(len(basin)),
                            "n_lead_rows": int(len(lead)),
                            "cohort_migration": (
                                "filtered existing basin-independent ablations "
                                "to the canonical analysis cohort"
                            ),
                        }
                    )
                    metadata_path.write_text(json.dumps(metadata, indent=2))
                return basin, lead

    project = PROJECT_ROOT
    camels = Path(camels_root).expanduser().resolve()
    checkpoints = Path(checkpoint_root).expanduser().resolve()
    manifest = _load_manifest(project)
    attributes = load_camels_v2_attributes(camels, manifest.station_id)
    runtime = _device(device)
    basin_parts: list[pd.DataFrame] = []
    lead_parts: list[pd.DataFrame] = []

    for fold in range(10):
        directory = _checkpoint_directory(
            checkpoints, gauge_mode="ungauged", held_out_fold=fold, seed=seed
        )
        model, scaler, _, _ = _load_checkpoint_model(
            directory,
            gauge_mode="ungauged",
            held_out_fold=fold,
            device=runtime,
        )
        model.eval()
        stations = [
            station
            for station in _test_station_ids(
                manifest,
                gauge_mode="ungauged",
                held_out_fold=fold,
            )
            if station in cohort_set
        ]
        if not stations:
            raise ValueError(f"canonical analysis cohort has no basins in fold {fold}")
        processed = 0
        for station_chunk in _chunked(stations, station_chunk_size):
            store = HESSStationStore.from_camels_h(
                camels, station_chunk, scaler=scaler, static_attributes=attributes
            )
            factory = MFGAPBatchFactory(
                store,
                mode="ungauged",
                start=HESS_TEMPORAL_SPLITS["test"][0],
                end=HESS_TEMPORAL_SPLITS["test"][1],
                batch_size=max(1, len(station_chunk) * samples_per_basin),
                station_ids=station_chunk,
                seed=seed + 1009 * fold,
                shuffle=False,
                stride_hours=DIAGNOSTIC_ISSUE_STRIDE_HOURS,
                allow_observed_future_forcing=True,
            )
            references = _seasonal_references(
                factory,
                samples_per_basin=samples_per_basin,
                seed=seed + 1009 * fold,
            )
            # The private builder is used deliberately: it preserves the
            # production tensor construction while allowing a predeclared,
            # season-balanced diagnostic sample.
            for reference_chunk in _chunked(references, max(1, len(station_chunk) * samples_per_basin)):
                batch = factory._build_batch(reference_chunk)
                inputs = prepare_mfgap_inputs(model, batch, gauge_mode="ungauged", device=runtime)
                target = batch["target"].to(runtime)
                target_mask = batch["target_mask"].to(runtime)
                with torch.inference_mode():
                    baseline_prediction = model(**inputs)
                baseline = _pinball_by_sample_lead(
                    baseline_prediction,
                    target,
                    target_mask,
                    model.config.quantiles,
                )
                station_values, issue_values = _provenance(batch, store)
                for attribute_index, attribute in enumerate(HESS_STATIC_ATTRIBUTES):
                    perturbed = _clone_inputs(inputs)
                    perturbed["static_attributes"][:, attribute_index] = 0.0
                    with torch.inference_mode():
                        prediction = model(**perturbed)
                    loss = _pinball_by_sample_lead(
                        prediction, target, target_mask, model.config.quantiles
                    )
                    for row, (station, issue) in enumerate(zip(station_values, issue_values, strict=True)):
                        season = _meteorological_season(pd.Timestamp(issue).month)
                        valid = np.isfinite(baseline[row]) & np.isfinite(loss[row])
                        if not valid.any():
                            continue
                        basin_parts.append(
                            pd.DataFrame(
                                {
                                    "fold": [fold],
                                    "station_id": [station],
                                    "issue_time": [pd.Timestamp(issue)],
                                    "season": [season],
                                    "attribute": [attribute],
                                    "baseline_pinball": [float(np.mean(baseline[row, valid]))],
                                    "ablated_pinball": [float(np.mean(loss[row, valid]))],
                                    "delta_pinball": [float(np.mean(loss[row, valid] - baseline[row, valid]))],
                                    "n_valid_leads": [int(valid.sum())],
                                }
                            )
                        )
                        leads = np.asarray(DIRECT_LEAD_HOURS)[valid]
                        lead_parts.append(
                            pd.DataFrame(
                                {
                                    "fold": fold,
                                    "station_id": station,
                                    "issue_time": pd.Timestamp(issue),
                                    "season": season,
                                    "attribute": attribute,
                                    "lead_hours": leads,
                                    "baseline_pinball": baseline[row, valid],
                                    "ablated_pinball": loss[row, valid],
                                    "delta_pinball": loss[row, valid] - baseline[row, valid],
                                }
                            )
                        )
                processed += len(station_values)
            print(
                f"Figure 10 cache: fold {fold}, sampled {processed}/{len(stations) * samples_per_basin} issues",
                flush=True,
            )
            del factory, store
        del model
        if runtime.type == "mps":
            torch.mps.empty_cache()
        elif runtime.type == "cuda":
            torch.cuda.empty_cache()

    basin = _filter_exact_cohort(
        pd.concat(basin_parts, ignore_index=True),
        context="attribute-ablation basin cache",
    )
    lead = _filter_exact_cohort(
        pd.concat(lead_parts, ignore_index=True),
        context="attribute-ablation lead cache",
    )
    cache.mkdir(parents=True, exist_ok=True)
    basin.to_parquet(basin_path, index=False)
    lead.to_parquet(lead_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                **expected,
                "device": str(runtime),
                "station_chunk_size": station_chunk_size,
                "n_basin_attribute_rows": int(len(basin)),
                "n_lead_rows": int(len(lead)),
                "method": "replace one standardized attribute by zero (fold-development mean)",
                "selection": "daily endpoint lattice; one seeded issue per DJF, MAM, JJA, and SON for the default four-sample design",
                "replication_unit": "basin; issue rows are averaged within basin before bootstrap",
                "metric": "nine-quantile pinball loss in standardized specific-discharge space",
                "forcing": "observed NLDAS oracle",
            },
            indent=2,
        )
    )
    return basin, lead


def _ratio_of_means(frame: pd.DataFrame) -> float:
    by_basin = frame.groupby("station_id", observed=True)[
        ["baseline_pinball", "delta_pinball"]
    ].mean()
    denominator = by_basin.baseline_pinball.mean()
    return (
        100.0 * by_basin.delta_pinball.mean() / denominator
        if denominator > 0
        else np.nan
    )


def _bootstrap_ratio(
    frame: pd.DataFrame,
    *,
    repetitions: int = 1000,
    seed: int = 110,
) -> tuple[float, float]:
    by_basin = frame.groupby("station_id", observed=True)[["baseline_pinball", "delta_pinball"]].mean()
    values = by_basin.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        sample = values[rng.integers(0, len(values), len(values))]
        estimates[index] = 100.0 * sample[:, 1].mean() / sample[:, 0].mean()
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def plot_figure_10(
    basin_ablation: pd.DataFrame | None = None,
    lead_ablation: pd.DataFrame | None = None,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT,
    top_n: int = 15,
) -> tuple[Path, Path]:
    """Plot fold-aware conditional sensitivity to ungauged basin attributes."""

    if basin_ablation is None or lead_ablation is None:
        basin_ablation, lead_ablation = build_attribute_importance_cache()
    basin_ablation = _filter_exact_cohort(
        basin_ablation,
        context="Figure 10 basin ablations",
    )
    lead_ablation = _filter_exact_cohort(
        lead_ablation,
        context="Figure 10 lead ablations",
    )
    summary_rows = []
    for attribute, group in basin_ablation.groupby("attribute", observed=True):
        estimate = _ratio_of_means(group)
        low, high = _bootstrap_ratio(group, seed=110 + HESS_STATIC_ATTRIBUTES.index(attribute))
        summary_rows.append(
            {"attribute": attribute, "importance": estimate, "low": low, "high": high}
        )
    summary = pd.DataFrame(summary_rows).sort_values("importance", ascending=False)
    top = summary.head(top_n).sort_values("importance")
    names = top.attribute.tolist()
    label_map = {
        name: ATTRIBUTE_LABELS.get(name, name.replace("_", " "))
        for name in HESS_STATIC_ATTRIBUTES
    }

    apply_style()
    fig = plt.figure(figsize=(7.25, 6.15), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[0.92, 1.42], height_ratios=[1.0, 0.82])
    ax_bar = fig.add_subplot(grid[:, 0])
    ax_lead = fig.add_subplot(grid[0, 1])
    ax_fold = fig.add_subplot(grid[1, 1])

    y = np.arange(len(top))
    colors = [
        MFQ_COLOR if value > 0 else COLORS["warm_grey"]
        for value in top.importance
    ]
    ax_bar.barh(y, top.importance, color=colors, alpha=0.84, height=0.68)
    ax_bar.errorbar(
        top.importance,
        y,
        xerr=np.vstack([top.importance - top.low, top.high - top.importance]),
        fmt="none",
        ecolor=INK,
        elinewidth=0.75,
        capsize=1.8,
    )
    ax_bar.axvline(0, color=COLORS["warm_grey"], lw=0.75)
    ax_bar.set_yticks(y, [label_map[name] for name in top.attribute])
    ax_bar.set_xlabel("Conditional pinball-loss change [%]")
    _tidy(ax_bar, grid_axis="x")
    _panel(ax_bar, "a", "Conditional attribute sensitivity")

    lead_basin = (
        lead_ablation.loc[lead_ablation.attribute.isin(names)]
        .groupby(["attribute", "lead_hours", "station_id"], observed=True)[
            ["baseline_pinball", "delta_pinball"]
        ]
        .mean()
        .reset_index()
    )
    lead_summary = (
        lead_basin.groupby(["attribute", "lead_hours"], observed=True)[
            ["baseline_pinball", "delta_pinball"]
        ]
        .mean()
        .reset_index()
    )
    lead_summary["relative"] = 100.0 * lead_summary.delta_pinball / lead_summary.baseline_pinball
    matrix = (
        lead_summary.pivot(index="attribute", columns="lead_hours", values="relative")
        .reindex(index=summary.head(min(10, top_n)).attribute)
        .reindex(columns=DIRECT_LEAD_HOURS)
    )
    bound = max(0.25, float(np.nanpercentile(np.abs(matrix.to_numpy()), 97.5)))
    image = ax_lead.imshow(
        matrix,
        aspect="auto",
        cmap=DIVERGING_CMAP,
        norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
        interpolation="nearest",
    )
    lead_positions = [DIRECT_LEAD_HOURS.index(value) for value in (1, 24, 48, 120, 240)]
    ax_lead.set_xticks(lead_positions, [1, 24, 48, 120, 240])
    ax_lead.tick_params(axis="x", labelrotation=30, labelsize=6.5)
    for tick in ax_lead.get_xticklabels():
        tick.set_horizontalalignment("right")
    ax_lead.set_yticks(np.arange(len(matrix)), [label_map[name] for name in matrix.index])
    ax_lead.set_xlabel("Forecast lead [h]")
    ax_lead.set_ylabel("")
    _panel(ax_lead, "b", "Sensitivity by forecast lead")
    cbar = fig.colorbar(image, ax=ax_lead, fraction=0.035, pad=0.025)
    cbar.set_label("Conditional loss change [%]")

    fold_basin = (
        basin_ablation.loc[basin_ablation.attribute.isin(names)]
        .groupby(["attribute", "fold", "station_id"], observed=True)[
            ["baseline_pinball", "delta_pinball"]
        ]
        .mean()
        .reset_index()
    )
    fold_summary = (
        fold_basin.groupby(["attribute", "fold"], observed=True)[
            ["baseline_pinball", "delta_pinball"]
        ]
        .mean()
        .reset_index()
    )
    fold_summary["relative"] = 100.0 * fold_summary.delta_pinball / fold_summary.baseline_pinball
    fold_matrix = (
        fold_summary.pivot(index="attribute", columns="fold", values="relative")
        .reindex(index=summary.head(min(10, top_n)).attribute)
        .reindex(columns=range(10))
    )
    bound_fold = max(0.25, float(np.nanpercentile(np.abs(fold_matrix.to_numpy()), 97.5)))
    image_fold = ax_fold.imshow(
        fold_matrix,
        aspect="auto",
        cmap=DIVERGING_CMAP,
        norm=TwoSlopeNorm(vmin=-bound_fold, vcenter=0, vmax=bound_fold),
        interpolation="nearest",
    )
    ax_fold.set_xticks(np.arange(10), np.arange(10))
    ax_fold.set_yticks(np.arange(len(fold_matrix)), [label_map[name] for name in fold_matrix.index])
    ax_fold.set_xlabel("Held-out spatial fold [-]")
    _panel(ax_fold, "c", "Sensitivity across spatial folds")
    cbar = fig.colorbar(image_fold, ax=ax_fold, fraction=0.035, pad=0.025)
    cbar.set_label("Conditional loss change [%]")
    return _save(fig, "Figure_10_ungauged_attribute_importance", output_dir)


# ---------------------------------------------------------------------------
# Figure 11: exact grouped Shapley historical-input attribution


def _history_window_index(name: str, token_count: int) -> np.ndarray:
    block = {"hourly": 1, "six_hourly": 6, "daily": 24}[name]
    age_end = np.arange(token_count - 1, -1, -1, dtype=int) * block
    result = np.full(token_count, -1, dtype=int)
    for index, (start, stop, _) in enumerate(LAG_WINDOWS):
        result[(age_end >= start) & (age_end < stop)] = index
    if (result < 0).any():
        raise ValueError(f"{name} tokens do not map completely to the lag windows")
    return result


def _coalition_inputs(inputs: Mapping[str, Any], coalition: int) -> dict[str, Any]:
    output = _clone_inputs(inputs)
    histories = output["history_by_frequency"]
    for name, values in histories.items():
        groups = _history_window_index(name, int(values.shape[1]))
        for window in range(len(LAG_WINDOWS)):
            if not coalition & (1 << window):
                mask = torch.as_tensor(groups == window, device=values.device)
                values[:, mask, :] = 0.0
    return output


def _exact_shapley(coalition_values: np.ndarray) -> np.ndarray:
    """Return exact six-player Shapley values from all 64 coalition outputs."""

    n_players = len(LAG_WINDOWS)
    if coalition_values.shape[0] != 2**n_players:
        raise ValueError("coalition_values must start with all 64 coalitions")
    shapley = np.zeros((n_players, *coalition_values.shape[1:]), dtype=np.float64)
    factorial = math.factorial
    denominator = factorial(n_players)
    for player in range(n_players):
        for coalition in range(2**n_players):
            if coalition & (1 << player):
                continue
            size = int(coalition.bit_count())
            weight = factorial(size) * factorial(n_players - size - 1) / denominator
            shapley[player] += weight * (
                coalition_values[coalition | (1 << player)] - coalition_values[coalition]
            )
    return shapley


def build_memory_shapley_cache(
    *,
    camels_root: str | Path = DEFAULT_CAMELSH,
    checkpoint_root: str | Path = DEFAULT_CHECKPOINTS,
    cache_dir: str | Path = DEFAULT_CACHE,
    seed: int = 110,
    basins_per_fold: int = 8,
    device: str | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Compute exact grouped Shapley values for six physical lag windows.

    Eight basins per spatial fold are sampled for each mode by default.  The
    gauged rows use the one national gauged checkpoint while retaining the
    fold label solely for geographically balanced diagnostic sampling; the
    ungauged rows use the matching held-out checkpoint for each fold.
    """

    if basins_per_fold <= 0:
        raise ValueError("basins_per_fold must be positive")
    cache = Path(cache_dir).expanduser().resolve()
    values_path = cache / "figure11_memory_shapley.parquet"
    metadata_path = cache / "figure11_memory_shapley_metadata.json"
    _, cohort_set, cohort_hash = _analysis_cohort()
    expected = {
        "schema_version": 4,
        "seed": seed,
        "basins_per_fold": basins_per_fold,
        "lag_windows": [list(window) for window in LAG_WINDOWS],
        "target": "gauged and held-out ungauged 2015-2025 diagnostic samples",
        "issue_stride_hours": DIAGNOSTIC_ISSUE_STRIDE_HOURS,
        "issue_lattice": "daily",
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": cohort_hash,
    }
    if not force and values_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if all(metadata.get(key) == value for key, value in expected.items()):
            values = _validate_cohort_subset(
                pd.read_parquet(values_path),
                context="memory Shapley cache",
            )
            if set(values["gauge_mode"].astype(str)) != {"gauged", "ungauged"}:
                raise ValueError("memory Shapley cache requires both gauge modes")
            return values

    project = PROJECT_ROOT
    camels = Path(camels_root).expanduser().resolve()
    checkpoints = Path(checkpoint_root).expanduser().resolve()
    manifest = _load_manifest(project)
    attributes = load_camels_v2_attributes(camels, manifest.station_id)
    runtime = _device(device)
    rows: list[pd.DataFrame] = []
    maximum_efficiency_error = 0.0
    samples_by_mode_fold: dict[str, int] = {}

    for gauge_mode in ("ungauged", "gauged"):
        gauged_pool = (
            [
                station
                for station in _test_station_ids(
                    manifest,
                    gauge_mode="gauged",
                    held_out_fold=None,
                )
                if station in cohort_set
            ]
            if gauge_mode == "gauged"
            else []
        )
        for fold in range(10):
            held_out_fold = fold if gauge_mode == "ungauged" else None
            directory = _checkpoint_directory(
                checkpoints,
                gauge_mode=gauge_mode,
                held_out_fold=held_out_fold,
                seed=seed,
            )
            model, scaler, run, _ = _load_checkpoint_model(
                directory,
                gauge_mode=gauge_mode,
                held_out_fold=held_out_fold,
                device=runtime,
            )
            model.eval()
            if gauge_mode == "ungauged":
                stations = [
                    station
                    for station in _test_station_ids(
                        manifest,
                        gauge_mode="ungauged",
                        held_out_fold=fold,
                    )
                    if station in cohort_set
                ]
            else:
                fold_members = set(
                    manifest.loc[manifest.spatial_fold.eq(fold), "station_id"]
                )
                stations = [station for station in gauged_pool if station in fold_members]
            if not stations:
                raise ValueError(f"canonical analysis cohort has no basins in fold {fold}")
            rng = np.random.default_rng(seed + fold + (100_000 if gauge_mode == "gauged" else 0))
            selected = sorted(
                rng.choice(
                    stations,
                    size=min(basins_per_fold, len(stations)),
                    replace=False,
                ).tolist()
            )
            store = HESSStationStore.from_camels_h(
                camels, selected, scaler=scaler, static_attributes=attributes
            )
            minimum_history = (
                float(
                    run.get("development_run", {}).get(
                        "minimum_gauged_history_fraction", 0.80
                    )
                )
                if gauge_mode == "gauged"
                else 0.0
            )
            batches = MFGAPBatchFactory(
                store,
                mode=gauge_mode,
                start=HESS_TEMPORAL_SPLITS["test"][0],
                end=HESS_TEMPORAL_SPLITS["test"][1],
                batch_size=len(selected),
                station_ids=selected,
                seed=seed + 1009 * fold + (100_000 if gauge_mode == "gauged" else 0),
                shuffle=True,
                samples_per_epoch=len(selected),
                stride_hours=DIAGNOSTIC_ISSUE_STRIDE_HOURS,
                minimum_flow_history_fraction=minimum_history,
                allow_observed_future_forcing=True,
            )
            batch = next(iter(batches(0)))
            inputs = prepare_mfgap_inputs(
                model, batch, gauge_mode=gauge_mode, device=runtime
            )
            median_index = model.config.quantiles.index(0.5)
            sample_count = int(batch["target"].shape[0])
            coalition_values = np.empty(
                (2 ** len(LAG_WINDOWS), sample_count, len(DIRECT_LEAD_HOURS)),
                dtype=np.float64,
            )
            with torch.inference_mode():
                for coalition in range(2 ** len(LAG_WINDOWS)):
                    prediction = model(**_coalition_inputs(inputs, coalition))
                    coalition_values[coalition] = (
                        prediction[:, :, median_index].detach().cpu().numpy()
                    )
            shapley = _exact_shapley(coalition_values)
            reconstructed = coalition_values[0] + shapley.sum(axis=0)
            maximum_efficiency_error = max(
                maximum_efficiency_error,
                float(np.max(np.abs(reconstructed - coalition_values[-1]))),
            )
            station_values, issue_values = _provenance(batch, store)
            samples_by_mode_fold[f"{gauge_mode}_fold_{fold}"] = len(station_values)
            target = batch["target"].detach().cpu().numpy().astype(np.float64)
            target_mask = batch["target_mask"].detach().cpu().numpy().astype(bool)
            for sample_index, (station, issue) in enumerate(
                zip(station_values, issue_values, strict=True)
            ):
                for window_index, (_, _, label) in enumerate(LAG_WINDOWS):
                    rows.append(
                        pd.DataFrame(
                            {
                                "gauge_mode": gauge_mode,
                                "fold": fold,
                                "station_id": station,
                                "issue_time": pd.Timestamp(issue),
                                "lead_hours": DIRECT_LEAD_HOURS,
                                "window_index": window_index,
                                "lag_window": label,
                                "shapley_prediction": shapley[
                                    window_index, sample_index
                                ],
                                "target_standardized": target[sample_index],
                                "target_valid": target_mask[sample_index],
                                "empty_prediction": coalition_values[0, sample_index],
                                "full_prediction": coalition_values[-1, sample_index],
                            }
                        )
                    )
            print(
                f"Figure 11 cache: {gauge_mode}, fold {fold}, "
                f"{len(station_values)} basins, 64 coalitions",
                flush=True,
            )
            del model, batches, store
            if runtime.type == "mps":
                torch.mps.empty_cache()
            elif runtime.type == "cuda":
                torch.cuda.empty_cache()

    values = _validate_cohort_subset(
        pd.concat(rows, ignore_index=True),
        context="memory Shapley cache",
    )
    if set(values["gauge_mode"].astype(str)) != {"gauged", "ungauged"}:
        raise ValueError("memory Shapley cache requires both gauge modes")
    cache.mkdir(parents=True, exist_ok=True)
    values.to_parquet(values_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                **expected,
                "device": str(runtime),
                "n_sampled_basins_by_mode": {
                    str(mode): int(group.station_id.nunique())
                    for mode, group in values.groupby("gauge_mode", observed=True)
                },
                "samples_by_mode_fold": samples_by_mode_fold,
                "sampling_frame": (
                    "seeded basin sample drawn independently within each frozen fold "
                    "of the canonical analysis cohort"
                ),
                "n_rows": int(len(values)),
                "coalitions_per_mode_fold": 64,
                "maximum_shapley_efficiency_error": maximum_efficiency_error,
                "value_function": "raw median prediction in standardized specific-discharge space",
                "missing_player_intervention": "zero standardized anomalies across all overlapping frequency branches; masks retained",
                "fixed_inputs": "future observed NLDAS forcing, static attributes, gauge state",
                "interpretation": "predictive grouped attribution, not causality",
            },
            indent=2,
        )
    )
    return values


def plot_figure_11(
    shapley_values: pd.DataFrame | None = None,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT,
) -> tuple[Path, Path]:
    """Plot grouped-Shapley historical-input attribution and additivity."""

    data = build_memory_shapley_cache() if shapley_values is None else shapley_values.copy()
    data = _validate_cohort_subset(data, context="Figure 11 memory Shapley values")
    data = data.loc[data.target_valid.astype(bool)].copy()
    if data.empty:
        raise ValueError("memory Shapley cache has no valid targets")
    if set(data.gauge_mode.astype(str)) != {"gauged", "ungauged"}:
        raise ValueError("memory Shapley cache must contain both gauge modes")
    data["absolute"] = data.shapley_prediction.abs()

    shares_by_mode: dict[str, pd.DataFrame] = {}
    for mode in ("ungauged", "gauged"):
        subset = data.loc[data.gauge_mode.eq(mode)]
        mean_absolute = (
            subset.groupby(["window_index", "lead_hours"], observed=True)
            .absolute.mean()
            .unstack()
            .reindex(index=range(len(LAG_WINDOWS)), columns=DIRECT_LEAD_HOURS)
        )
        shares_by_mode[mode] = 100.0 * mean_absolute / mean_absolute.sum(axis=0)

    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.35, 5.95), constrained_layout=True)
    positions = [DIRECT_LEAD_HOURS.index(value) for value in (1, 24, 48, 120, 240)]
    vmax = max(
        float(np.nanpercentile(shares_by_mode[mode].to_numpy(), 98))
        for mode in shares_by_mode
    )
    images = []
    for ax, mode, letter, title in (
        (axes[0, 0], "ungauged", "a", "Ungauged shares"),
        (axes[0, 1], "gauged", "b", "Gauged shares"),
    ):
        image = ax.imshow(
            shares_by_mode[mode],
            aspect="auto",
            cmap=WARM_CMAP,
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        images.append(image)
        ax.set_xticks(positions, [1, 24, 48, 120, 240])
        ax.set_yticks(
            np.arange(len(LAG_WINDOWS)),
            [window[2] for window in LAG_WINDOWS] if mode == "ungauged" else [],
        )
        ax.set_xlabel("Forecast lead [h]")
        ax.set_ylabel("Historical-input lag" if mode == "ungauged" else "")
        _panel(ax, letter, title)
    cbar = fig.colorbar(images[0], ax=axes[0, :2], fraction=0.028, pad=0.025)
    cbar.set_label("Share of |historical-input attribution| [%]")

    ax = axes[0, 2]
    lag_midpoint_days = np.asarray(
        [math.sqrt(max(start, 1) * stop) / 24.0 for start, stop, _ in LAG_WINDOWS]
    )
    for mode, label, color, linestyle in (
        ("gauged", "Gauged", GAUGED_COLOR, "-"),
        ("ungauged", "Ungauged", UNGAUGED_COLOR, "--"),
    ):
        weights = shares_by_mode[mode].to_numpy() / 100.0
        effective = np.exp(
            (weights * np.log(lag_midpoint_days[:, None])).sum(axis=0)
        )
        ax.plot(
            DIRECT_LEAD_HOURS,
            effective,
            color=color,
            ls=linestyle,
            lw=1.7,
            label=label,
        )
    _lead_background(ax)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 3, 7, 30, 90], ["0.5", "1", "3", "7", "30", "90"])
    ax.set_xlabel("Forecast lead [h]")
    ax.set_ylabel("Attribution-weighted lag [days]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "c", "Attribution-weighted historical lag")
    ax.legend(frameon=False, loc="best")

    # Define the high-flow regime separately for every mode and lead so a
    # cross-lead scale does not determine the upper-quartile classification.
    sample_keys = ["gauge_mode", "station_id", "issue_time", "lead_hours"]
    sample_targets = data.drop_duplicates(sample_keys)[
        [*sample_keys, "target_standardized"]
    ]
    thresholds = (
        sample_targets.groupby(["gauge_mode", "lead_hours"], observed=True)
        .target_standardized.quantile(0.75)
    )
    threshold_lookup = pd.MultiIndex.from_frame(data[["gauge_mode", "lead_hours"]]).map(thresholds)
    data["high_flow"] = data.target_standardized.to_numpy() > np.asarray(threshold_lookup, dtype=float)

    for ax, mode, letter, title in (
        (axes[1, 0], "ungauged", "d", "Ungauged model"),
        (axes[1, 1], "gauged", "e", "Gauged model"),
    ):
        subset = data.loc[data.gauge_mode.eq(mode)]
        regime = (
            subset.groupby(["high_flow", "window_index"], observed=True)
            .shapley_prediction.mean()
            .unstack()
            .reindex(index=[False, True], columns=range(len(LAG_WINDOWS)))
        )
        y = np.arange(len(LAG_WINDOWS))
        height = 0.34
        ax.barh(
            y - height / 2,
            regime.loc[False],
            height=height,
            color=COLORS["sand"],
            label="Target ≤ Q75",
        )
        ax.barh(
            y + height / 2,
            regime.loc[True],
            height=height,
            color=MFQ_COLOR,
            label="Target > Q75",
        )
        ax.axvline(0, color=COLORS["warm_grey"], lw=0.75)
        ax.set_yticks(
            y,
            [window[2] for window in LAG_WINDOWS] if mode == "ungauged" else [],
        )
        ax.invert_yaxis()
        ax.set_xlabel("Mean signed contribution [-]")
        ax.set_ylabel("Historical-input lag" if mode == "ungauged" else "")
        _tidy(ax, grid_axis="x")
        _panel(ax, letter, title)
    axes[1, 0].legend(frameon=False, loc="best")

    ax = axes[1, 2]
    unique_keys = ["gauge_mode", "station_id", "issue_time", "lead_hours"]
    unique = data.drop_duplicates(unique_keys).set_index(unique_keys)
    summed = data.groupby(unique_keys, observed=True).shapley_prediction.sum()
    reconstruction = unique.empty_prediction + summed
    # Groupby returns a sorted MultiIndex; explicitly align the full-history
    # series before converting to plotting arrays.
    full = unique.full_prediction.reindex(reconstruction.index)
    low = float(min(reconstruction.min(), full.min()))
    high = float(max(reconstruction.max(), full.max()))
    for mode, color, marker in (
        ("gauged", GAUGED_COLOR, "o"),
        ("ungauged", UNGAUGED_COLOR, "^"),
    ):
        keep = full.index.get_level_values("gauge_mode") == mode
        ax.scatter(
            full.loc[keep],
            reconstruction.loc[keep],
            s=7,
            alpha=0.28,
            color=color,
            marker=marker,
            edgecolor="none",
            label=mode.capitalize(),
        )
    ax.plot([low, high], [low, high], color=INK, lw=0.8, ls="--")
    error = float(np.max(np.abs(reconstruction - full)))
    ax.text(
        0.04,
        0.95,
        f"max |closure| = {error:.2e}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        bbox={"facecolor": "white", "edgecolor": COLORS["light_grey"], "pad": 2.0},
    )
    ax.set_xlabel("Full historical-input prediction [-]")
    ax.set_ylabel("Reference input + attribution sum [-]")
    _tidy(ax, grid_axis="both")
    _panel(ax, "f", "Grouped-Shapley additivity")
    ax.legend(frameon=False, loc="lower right")
    return _save(fig, "Figure_11_predictive_memory_shapley", output_dir)


__all__ = [
    "LAG_WINDOWS",
    "apply_style",
    "build_attribute_importance_cache",
    "build_flood_frequency_cache",
    "build_memory_shapley_cache",
    "build_q95_brier_cache",
    "load_probabilistic_metrics",
    "plot_figure_08",
    "plot_figure_09",
    "plot_figure_10",
    "plot_figure_11",
]
