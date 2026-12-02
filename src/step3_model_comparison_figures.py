"""Publication figures for the Step 3 MFQ-X versus MF-LSTM comparison.

The module turns the frozen Step 2 test artifacts into a reproducible visual
story.  Every deterministic comparison uses the exact MFQ-X/MF-LSTM common
support table.  Positive paired differences always mean that MFQ-X is
better, including the error metrics where the sign is reversed.

The command-line entry point writes vector PDF and high-resolution PNG files,
plus a machine-readable figure manifest and a compact findings summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .paths import CAMELSH_ROOT, STATE_BOUNDARY

from .analysis_cohort import load_analysis_cohort
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from .figure_style import (
    COLORS,
    DIVERGING_CMAP,
    ECOREGION_LABELS,
    ECOREGION_ORDER,
    MODE_COLORS,
    MODEL_COLORS,
    WARM_CMAP,
    apply_reference_style,
    clean_axis,
    lead_background,
    panel_title,
    warm_samples,
)
from .step2_lstm_data import DIRECT_LEAD_HOURS, load_camels_v2_attributes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "Results"
DEFAULT_CAMELSH_ROOT = CAMELSH_ROOT
DEFAULT_STATE_SHAPEFILE = STATE_BOUNDARY

MFGAP_COLOR = MODEL_COLORS["MFQ-X"]
LSTM_COLOR = MODEL_COLORS["MF-LSTM"]
GAUGED_COLOR = MODE_COLORS["gauged"]
UNGAUGED_COLOR = MODE_COLORS["ungauged"]
POSITIVE_COLOR = COLORS["terracotta"]
NEGATIVE_COLOR = COLORS["blue"]
NEUTRAL_COLOR = COLORS["pale_grey"]
GRID_COLOR = COLORS["grid"]
TEXT_COLOR = COLORS["ink"]

PROTOCOL_CAVEAT = (
    "The test uses observed NLDAS forcing; MFQ-X is evaluated at daily issue "
    "times, and the ungauged MF-LSTM is a one-step observed-forcing hindcast "
    "reused across nominal lead labels."
)

REPRESENTATIVE_LEADS = (1, 24, 120, 240)
MAP_LEADS = (1, 24, 240)
DAILY_ISSUE_STRIDE_HOURS = 24
DAILY_COMPLETE_HORIZON_ISSUES_PER_BASIN_LEAD = 4_008

METRIC_META: dict[str, dict[str, str]] = {
    "nse": {
        "label": "NSE [-]",
        "mfgap": "mfgap_nse",
        "lstm": "lstm_nse",
        "gain": "mfgap_minus_lstm_nse",
        "gain_label": r"$\Delta$NSE [-]",
    },
    "kge": {
        "label": "KGE [-]",
        "mfgap": "mfgap_kge",
        "lstm": "lstm_kge",
        "gain": "mfgap_minus_lstm_kge",
        "gain_label": r"$\Delta$KGE [-]",
    },
    "rmse_mm_h": {
        "label": r"RMSE [mm h$^{-1}$]",
        "mfgap": "mfgap_rmse_mm_h",
        "lstm": "lstm_rmse_mm_h",
        "gain": "lstm_minus_mfgap_rmse_mm_h",
        "gain_label": "RMSE reduction [%]",
    },
    "mae_mm_h": {
        "label": r"MAE [mm h$^{-1}$]",
        "mfgap": "mfgap_mae_mm_h",
        "lstm": "lstm_mae_mm_h",
        "gain": "lstm_minus_mfgap_mae_mm_h",
        "gain_label": "MAE reduction [%]",
    },
}

ATTRIBUTE_META: tuple[tuple[str, str, bool], ...] = (
    ("aridity", "Aridity", False),
    ("frac_snow", "Snow fraction", False),
    ("area_gages2", "Drainage area", True),
    ("elev_mean", "Mean elevation", False),
    ("frac_forest", "Forest fraction", False),
    ("slope_mean", "Mean slope", False),
)


@dataclass(frozen=True)
class Step3Data:
    """Validated inputs used by all Step 3 figures."""

    calibrated: pd.DataFrame
    raw: pd.DataFrame
    probabilistic_calibrated: pd.DataFrame
    metadata: pd.DataFrame
    attributes: pd.DataFrame
    folds: pd.DataFrame
    calibrated_gate: pd.DataFrame
    raw_gate: pd.DataFrame


@dataclass(frozen=True)
class FigureRecord:
    """One manifest row describing a generated figure."""

    figure_id: str
    filename_stem: str
    title: str
    scientific_question: str
    caption: str
    key_message: str
    png_path: str
    pdf_path: str


def normalize_station_id(value: Any) -> str:
    """Return a zero-padded eight-digit station identifier."""

    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"Invalid station identifier: {value!r}")
    return text.zfill(8)


def apply_paper_style() -> None:
    """Apply the shared reference-paper style."""

    apply_reference_style()


def _read_csv(path: Path, *, station_id: bool = False) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required Step 3 input does not exist: {path}")
    dtype = {"station_id": "string"} if station_id else None
    frame = pd.read_csv(path, dtype=dtype)
    if station_id and "station_id" in frame:
        frame["station_id"] = frame["station_id"].map(normalize_station_id)
    return frame


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_frozen_test_manifest(results_dir: Path) -> dict[str, Any]:
    """Verify the frozen-test protocol and hashes of every Step 3 score input."""

    path = results_dir / "step2_test_freeze.json"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen-test manifest does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "evaluation_schedule_amended_after_initial_freeze":
        raise ValueError(
            "The Step 2 manifest does not record the amended daily evaluation schedule."
        )
    if payload.get("original_freeze_status") != "frozen_before_test_evaluation":
        raise ValueError("The Step 2 protocol was not frozen before test evaluation.")
    if payload.get("test_evaluation_status") != "complete_daily_schedule":
        raise ValueError("The daily Step 2 test evaluation is not complete.")
    if int(payload.get("issue_stride_hours", -1)) != DAILY_ISSUE_STRIDE_HOURS:
        raise ValueError("Step 3 figures require one forecast issue every 24 hours.")
    schedule = payload.get("test_evaluation_schedule", {})
    if (
        schedule.get("cadence") != "daily"
        or int(schedule.get("issue_stride_hours", -1))
        != DAILY_ISSUE_STRIDE_HOURS
    ):
        raise ValueError("The frozen-test schedule is not the required daily issue grid.")
    amendment = payload.get("evaluation_schedule_amendment", {})
    if (
        int(amendment.get("issue_stride_hours", -1))
        != DAILY_ISSUE_STRIDE_HOURS
        or amendment.get("test_predictions_recomputed") is not True
        or amendment.get("validation_calibrators_refit") is not True
    ):
        raise ValueError(
            "The daily evaluation amendment is incomplete or lacks recomputation provenance."
        )
    if tuple(payload.get("lead_hours", ())) != tuple(DIRECT_LEAD_HOURS):
        raise ValueError("Frozen-test lead lattice does not match the requested 39 leads.")
    expected_splits = {
        "train": ["1980-01-01T00", "2005-12-31T23"],
        "validation": ["2006-01-01T00", "2014-12-31T23"],
        "test": ["2015-01-01T00", "2025-12-31T23"],
    }
    if payload.get("temporal_splits") != expected_splits:
        raise ValueError("Frozen-test temporal splits do not match the Step 3 design.")

    artifacts = payload.get("mfgap_test_artifacts", {})
    required = {
        "raw_common_support_metrics": "step2_mfgap_lstm_common_support_metrics.csv",
        "calibrated_common_support_metrics": "step2_mfgap_calibrated_lstm_common_support_metrics.csv",
        "calibrated_probabilistic_per_basin": "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv",
        "raw_gate_csv": "step2_mfgap_lstm_test_gate.csv",
        "calibrated_gate_csv": "step2_mfgap_calibrated_lstm_test_gate.csv",
    }
    for key, filename in required.items():
        declared = artifacts.get(key)
        declared_hash = artifacts.get(f"{key}_sha256")
        if not declared or Path(declared).name != filename or not declared_hash:
            raise ValueError(f"Frozen-test manifest is missing a valid {key} declaration.")
        artifact_path = results_dir / filename
        observed_hash = _sha256(artifact_path)
        if observed_hash != declared_hash:
            raise ValueError(
                f"Frozen-test hash mismatch for {filename}: "
                f"expected {declared_hash}, observed {observed_hash}."
            )
    return payload


def _validate_positive_integer_column(frame: pd.DataFrame, column: str, *, name: str) -> None:
    numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric <= 0).any() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError(f"{name}.{column} must contain positive integers.")


def validate_common_support(frame: pd.DataFrame, *, name: str) -> None:
    """Validate the lead lattice and uniqueness of a common-support table."""

    required = {
        "gauge_mode",
        "station_id",
        "lead_hours",
        "n",
        "mfgap_nse",
        "lstm_nse",
        "mfgap_kge",
        "lstm_kge",
        "mfgap_rmse_mm_h",
        "lstm_rmse_mm_h",
        "mfgap_mae_mm_h",
        "lstm_mae_mm_h",
        "mfgap_minus_lstm_nse",
        "mfgap_minus_lstm_kge",
        "lstm_minus_mfgap_rmse_mm_h",
        "lstm_minus_mfgap_mae_mm_h",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")
    duplicates = frame.duplicated(["gauge_mode", "station_id", "lead_hours"])
    if duplicates.any():
        example = frame.loc[duplicates, ["gauge_mode", "station_id", "lead_hours"]].iloc[0]
        raise ValueError(f"{name} has duplicate comparison cells: {example.to_dict()}")
    modes = set(frame["gauge_mode"].astype(str).unique())
    if modes != {"gauged", "ungauged"}:
        raise ValueError(f"{name} must contain exactly gauged and ungauged modes; found {sorted(modes)}")
    lead_values = pd.to_numeric(frame["lead_hours"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(lead_values).all() or not np.equal(lead_values, np.floor(lead_values)).all():
        raise ValueError(f"{name}.lead_hours must contain finite integer values.")
    _validate_positive_integer_column(frame, "n", name=name)
    expected = set(DIRECT_LEAD_HOURS)
    for mode, group in frame.groupby("gauge_mode", observed=True):
        actual = set(group["lead_hours"].unique())
        if actual != expected:
            raise ValueError(
                f"{name}/{mode} lead lattice mismatch; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )
        station_counts = group.groupby("station_id", observed=True)["lead_hours"].nunique()
        incomplete = station_counts.loc[station_counts != len(DIRECT_LEAD_HOURS)]
        if not incomplete.empty:
            raise ValueError(
                f"{name}/{mode} is not a complete station-by-lead panel; "
                f"example={incomplete.index[0]} has {int(incomplete.iloc[0])} leads."
            )
    numeric_columns = list(required - {"gauge_mode", "station_id"})
    if not np.isfinite(frame[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains non-finite comparison values.")
    oriented = {
        "mfgap_minus_lstm_nse": frame["mfgap_nse"] - frame["lstm_nse"],
        "mfgap_minus_lstm_kge": frame["mfgap_kge"] - frame["lstm_kge"],
        "lstm_minus_mfgap_rmse_mm_h": frame["lstm_rmse_mm_h"] - frame["mfgap_rmse_mm_h"],
        "lstm_minus_mfgap_mae_mm_h": frame["lstm_mae_mm_h"] - frame["mfgap_mae_mm_h"],
    }
    for column, expected_values in oriented.items():
        if not np.allclose(frame[column], expected_values, rtol=1e-8, atol=1e-10):
            raise ValueError(f"{name}.{column} is inconsistent with the paired model metrics.")


def _validate_probabilistic_metrics(
    frame: pd.DataFrame,
    comparison_keys: pd.DataFrame,
) -> None:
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
        raise ValueError(f"Probabilistic metrics are missing columns: {missing}")
    if set(frame["gauge_mode"].astype(str).unique()) != {"gauged", "ungauged"}:
        raise ValueError("Probabilistic metrics must contain gauged and ungauged modes.")
    if frame.duplicated(["gauge_mode", "station_id", "lead_hours"]).any():
        raise ValueError("Probabilistic metrics contain duplicate basin-lead cells.")
    lead_values = pd.to_numeric(frame["lead_hours"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(lead_values).all() or not np.equal(lead_values, np.floor(lead_values)).all():
        raise ValueError("Probabilistic lead_hours must contain finite integer values.")
    _validate_positive_integer_column(frame, "n", name="probabilistic")
    metric_columns = sorted(required - {"gauge_mode", "station_id", "lead_hours", "n"})
    if not np.isfinite(frame[metric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Probabilistic metrics contain non-finite values.")
    for coverage in ("coverage_50", "coverage_90"):
        if not frame[coverage].between(0, 1, inclusive="both").all():
            raise ValueError(f"{coverage} must lie between zero and one.")
    for width in ("mean_width_50_mm_h", "mean_width_90_mm_h", "mean_crps_mm_h"):
        if (frame[width] < 0).any():
            raise ValueError(f"{width} must be nonnegative.")
    keys = frame[["gauge_mode", "station_id", "lead_hours"]].sort_values(
        ["gauge_mode", "station_id", "lead_hours"]
    ).reset_index(drop=True)
    expected_keys = comparison_keys.sort_values(
        ["gauge_mode", "station_id", "lead_hours"]
    ).reset_index(drop=True)
    if not keys.equals(expected_keys):
        raise ValueError("Probabilistic and deterministic comparison basin-lead keys differ.")


def _validate_gate_table(gates: pd.DataFrame, comparison: pd.DataFrame, *, name: str) -> None:
    required = {"gauge_mode", "metric", "n_passed_cells", "bootstrap_status"}
    missing = sorted(required.difference(gates.columns))
    if missing:
        raise ValueError(f"{name} gate table is missing columns: {missing}")
    expected_cells = {(mode, metric) for mode in ("gauged", "ungauged") for metric in METRIC_META}
    observed_cells = set(zip(gates["gauge_mode"], gates["metric"], strict=True))
    if observed_cells != expected_cells or gates.duplicated(["gauge_mode", "metric"]).any():
        raise ValueError(f"{name} gate table must contain one row for each mode-metric family.")
    for _, row in gates.iterrows():
        subset = comparison.loc[comparison["gauge_mode"] == row["gauge_mode"]]
        gain_column = METRIC_META[str(row["metric"])]["gain"]
        medians = subset.groupby("lead_hours", observed=True)[gain_column].median()
        recomputed = int((medians > 0).sum())
        if int(row["n_passed_cells"]) != recomputed:
            raise ValueError(
                f"{name} gate count mismatch for {row['gauge_mode']}/{row['metric']}: "
                f"stored={int(row['n_passed_cells'])}, recomputed={recomputed}."
            )


def load_step3_data(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
) -> Step3Data:
    """Load and validate the retained Step 2 comparison artifacts."""

    root = Path(results_dir).expanduser().resolve()
    validate_frozen_test_manifest(root)
    calibrated = _read_csv(
        root / "step2_mfgap_calibrated_lstm_common_support_metrics.csv",
        station_id=True,
    )
    raw = _read_csv(
        root / "step2_mfgap_lstm_common_support_metrics.csv",
        station_id=True,
    )
    for name, frame in (("calibrated", calibrated), ("raw", raw)):
        if "metric_reportable" in frame:
            frame.drop(frame.index[~frame["metric_reportable"].astype(bool)], inplace=True)
        validate_common_support(frame, name=name)

    key_columns = ["gauge_mode", "station_id", "lead_hours", "n"]
    calibrated_keys = calibrated[key_columns].sort_values(key_columns[:3]).reset_index(drop=True)
    raw_keys = raw[key_columns].sort_values(key_columns[:3]).reset_index(drop=True)
    if not calibrated_keys.equals(raw_keys):
        raise ValueError("Raw and calibrated comparison tables do not share identical keys and support counts.")

    probabilistic = _read_csv(
        root / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv",
        station_id=True,
    )
    if "metric_reportable" in probabilistic:
        probabilistic = probabilistic.loc[
            probabilistic["metric_reportable"].astype(bool)
        ].copy()

    metadata = _read_csv(root / "step1_selected_basins.csv", station_id=True)
    cohort = load_analysis_cohort(root)
    canonical_ids = set(cohort["station_id"].astype(str))
    folds = cohort[["station_id", "spatial_fold"]].copy()

    for name, frame in (
        ("calibrated", calibrated),
        ("raw", raw),
        ("probabilistic", probabilistic),
    ):
        for mode in ("gauged", "ungauged"):
            observed_ids = set(
                frame.loc[frame["gauge_mode"].eq(mode), "station_id"].astype(str)
            )
            if observed_ids != canonical_ids:
                missing = sorted(canonical_ids.difference(observed_ids))
                extra = sorted(observed_ids.difference(canonical_ids))
                raise ValueError(
                    f"{name} {mode} basin support differs from the canonical "
                    f"503-basin cohort; missing={missing[:10]}, extra={extra[:10]}"
                )
    metadata = metadata.loc[metadata["station_id"].isin(canonical_ids)].copy()

    ids = sorted(set(calibrated["station_id"]).union(probabilistic["station_id"]))
    attributes = load_camels_v2_attributes(
        Path(camels_root).expanduser().resolve(),
        ids,
        attribute_names=[item[0] for item in ATTRIBUTE_META],
    ).reset_index()
    attributes["station_id"] = attributes["station_id"].map(normalize_station_id)

    calibrated_gate = _read_csv(root / "step2_mfgap_calibrated_lstm_test_gate.csv")
    raw_gate = _read_csv(root / "step2_mfgap_lstm_test_gate.csv")

    metadata_ids = set(metadata["station_id"])
    missing_metadata = sorted(set(ids).difference(metadata_ids))
    if missing_metadata:
        raise ValueError(f"Selected-basin metadata are missing stations: {missing_metadata[:10]}")

    comparison_key_frame = calibrated[["gauge_mode", "station_id", "lead_hours"]]
    _validate_probabilistic_metrics(probabilistic, comparison_key_frame)
    _validate_gate_table(calibrated_gate, calibrated, name="calibrated")
    _validate_gate_table(raw_gate, raw, name="raw")

    return Step3Data(
        calibrated=calibrated,
        raw=raw,
        probabilistic_calibrated=probabilistic,
        metadata=metadata,
        attributes=attributes,
        folds=folds,
        calibrated_gate=calibrated_gate,
        raw_gate=raw_gate,
    )


def _panel_title(ax: mpl.axes.Axes, letter: str, title: str) -> None:
    panel_title(ax, letter, title)


def _lead_background(ax: mpl.axes.Axes, *, labels: bool = False) -> None:
    lead_background(ax, labels=labels)


def _tidy_axis(ax: mpl.axes.Axes, *, grid: str = "y") -> None:
    clean_axis(ax, grid_axis=grid)


def _quantiles_by_lead(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    result = (
        frame.groupby("lead_hours", observed=True)[column]
        .quantile([0.25, 0.5, 0.75])
        .unstack()
        .rename(columns={0.25: "q25", 0.5: "median", 0.75: "q75"})
        .reset_index()
        .sort_values("lead_hours")
    )
    return result


def paired_improvement(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Return basin-level improvement with positive values favoring MFQ-X."""

    if metric not in METRIC_META:
        raise KeyError(f"Unknown metric: {metric}")
    meta = METRIC_META[metric]
    gain = frame[meta["gain"]].astype(float)
    if metric in {"rmse_mm_h", "mae_mm_h"}:
        denominator = frame[meta["lstm"]].astype(float).abs()
        gain = 100.0 * gain / denominator.where(denominator > np.finfo(float).eps)
    return gain


def _summarize_gain(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    working = frame[["lead_hours"]].copy()
    working["gain"] = paired_improvement(frame, metric)
    return _quantiles_by_lead(working, "gain")


def _save_figure(
    fig: mpl.figure.Figure,
    output_dir: Path,
    stem: str,
    *,
    png_dpi: int,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    common = {"bbox_inches": "tight", "facecolor": "white"}
    fig.savefig(
        png,
        dpi=png_dpi,
        metadata={"Software": "Step 3 model-comparison pipeline"},
        **common,
    )
    fig.savefig(
        pdf,
        metadata={
            "Title": stem,
            "Author": "MFQ-X model-comparison pipeline",
            "Subject": "Frozen 2015-2025 exact-common-support comparison",
        },
        **common,
    )
    plt.close(fig)
    return png, pdf


def _record(
    figure_id: str,
    stem: str,
    title: str,
    question: str,
    caption: str,
    key_message: str,
    paths: tuple[Path, Path],
) -> FigureRecord:
    png, pdf = paths
    def portable(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(resolved)

    return FigureRecord(
        figure_id=figure_id,
        filename_stem=stem,
        title=title,
        scientific_question=question,
        caption=caption,
        key_message=key_message,
        png_path=portable(png),
        pdf_path=portable(pdf),
    )


def figure_1_experiment_overview(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot the temporal design, lead lattice, and headline NSE curves."""

    apply_paper_style()
    fig = plt.figure(figsize=(7.1, 5.25), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[0.72, 1.25])
    ax_timeline = fig.add_subplot(grid[0, 0])
    ax_leads = fig.add_subplot(grid[0, 1])
    ax_gauged = fig.add_subplot(grid[1, 0])
    ax_ungauged = fig.add_subplot(grid[1, 1], sharey=ax_gauged)

    periods = [
        (1980, 2005, "Training", COLORS["earth"]),
        (2006, 2014, "Validation", COLORS["ochre"]),
        (2015, 2025, "Test", MFGAP_COLOR),
    ]
    for start, end, label, color in periods:
        ax_timeline.barh(0, end - start + 1, left=start, height=0.42, color=color)
        ax_timeline.text((start + end) / 2, 0, label, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        ax_timeline.text((start + end) / 2, -0.34, f"{start}–{end}", ha="center", va="top", fontsize=6.7)
    ax_timeline.set_xlim(1979, 2026)
    ax_timeline.set_ylim(-0.65, 0.45)
    ax_timeline.set_yticks([])
    ax_timeline.set_xticks([])
    sns.despine(ax=ax_timeline, left=True, bottom=True)
    _panel_title(ax_timeline, "a", "Frozen temporal experiment")

    leads = np.asarray(DIRECT_LEAD_HOURS)
    groups = np.select([leads <= 24, leads <= 120], [2, 1], default=0)
    labels = ["daily: 144–240 h", "mixed: 30–120 h", "hourly: 1–24 h"]
    colors = [COLORS["warm_grey"], COLORS["ochre"], COLORS["terracotta"]]
    for level in (0, 1, 2):
        values = leads[groups == level]
        ax_leads.scatter(values, np.full_like(values, level), s=18, color=colors[level], edgecolor="white", linewidth=0.45, zorder=3)
    ax_leads.set_yticks([0, 1, 2], labels)
    ax_leads.set_xlabel("Forecast lead [h]")
    ax_leads.set_xlim(-3, 245)
    ax_leads.set_xticks([1, 24, 48, 120, 240])
    ax_leads.grid(axis="x", color=GRID_COLOR, ls="-", lw=0.55)
    sns.despine(ax=ax_leads, left=True)
    _panel_title(ax_leads, "b", "Multi-frequency lead lattice (39 leads)")

    for ax, mode, letter, title in (
        (ax_gauged, "gauged", "c", "Gauged forecast"),
        (ax_ungauged, "ungauged", "d", "Ungauged regionalization"),
    ):
        subset = data.calibrated.loc[data.calibrated["gauge_mode"] == mode]
        for column, label, color in (
            ("mfgap_nse", "MFQ-X", MFGAP_COLOR),
            ("lstm_nse", "MF-LSTM", LSTM_COLOR),
        ):
            summary = _quantiles_by_lead(subset, column)
            x = summary["lead_hours"].to_numpy()
            ax.fill_between(x, summary["q25"], summary["q75"], color=color, alpha=0.12, linewidth=0)
            ax.plot(x, summary["median"], color=color, lw=1.7, label=label)
        ax.set_ylim(0.2, 1.01)
        ax.set_xlabel("Forecast lead [h]")
        ax.set_ylabel("Basin-median NSE [-]" if mode == "gauged" else "")
        _lead_background(ax)
        _tidy_axis(ax)
        _panel_title(ax, letter, title)

    handles, labels_legend = ax_gauged.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=2,
        frameon=False,
        handlelength=2.5,
    )
    stem = "step3_f01_experiment_overview"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F1",
        stem,
        "Experiment design and headline NSE",
        "How is the frozen test organized, and how does skill evolve with lead time?",
        "Temporal split and requested lead lattice, followed by basin-median NSE on exact common support. Shading is the interquartile range across basins. " + PROTOCOL_CAVEAT,
        "MFQ-X leads the MF-LSTM median NSE curve in both operating modes; gauged skill decays with lead while ungauged skill is comparatively flat.",
        paths,
    )


def figure_2_paired_advantage(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot signed paired improvement across all leads and four metrics."""

    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.25), sharex=True, constrained_layout=True)
    modes = (("gauged", "Gauged", GAUGED_COLOR, "-"), ("ungauged", "Ungauged", UNGAUGED_COLOR, "--"))
    for letter, (metric, meta), ax in zip(
        string.ascii_lowercase[: len(METRIC_META)],
        METRIC_META.items(),
        axes.flat,
        strict=True,
    ):
        for mode, label, color, linestyle in modes:
            subset = data.calibrated.loc[data.calibrated["gauge_mode"] == mode]
            summary = _summarize_gain(subset, metric)
            x = summary["lead_hours"].to_numpy()
            ax.fill_between(x, summary["q25"], summary["q75"], color=color, alpha=0.10, linewidth=0)
            ax.plot(x, summary["median"], color=color, lw=1.6, ls=linestyle, label=label)
            if metric == "kge" and mode == "gauged":
                failed = summary.loc[summary["median"] <= 0]
                ax.scatter(failed["lead_hours"], failed["median"], marker="v", s=17, color=NEGATIVE_COLOR, zorder=4)
        ax.axhline(0, color=COLORS["ink"], lw=0.75, zorder=2)
        ax.set_ylabel(meta["gain_label"])
        ax.set_xlabel("Forecast lead [h]")
        _lead_background(ax)
        _tidy_axis(ax)
        panel_title = meta["label"] if metric in {"nse", "kge"} else f"{metric.split('_')[0].upper()} reduction"
        _panel_title(ax, letter, panel_title)
    handles = [
        Line2D([0], [0], color=GAUGED_COLOR, lw=1.7, label="Gauged"),
        Line2D([0], [0], color=UNGAUGED_COLOR, lw=1.7, ls="--", label="Ungauged"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor=NEGATIVE_COLOR, markeredgecolor=NEGATIVE_COLOR, label="Gauged median not superior", markersize=5),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=3, frameon=False)
    stem = "step3_f02_paired_advantage"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    favorable_counts: dict[tuple[str, str], int] = {}
    for mode in ("gauged", "ungauged"):
        subset = data.calibrated.loc[data.calibrated["gauge_mode"] == mode]
        for metric in METRIC_META:
            favorable_counts[(mode, metric)] = int(
                (_summarize_gain(subset, metric)["median"] > 0).sum()
            )
    complete_families = sum(value == len(DIRECT_LEAD_HOURS) for value in favorable_counts.values())
    gauged_kge_count = favorable_counts[("gauged", "kge")]
    return _record(
        "F2",
        stem,
        "Paired advantage over the full forecast horizon",
        "Is the advantage consistent across metrics and lead times?",
        "Median paired improvement with basin interquartile ranges. Positive values always favor MFQ-X; RMSE and MAE are percent reductions relative to MF-LSTM. " + PROTOCOL_CAVEAT,
        f"Median gains are positive at all {len(DIRECT_LEAD_HOURS)} leads for {complete_families} of {len(favorable_counts)} condition-metric families; gauged KGE is favorable at {gauged_kge_count} of {len(DIRECT_LEAD_HOURS)} leads after calibration.",
        paths,
    )


def figure_3_basin_distributions(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot robust basin-level percentile ranges for NSE and KGE gains."""

    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.4), constrained_layout=True)
    palette = warm_samples(len(REPRESENTATIVE_LEADS), low=0.18, high=0.82)
    letters = iter(string.ascii_lowercase)
    for row, mode in enumerate(("gauged", "ungauged")):
        for col, metric in enumerate(("nse", "kge")):
            ax = axes[row, col]
            rows: list[pd.DataFrame] = []
            for lead in REPRESENTATIVE_LEADS:
                subset = data.calibrated.loc[
                    (data.calibrated["gauge_mode"] == mode)
                    & (data.calibrated["lead_hours"] == lead)
                ].copy()
                subset["gain"] = paired_improvement(subset, metric)
                subset["lead"] = lead
                rows.append(subset[["lead", "gain"]])
            long = pd.concat(rows, ignore_index=True)
            for index, (lead, color) in enumerate(zip(REPRESENTATIVE_LEADS, palette, strict=True)):
                values = long.loc[long["lead"] == lead, "gain"]
                q025, q10, q25, median, q75, q90, q975 = values.quantile(
                    [0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975]
                )
                ax.hlines(index, q025, q975, color=COLORS["warm_grey"], lw=0.8, zorder=2)
                ax.hlines(index, q10, q90, color=color, lw=3.0, zorder=3)
                ax.hlines(index, q25, q75, color=color, lw=8.5, zorder=4)
                ax.scatter(median, index, s=23, color="white", edgecolor=COLORS["ink"], linewidth=0.7, zorder=5)
                win = 100.0 * (values > 0).mean()
                ax.text(
                    0.985,
                    index,
                    f"{win:.0f}% win",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6.5,
                    color=COLORS["ink"],
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.5},
                )
            ax.axvline(0, color=COLORS["ink"], lw=0.8, ls="--")
            ax.set_yticks(range(len(REPRESENTATIVE_LEADS)), [f"+{lead}" for lead in REPRESENTATIVE_LEADS])
            ax.invert_yaxis()
            ax.set_xlabel(METRIC_META[metric]["gain_label"])
            ax.set_ylabel("Forecast lead [h]")
            _tidy_axis(ax, grid="x")
            _panel_title(ax, next(letters), f"{mode.capitalize()} · {METRIC_META[metric]['label']}")
    distribution_handles = [
        Line2D([0], [0], color=COLORS["warm_grey"], lw=0.8, label="central 95%"),
        Line2D([0], [0], color=COLORS["terracotta"], lw=3.0, label="central 80%"),
        Line2D([0], [0], color=COLORS["terracotta"], lw=8.0, label="interquartile range"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=COLORS["ink"],
            label="median",
            markersize=5,
        ),
    ]
    fig.legend(
        handles=distribution_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=4,
        frameon=False,
    )
    stem = "step3_f03_basin_distributions"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F3",
        stem,
        "Basin-level paired evidence",
        "Do median gains reflect broad basin-level improvements or a few outliers?",
        "Basin-wise MFQ-X minus MF-LSTM skill at representative leads. Thin whiskers span the central 95%, colored lines the central 80%, thick blocks the interquartile range, and white dots the median; win rates use all basins. " + PROTOCOL_CAVEAT,
        "The benefit is heterogeneous across basins. NSE wins are broad, whereas gauged KGE contains a meaningful losing tail at intermediate leads.",
        paths,
    )


def _load_states(path: Path) -> gpd.GeoDataFrame:
    states = gpd.read_file(path)
    if "STUSPS" in states:
        states = states.loc[~states["STUSPS"].isin(["AK", "HI", "PR", "GU", "VI", "MP", "AS"])]
    return states.to_crs("EPSG:5070")


def _station_geodata(metadata: pd.DataFrame) -> gpd.GeoDataFrame:
    required = {"station_id", "longitude", "latitude"}
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"Station metadata are missing map columns: {missing}")
    frame = metadata.drop_duplicates("station_id").copy()
    return gpd.GeoDataFrame(
        frame,
        geometry=gpd.points_from_xy(frame["longitude"], frame["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:5070")


def _map_figure(
    data: Step3Data,
    output_dir: Path,
    state_shapefile: Path,
    *,
    metric: str,
    figure_id: str,
    stem: str,
    png_dpi: int,
) -> FigureRecord:
    apply_paper_style()
    states = _load_states(state_shapefile)
    stations = _station_geodata(data.metadata)
    merged = stations[["station_id", "geometry"]].merge(
        data.calibrated,
        on="station_id",
        how="inner",
        validate="one_to_many",
    )
    merged = gpd.GeoDataFrame(merged, geometry="geometry", crs=stations.crs)
    gain_column = METRIC_META[metric]["gain"]
    selected = merged.loc[merged["lead_hours"].isin(MAP_LEADS)].copy()
    cap = float(selected[gain_column].abs().quantile(0.95))
    cap = max(cap, 0.01)
    norm = mcolors.TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    cmap = DIVERGING_CMAP

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.75), constrained_layout=True)
    letters = iter(string.ascii_lowercase)
    for row, mode in enumerate(("gauged", "ungauged")):
        for col, lead in enumerate(MAP_LEADS):
            ax = axes[row, col]
            states.plot(
                ax=ax,
                facecolor=COLORS["pale_grey"],
                edgecolor="#A9A096",
                linewidth=0.35,
                zorder=1,
            )
            subset = selected.loc[
                (selected["gauge_mode"] == mode) & (selected["lead_hours"] == lead)
            ].copy()
            subset["display_gain"] = subset[gain_column].clip(-cap, cap)
            subset.plot(
                ax=ax,
                column="display_gain",
                cmap=cmap,
                norm=norm,
                markersize=7.5,
                edgecolor="white",
                linewidth=0.18,
                alpha=0.93,
                zorder=3,
            )
            ax.set_xlim(-2.55e6, 2.35e6)
            ax.set_ylim(0.15e6, 3.25e6)
            ax.set_axis_off()
            _panel_title(ax, next(letters), f"{mode.capitalize()} · +{lead} h")
            win = 100.0 * (subset[gain_column] > 0).mean()
            ax.text(0.50, 0.02, f"n={len(subset)} | {win:.0f}% win", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.2, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.2})
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=axes, location="bottom", shrink=0.62, aspect=35, pad=0.02)
    colorbar.set_label(f"{METRIC_META[metric]['gain_label']}; positive favors MFQ-X")
    colorbar.ax.tick_params(labelsize=7)
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    metric_label = METRIC_META[metric]["label"]
    return _record(
        figure_id,
        stem,
        f"CONUS atlas of paired {metric_label} improvement",
        f"Where is MFQ-X better or worse in {metric_label}?",
        f"Station-wise paired {metric_label} difference at short, one-day, and ten-day leads. The diverging scale is centered at zero and clipped symmetrically at the 95th percentile of absolute differences. " + PROTOCOL_CAVEAT,
        f"Spatial gains are widespread but not uniform; the atlas identifies coherent regions and individual basins where {metric_label} degrades.",
        paths,
    )


def figure_4_nse_atlas(
    data: Step3Data,
    output_dir: Path,
    state_shapefile: Path,
    *,
    png_dpi: int,
) -> FigureRecord:
    return _map_figure(
        data,
        output_dir,
        state_shapefile,
        metric="nse",
        figure_id="F4",
        stem="step3_f04_nse_improvement_atlas",
        png_dpi=png_dpi,
    )


def figure_5_kge_atlas(
    data: Step3Data,
    output_dir: Path,
    state_shapefile: Path,
    *,
    png_dpi: int,
) -> FigureRecord:
    return _map_figure(
        data,
        output_dir,
        state_shapefile,
        metric="kge",
        figure_id="F5",
        stem="step3_f05_kge_improvement_atlas",
        png_dpi=png_dpi,
    )


def attribute_correlations(data: Step3Data) -> pd.DataFrame:
    """Calculate exploratory Spearman correlations with paired skill gains."""

    merged = data.calibrated.merge(data.attributes, on="station_id", how="inner", validate="many_to_one")
    rows: list[dict[str, Any]] = []
    for mode in ("gauged", "ungauged"):
        for metric in ("nse", "kge"):
            for lead in REPRESENTATIVE_LEADS:
                subset = merged.loc[
                    (merged["gauge_mode"] == mode) & (merged["lead_hours"] == lead)
                ].copy()
                subset["gain"] = paired_improvement(subset, metric)
                for name, label, log_transform in ATTRIBUTE_META:
                    values = subset[name].astype(float)
                    if log_transform:
                        values = np.log10(values.where(values > 0))
                    valid = np.isfinite(values) & np.isfinite(subset["gain"])
                    rho, p_value = spearmanr(values[valid], subset.loc[valid, "gain"])
                    rows.append(
                        {
                            "gauge_mode": mode,
                            "metric": metric,
                            "lead_hours": lead,
                            "attribute": name,
                            "attribute_label": label,
                            "rho": float(rho),
                            "p_value": float(p_value),
                            "n_basins": int(valid.sum()),
                        }
                    )
    return pd.DataFrame(rows)


def figure_6_hydroclimate_controls(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot exploratory correlations between gains and basin attributes."""

    apply_paper_style()
    correlations = attribute_correlations(data)
    labels = [item[1] for item in ATTRIBUTE_META]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.35), constrained_layout=True)
    vmax = max(0.15, float(np.ceil(correlations["rho"].abs().max() * 10) / 10))
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = DIVERGING_CMAP
    letters = iter(string.ascii_lowercase)
    for row, mode in enumerate(("gauged", "ungauged")):
        for col, metric in enumerate(("nse", "kge")):
            ax = axes[row, col]
            subset = correlations.loc[
                (correlations["gauge_mode"] == mode) & (correlations["metric"] == metric)
            ]
            matrix = subset.pivot(index="attribute_label", columns="lead_hours", values="rho").reindex(index=labels, columns=REPRESENTATIVE_LEADS)
            sns.heatmap(
                matrix,
                ax=ax,
                cmap=cmap,
                norm=norm,
                annot=True,
                fmt=".2f",
                annot_kws={"fontsize": 6.5},
                linewidths=0.45,
                linecolor="white",
                cbar=False,
            )
            ax.set_xlabel("Forecast lead [h]")
            ax.set_ylabel("")
            ax.tick_params(axis="y", rotation=0)
            _panel_title(ax, next(letters), f"{mode.capitalize()} · {METRIC_META[metric]['gain_label']}")
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=axes, location="right", shrink=0.75, aspect=30, pad=0.015)
    colorbar.set_label("Spearman ρ with paired improvement [-]")
    stem = "step3_f06_hydroclimate_controls"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F6",
        stem,
        "Hydroclimatic associations with model advantage",
        "Which basin attributes are associated with larger MFQ-X gains?",
        "Exploratory Spearman correlations between paired skill improvement and six CAMELS attributes. Drainage area is log-transformed; correlations are descriptive and not causal. " + PROTOCOL_CAVEAT,
        "The sign and strength of basin associations change with operating mode, metric, and horizon, arguing against a single universal correlate of model gains.",
        paths,
    )


def _ecoregion_table(data: Step3Data, metric: str, mode: str) -> pd.DataFrame:
    merged = data.calibrated.merge(
        data.metadata[["station_id", "agg_ecoregion_name"]].drop_duplicates("station_id"),
        on="station_id",
        how="inner",
        validate="many_to_one",
    )
    merged = merged.loc[
        (merged["gauge_mode"] == mode) & merged["lead_hours"].isin(REPRESENTATIVE_LEADS)
    ].copy()
    merged["gain"] = paired_improvement(merged, metric)
    counts = merged.groupby("agg_ecoregion_name", observed=True)["station_id"].nunique()
    table = (
        merged.groupby(["agg_ecoregion_name", "lead_hours"], observed=True)["gain"]
        .median()
        .unstack()
        .reindex(
            index=[ECOREGION_LABELS[code] for code in ECOREGION_ORDER],
            columns=REPRESENTATIVE_LEADS,
        )
    )
    table = table.dropna(how="all")
    table.index = [
        f"{region} (n={int(counts.loc[region])})"
        for region in table.index
    ]
    return table


def figure_7_ecoregion_summary(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot median skill gains by aggregated ecoregion."""

    apply_paper_style()
    tables = {
        (mode, metric): _ecoregion_table(data, metric, mode)
        for mode in ("gauged", "ungauged")
        for metric in ("nse", "kge")
    }
    all_values = np.concatenate([table.to_numpy().ravel() for table in tables.values()])
    cap = max(0.02, float(np.nanquantile(np.abs(all_values), 0.98)))
    norm = mcolors.TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    cmap = DIVERGING_CMAP
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6), constrained_layout=True)
    letters = iter(string.ascii_lowercase)
    for row, mode in enumerate(("gauged", "ungauged")):
        for col, metric in enumerate(("nse", "kge")):
            ax = axes[row, col]
            table = tables[(mode, metric)]
            sns.heatmap(
                table,
                ax=ax,
                cmap=cmap,
                norm=norm,
                annot=True,
                fmt=".02f",
                annot_kws={"fontsize": 6.2},
                linewidths=0.45,
                linecolor="white",
                cbar=False,
            )
            ax.set_xlabel("Forecast lead [h]")
            ax.set_ylabel("")
            ax.tick_params(axis="y", rotation=0)
            _panel_title(ax, next(letters), f"{mode.capitalize()} · {METRIC_META[metric]['gain_label']}")
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=axes, location="right", shrink=0.75, aspect=30, pad=0.015)
    colorbar.set_label("Ecoregion-median paired improvement [-]")
    stem = "step3_f07_ecoregion_summary"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F7",
        stem,
        "Ecoregion variation in model gains",
        "Are improvements geographically coherent across hydroclimatic regions?",
        "Median paired NSE and KGE improvement for the nine aggregated CAMELS ecoregions at four representative leads. Positive cells favor MFQ-X; the shared color scale is clipped symmetrically at the 98th percentile. Region labels report basin counts. " + PROTOCOL_CAVEAT,
        "Descriptive regional medians locate concentrations of gains and gauged KGE losses, but small-region estimates require uncertainty analysis before generalization.",
        paths,
    )


def figure_8_probabilistic_quality(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot CRPS, empirical coverage, and absolute interval width by lead."""

    apply_paper_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 5.2), sharex=True, constrained_layout=True)
    letters = iter(string.ascii_lowercase)
    for row, mode in enumerate(("gauged", "ungauged")):
        subset = data.probabilistic_calibrated.loc[
            data.probabilistic_calibrated["gauge_mode"] == mode
        ]
        color = GAUGED_COLOR if mode == "gauged" else UNGAUGED_COLOR

        crps = _quantiles_by_lead(subset, "mean_crps_mm_h")
        ax = axes[row, 0]
        ax.fill_between(crps["lead_hours"], crps["q25"], crps["q75"], color=color, alpha=0.12)
        ax.plot(crps["lead_hours"], crps["median"], color=color, lw=1.6)
        ax.set_ylabel(r"CRPS [mm h$^{-1}$]")
        _panel_title(ax, next(letters), f"{mode.capitalize()} · accuracy")

        ax = axes[row, 1]
        for column, nominal, interval_color, marker in (
            ("coverage_90", 0.90, COLORS["rust"], "o"),
            ("coverage_50", 0.50, COLORS["ochre"], "s"),
        ):
            summary = _quantiles_by_lead(subset, column)
            ax.plot(summary["lead_hours"], summary["median"], color=interval_color, lw=1.45, marker=marker, markevery=[0, 23, 33, 38], ms=3.0, label=f"{int(nominal * 100)}% interval")
            ax.axhline(nominal, color=interval_color, lw=0.65, ls="--", alpha=0.75)
        ax.set_ylim(0.25, 1.01)
        ax.set_ylabel("Empirical coverage [-]")
        _panel_title(ax, next(letters), f"{mode.capitalize()} · reliability")

        ax = axes[row, 2]
        for column, label, interval_color in (
            ("mean_width_90_mm_h", "90% interval", COLORS["rust"]),
            ("mean_width_50_mm_h", "50% interval", COLORS["ochre"]),
        ):
            summary = _quantiles_by_lead(subset, column)
            ax.plot(summary["lead_hours"], summary["median"], color=interval_color, lw=1.45, label=label)
        ax.set_ylabel(r"Interval width [mm h$^{-1}$]")
        _panel_title(ax, next(letters), f"{mode.capitalize()} · interval width")

        for ax in axes[row]:
            ax.set_xlabel("Forecast lead [h]")
            _lead_background(ax)
            _tidy_axis(ax)
    handles = [
        Line2D([0], [0], color=COLORS["rust"], lw=1.6, marker="o", ms=3, label="90% interval"),
        Line2D([0], [0], color=COLORS["ochre"], lw=1.6, marker="s", ms=3, label="50% interval"),
        Line2D([0], [0], color=COLORS["warm_grey"], lw=0.7, ls="--", label="Nominal coverage"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=3, frameon=False)
    stem = "step3_f08_probabilistic_quality"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F8",
        stem,
        "Probabilistic accuracy, reliability, and interval width",
        "How accurate, reliable, and concentrated are the calibrated MFQ-X predictive intervals?",
        "Calibrated MFQ-X basin-median nine-quantile approximate CRPS, empirical coverage, and absolute interval width across lead time. Dashed coverage lines are nominal targets; shading on CRPS is the basin interquartile range. No probabilistic baseline is available. " + PROTOCOL_CAVEAT,
        "Gauged 90% coverage approaches nominal levels; ungauged intervals are under-dispersed, especially for the 50% interval. Absolute width is reported descriptively, not as comparative sharpness skill.",
        paths,
    )


def _gate_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for mode in ("gauged", "ungauged"):
        subset = frame.loc[frame["gauge_mode"] == mode]
        for metric in METRIC_META:
            working = subset[["lead_hours"]].copy()
            working["gain"] = subset[METRIC_META[metric]["gain"]].to_numpy(dtype=float)
            medians = working.groupby("lead_hours", observed=True)["gain"].median()
            for lead, gain in medians.items():
                rows.append({"gauge_mode": mode, "metric": metric, "lead_hours": int(lead), "gain": float(gain)})
    return pd.DataFrame(rows)


def _family_gate_label(gates: pd.DataFrame, mode: str, metric: str) -> str:
    row = gates.loc[(gates["gauge_mode"] == mode) & (gates["metric"] == metric)]
    if row.empty:
        return "gate unavailable"
    item = row.iloc[0]
    return f"{int(item['n_passed_cells'])}/39 point · bootstrap {item['bootstrap_status']}"


def figure_9_superiority_audit(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot raw/calibrated pass patterns and simultaneous gate outcomes."""

    apply_paper_style()
    raw = _gate_matrix(data.raw)
    calibrated = _gate_matrix(data.calibrated)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.45), constrained_layout=True)
    letters = iter(string.ascii_lowercase)
    metric_order = list(METRIC_META)
    metric_labels = [METRIC_META[item]["label"].split(" (")[0] for item in metric_order]
    binary_cmap = mcolors.ListedColormap([COLORS["blue"], COLORS["terracotta"]])
    norm = mcolors.BoundaryNorm([-1.5, 0, 1.5], binary_cmap.N)
    for row, mode in enumerate(("gauged", "ungauged")):
        for col, (label, frame, gates) in enumerate(
            (("Raw", raw, data.raw_gate), ("Calibrated", calibrated, data.calibrated_gate))
        ):
            ax = axes[row, col]
            subset = frame.loc[frame["gauge_mode"] == mode]
            matrix = subset.assign(passed=np.where(subset["gain"] > 0, 1, -1)).pivot(index="metric", columns="lead_hours", values="passed").reindex(index=metric_order, columns=DIRECT_LEAD_HOURS)
            ax.imshow(matrix.to_numpy(), aspect="auto", cmap=binary_cmap, norm=norm, interpolation="nearest")
            for y, metric in enumerate(metric_order):
                gate_text = _family_gate_label(gates, mode, metric)
                ax.text(len(DIRECT_LEAD_HOURS) + 0.4, y, gate_text, ha="left", va="center", fontsize=6.2)
            tick_positions = [DIRECT_LEAD_HOURS.index(item) for item in (1, 24, 48, 120, 240)]
            ax.set_xticks(tick_positions, [1, 24, 48, 120, 240])
            ax.tick_params(axis="x", labelrotation=45)
            for tick in ax.get_xticklabels():
                tick.set_ha("right")
            ax.set_yticks(range(len(metric_labels)), metric_labels)
            ax.set_xlabel("Forecast lead [h]")
            ax.set_ylabel("")
            ax.set_xlim(-0.5, len(DIRECT_LEAD_HOURS) + 14.5)
            for boundary in (23.5, 33.5):
                ax.axvline(boundary, color="white", lw=1.0)
            _panel_title(ax, next(letters), f"{mode.capitalize()} · {label}")
    handles = [
        mpl.patches.Patch(facecolor=COLORS["terracotta"], label="Median improvement > 0"),
        mpl.patches.Patch(facecolor=COLORS["blue"], label="Median improvement ≤ 0"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
    stem = "step3_f09_superiority_audit"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    raw_kge = int(
        data.raw_gate.loc[
            (data.raw_gate["gauge_mode"] == "gauged") & (data.raw_gate["metric"] == "kge"),
            "n_passed_cells",
        ].iloc[0]
    )
    calibrated_kge = int(
        data.calibrated_gate.loc[
            (data.calibrated_gate["gauge_mode"] == "gauged")
            & (data.calibrated_gate["metric"] == "kge"),
            "n_passed_cells",
        ].iloc[0]
    )
    bootstrap_passes = int(data.calibrated_gate["bootstrap_status"].eq("pass").sum())
    return _record(
        "F9",
        stem,
        "Raw-versus-calibrated superiority audit",
        "Does calibration change the formal claim of superiority?",
        "Lead-by-metric sign audit of median paired improvement. Right-side annotations report point-estimate pass counts and the pre-registered simultaneous basin-bootstrap family outcome. " + PROTOCOL_CAVEAT,
        f"Calibration changes gauged KGE from {raw_kge} to {calibrated_kge} favorable leads, but the universal all-metric superiority claim remains unsupported; {bootstrap_passes} of {len(data.calibrated_gate)} families pass the simultaneous bootstrap gate.",
        paths,
    )


def figure_10_fold_stability(
    data: Step3Data, output_dir: Path, *, png_dpi: int
) -> FigureRecord:
    """Plot ungauged 10-fold stability over all leads."""

    apply_paper_style()
    merged = data.calibrated.loc[data.calibrated["gauge_mode"] == "ungauged"].merge(
        data.folds[["station_id", "spatial_fold"]],
        on="station_id",
        how="inner",
        validate="many_to_one",
    )
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.9), constrained_layout=True)
    values: dict[str, pd.DataFrame] = {}
    for metric in ("nse", "kge"):
        working = merged[["spatial_fold", "lead_hours"]].copy()
        working["gain"] = paired_improvement(merged, metric)
        values[metric] = (
            working.groupby(["spatial_fold", "lead_hours"], observed=True)["gain"]
            .median()
            .unstack()
            .reindex(index=range(10), columns=DIRECT_LEAD_HOURS)
        )
    cap = max(0.04, float(np.nanquantile(np.abs(np.concatenate([item.to_numpy().ravel() for item in values.values()])), 0.98)))
    norm = mcolors.TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    cmap = DIVERGING_CMAP
    for letter, metric, ax in zip(("a", "b"), ("nse", "kge"), axes, strict=True):
        matrix = values[metric]
        sns.heatmap(matrix, ax=ax, cmap=cmap, norm=norm, cbar=False, linewidths=0.15, linecolor="white")
        positions = [DIRECT_LEAD_HOURS.index(item) + 0.5 for item in (1, 24, 48, 120, 240)]
        ax.set_xticks(positions, [1, 24, 48, 120, 240])
        ax.set_yticklabels([f"Fold {index}" for index in matrix.index], rotation=0)
        ax.set_xlabel("Forecast lead [h]")
        ax.set_ylabel("Held-out basin fold [-]")
        nonpositive = int((matrix <= 0).to_numpy().sum())
        _panel_title(ax, letter, f"Ungauged {METRIC_META[metric]['gain_label']} · {nonpositive}/390 held-out-fold–lead cells ≤ 0")
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar, ax=axes, location="right", shrink=0.75, aspect=30, pad=0.015)
    colorbar.set_label("Fold-median paired improvement [-]")
    stem = "step3_f10_ungauged_fold_stability"
    paths = _save_figure(fig, output_dir, stem, png_dpi=png_dpi)
    return _record(
        "F10",
        stem,
        "Ten-fold cross-basin generalization",
        "Do fold-specific basin-median gains persist across held-out basin folds?",
        "Fold-specific basin-median paired improvement within each of ten shuffled, ecoregion/area-stratified basin holdouts across all 39 leads. Positive cells favor MFQ-X; the shared color scale is clipped symmetrically at the 98th percentile. " + PROTOCOL_CAVEAT,
        "Fold-specific ungauged NSE gains are positive in most fold–lead cells, while KGE is less uniform; these folds measure cross-basin generalization, not geographically contiguous transfer or seed uncertainty.",
        paths,
    )


def _summary_payload(data: Step3Data, records: list[FigureRecord]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "analysis_scope": (
            "Amended daily 2015-2025 test schedule; exact MFQ-X/MF-LSTM "
            "common support"
        ),
        "issue_schedule": {
            "cadence": "daily",
            "issue_stride_hours": DAILY_ISSUE_STRIDE_HOURS,
            "nominal_complete_horizon_issues_per_basin_lead": (
                DAILY_COMPLETE_HORIZON_ISSUES_PER_BASIN_LEAD
            ),
        },
        "lead_hours": list(DIRECT_LEAD_HOURS),
        "n_leads": len(DIRECT_LEAD_HOURS),
        "n_figures": len(records),
        "figures": [record.figure_id for record in records],
        "basins": {},
        "representative_performance": [],
        "favorable_lead_counts": [],
        "probabilistic_reliability": [],
    }
    for mode, group in data.calibrated.groupby("gauge_mode", observed=True):
        payload["basins"][mode] = int(group["station_id"].nunique())
    for mode in ("gauged", "ungauged"):
        for lead in REPRESENTATIVE_LEADS:
            subset = data.calibrated.loc[
                (data.calibrated["gauge_mode"] == mode)
                & (data.calibrated["lead_hours"] == lead)
            ]
            payload["representative_performance"].append(
                {
                    "gauge_mode": mode,
                    "lead_hours": lead,
                    "mfgap_median_nse": float(subset["mfgap_nse"].median()),
                    "lstm_median_nse": float(subset["lstm_nse"].median()),
                    "mfgap_median_kge": float(subset["mfgap_kge"].median()),
                    "lstm_median_kge": float(subset["lstm_kge"].median()),
                }
            )
    for mode in ("gauged", "ungauged"):
        subset = data.calibrated.loc[data.calibrated["gauge_mode"] == mode]
        for metric in METRIC_META:
            summary = _summarize_gain(subset, metric)
            payload["favorable_lead_counts"].append(
                {
                    "gauge_mode": mode,
                    "metric": metric,
                    "n_positive_median_leads": int((summary["median"] > 0).sum()),
                    "n_leads": int(len(summary)),
                }
            )
    for mode in ("gauged", "ungauged"):
        for lead in REPRESENTATIVE_LEADS:
            subset = data.probabilistic_calibrated.loc[
                (data.probabilistic_calibrated["gauge_mode"] == mode)
                & (data.probabilistic_calibrated["lead_hours"] == lead)
            ]
            payload["probabilistic_reliability"].append(
                {
                    "gauge_mode": mode,
                    "lead_hours": lead,
                    "median_coverage_90": float(subset["coverage_90"].median()),
                    "median_coverage_50": float(subset["coverage_50"].median()),
                    "median_crps_mm_h": float(subset["mean_crps_mm_h"].median()),
                }
            )
    return payload


def generate_all_figures(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_dir: str | Path | None = None,
    state_shapefile: str | Path = DEFAULT_STATE_SHAPEFILE,
    png_dpi: int = 600,
) -> pd.DataFrame:
    """Generate the complete Step 3 figure story and its manifest."""

    results_root = Path(results_dir).expanduser().resolve()
    target = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else results_root / "figures" / "step3"
    )
    data = load_step3_data(results_root, camels_root)
    state_path = Path(state_shapefile).expanduser().resolve()
    if not state_path.is_file():
        raise FileNotFoundError(f"State shapefile does not exist: {state_path}")

    records = [
        figure_1_experiment_overview(data, target, png_dpi=png_dpi),
        figure_2_paired_advantage(data, target, png_dpi=png_dpi),
        figure_3_basin_distributions(data, target, png_dpi=png_dpi),
        figure_4_nse_atlas(data, target, state_path, png_dpi=png_dpi),
        figure_5_kge_atlas(data, target, state_path, png_dpi=png_dpi),
        figure_6_hydroclimate_controls(data, target, png_dpi=png_dpi),
        figure_7_ecoregion_summary(data, target, png_dpi=png_dpi),
        figure_8_probabilistic_quality(data, target, png_dpi=png_dpi),
        figure_9_superiority_audit(data, target, png_dpi=png_dpi),
        figure_10_fold_stability(data, target, png_dpi=png_dpi),
    ]
    manifest = pd.DataFrame([record.__dict__ for record in records])
    manifest_path = results_root / "step3_figure_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    summary_path = results_root / "step3_summary.json"
    summary_path.write_text(
        json.dumps(_summary_payload(data, records), indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--camels-root", type=Path, default=DEFAULT_CAMELSH_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--state-shapefile", type=Path, default=DEFAULT_STATE_SHAPEFILE)
    parser.add_argument("--png-dpi", type=int, default=600)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = generate_all_figures(
        results_dir=args.results_dir,
        camels_root=args.camels_root,
        output_dir=args.output_dir,
        state_shapefile=args.state_shapefile,
        png_dpi=args.png_dpi,
    )
    print(manifest[["figure_id", "title", "png_path", "pdf_path"]].to_string(index=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
