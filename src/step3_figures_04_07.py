"""Paper-ready Step 3 Figures 4--7.

The deterministic panels use the frozen, calibrated MFQ-X/MF-LSTM table
constructed on exact common support.  Figure 6 is intentionally stricter: it
requires row-level calibrated MFQ-X forecasts because peak magnitude,
peak timing, and event detection cannot be reconstructed from basin metrics.
When that cache is absent, the plotting function writes an explicit status
figure rather than synthesizing event statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import textwrap
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

from .analysis_cohort import (
    EXPECTED_ANALYSIS_COHORT_SIZE,
    cohort_id_sha256,
    load_analysis_cohort,
)
from .figure_style import (
    COLORS,
    MODEL_COLORS,
    apply_reference_style,
    clean_axis,
)
from .step2_mfgap_evaluate_run import (
    join_lstm_mfgap_common_support,
    read_lstm_prediction_chunk,
)
from .step3_model_comparison_figures import (
    DEFAULT_CAMELSH_ROOT,
    DEFAULT_RESULTS_DIR,
    load_step3_data,
    normalize_station_id,
)
from .step3_extreme_thresholds import build_pretest_flow_thresholds


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = DEFAULT_RESULTS_DIR / "figures" / "step3_main"
DEFAULT_EVENT_CACHE = DEFAULT_RESULTS_DIR / "step3_cache" / "mfgap_calibrated_predictions"
DEFAULT_LSTM_PREDICTIONS = DEFAULT_RESULTS_DIR / "step2_lstm_predictions.parquet"
DAILY_ISSUE_STRIDE_HOURS = 24

# Serialized results retain the legacy ``MFGAP-X`` key.  All visible labels
# use the current model name while the plotting palette comes from the shared
# reference-paper style.
MFQ_COLOR = MODEL_COLORS["MFQ-X"]
LSTM_COLOR = MODEL_COLORS["MF-LSTM"]
BETTER_COLOR = MFQ_COLOR
WORSE_COLOR = LSTM_COLOR
NSE_COLOR = COLORS["rust"]
KGE_COLOR = COLORS["ochre"]
DISPLAY_MODEL = {"MFGAP-X": "MFQ-X", "MF-LSTM": "MF-LSTM"}

METRICS: tuple[tuple[str, str, str, str, bool], ...] = (
    ("nse", "NSE", "lstm_nse", "mfgap_nse", True),
    ("kge", "KGE", "lstm_kge", "mfgap_kge", True),
    ("rmse_mm_h", "RMSE", "lstm_rmse_mm_h", "mfgap_rmse_mm_h", False),
    ("mae_mm_h", "MAE", "lstm_mae_mm_h", "mfgap_mae_mm_h", False),
)

METRIC_UNITS = {
    "nse": "[-]",
    "kge": "[-]",
    "rmse_mm_h": r"[mm h$^{-1}$]",
    "mae_mm_h": r"[mm h$^{-1}$]",
}


@dataclass(frozen=True)
class FigurePaths:
    """Paths written for one independently reproducible main figure."""

    png: Path
    pdf: Path
    data: Path | None = None
    status: str = "complete"


def _style(overrides: Mapping[str, Any] | None = None) -> None:
    apply_reference_style()
    if overrides:
        mpl.rcParams.update(dict(overrides))


def _save(
    fig: mpl.figure.Figure,
    output_dir: str | Path,
    stem: str,
    *,
    dpi: int,
    data: Path | None = None,
    status: str = "complete",
) -> FigurePaths:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    png = destination / f"{stem}.png"
    pdf = destination / f"{stem}.pdf"
    fig.savefig(
        png,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": "MFQ-X Step 3 figure pipeline"},
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Title": stem,
            "Author": "MFQ-X Step 3 figure pipeline",
            "Subject": "Frozen 2015-2025 model comparison",
        },
    )
    plt.close(fig)
    return FigurePaths(png=png, pdf=pdf, data=data, status=status)


def _panel_label(ax: mpl.axes.Axes, letter: str) -> None:
    ax.text(
        -0.14,
        1.035,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=9.0,
        color=COLORS["ink"],
    )


def _tidy(ax: mpl.axes.Axes) -> None:
    clean_axis(ax, grid_axis="both")


def _metric_axis_label(metric: str, label: str, model: str) -> str:
    """Return a compact model-specific axis label with bracketed units."""

    return rf"{label}$_{{\mathrm{{{model}}}}}$ {METRIC_UNITS[metric]}"


def _comparison_frame(
    results_dir: str | Path,
    camels_root: str | Path,
    mode: str,
) -> pd.DataFrame:
    data = load_step3_data(results_dir, camels_root)
    frame = data.calibrated.loc[data.calibrated["gauge_mode"].eq(mode)].copy()
    if frame.empty:
        raise ValueError(f"No {mode!r} rows exist in the calibrated comparison table.")
    return frame


def _limits(values: np.ndarray, *, efficiency: bool) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("Cannot set comparison limits from non-finite values.")
    if efficiency:
        lower = min(float(finite.min()), -1.0)
        return lower * 1.03, 1.03
    positive = finite[finite > 0]
    if not len(positive):
        raise ValueError("Error metrics must contain positive values.")
    return float(positive.min()) * 0.80, float(positive.max()) * 1.25


def _one_to_one_panel(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str,
    efficiency: bool,
    limits: tuple[float, float],
) -> None:
    x = frame[x_column].to_numpy(dtype=float)
    y = frame[y_column].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    better = y > x if efficiency else y < x
    # Draw losing points first so gains remain legible in dense clusters.
    for flag, color in ((False, WORSE_COLOR), (True, BETTER_COLOR)):
        keep = better == flag
        ax.scatter(
            x[keep],
            y[keep],
            s=10,
            color=color,
            alpha=0.58,
            edgecolor="white",
            linewidth=0.18,
            rasterized=True,
            zorder=2 if flag else 1,
        )
    ax.plot(
        limits,
        limits,
        color=COLORS["ink"],
        lw=0.85,
        ls=(0, (4, 2)),
        zorder=3,
    )
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    if efficiency:
        ax.set_xscale("symlog", linthresh=0.20, linscale=0.8, base=10)
        ax.set_yscale("symlog", linthresh=0.20, linscale=0.8, base=10)
        negative_anchor = -100.0 if limits[0] <= -100.0 else -10.0
        tick_values = [
            value
            for value in (negative_anchor, -1.0, 0.0, 1.0)
            if limits[0] <= value <= limits[1]
        ]
        tick_labels = [
            "0" if value == 0 else f"{value:g}".replace("-", "−")
            for value in tick_values
        ]
        ax.set_xticks(tick_values, tick_labels)
        ax.set_yticks(tick_values, tick_labels)
    else:
        ax.set_xscale("log")
        ax.set_yscale("log")
    win = 100.0 * float(np.mean(better))
    ax.text(
        0.035,
        0.955,
        f"MFQ-X better: {win:.0f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5},
    )
    _tidy(ax)


def plot_figure04_gauged_performance(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    leads: Sequence[int] = (1, 24, 120, 240),
    dpi: int = 600,
    style: Mapping[str, Any] | None = None,
) -> FigurePaths:
    """Plot the 4-metric by 4-lead gauged one-to-one comparison."""

    if len(leads) != 4:
        raise ValueError("Figure 4 is designed for exactly four representative leads.")
    _style(style)
    frame = _comparison_frame(results_dir, camels_root, "gauged")
    available = set(frame["lead_hours"].astype(int))
    missing = sorted(set(int(value) for value in leads).difference(available))
    if missing:
        raise ValueError(f"Requested leads are unavailable: {missing}")

    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.55), constrained_layout=True)
    letters = iter("abcdefghijklmnop")
    for row, (metric, label, xcol, ycol, efficiency) in enumerate(METRICS):
        all_values = frame.loc[frame["lead_hours"].isin(leads), [xcol, ycol]].to_numpy(dtype=float).ravel()
        limits = _limits(all_values, efficiency=efficiency)
        for col, lead in enumerate(leads):
            ax = axes[row, col]
            subset = frame.loc[frame["lead_hours"].eq(int(lead))]
            _one_to_one_panel(
                ax,
                subset,
                x_column=xcol,
                y_column=ycol,
                efficiency=efficiency,
                limits=limits,
            )
            _panel_label(ax, next(letters))
            if row == 0:
                ax.set_title(f"Lead +{int(lead)} h", pad=5)
            ax.set_xlabel(
                _metric_axis_label(metric, label, r"MF\!-\!LSTM"),
                fontsize=6.5,
                labelpad=1.2,
            )
            ax.set_ylabel(
                _metric_axis_label(metric, label, r"MFQ\!-\!X"),
                fontsize=6.5,
                labelpad=1.2,
            )
            ax.tick_params(axis="both", which="both", labelbottom=True, labelleft=True)
    legend = [
        Line2D([0], [0], marker="o", ls="", color=BETTER_COLOR, label="MFQ-X better", markersize=5),
        Line2D([0], [0], marker="o", ls="", color=WORSE_COLOR, label="MF-LSTM better or tied", markersize=5),
        Line2D([0], [0], color=COLORS["ink"], ls=(0, (4, 2)), lw=0.9, label="1:1"),
    ]
    fig.legend(
        legend,
        [item.get_label() for item in legend],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    return _save(fig, output_dir, "Figure_04_gauged_performance", dpi=dpi)


def plot_figure05_ungauged_performance(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    lead: int = 1,
    dpi: int = 600,
    style: Mapping[str, Any] | None = None,
) -> FigurePaths:
    """Plot the four-metric ungauged one-to-one comparison at +1 h."""

    _style(style)
    frame = _comparison_frame(results_dir, camels_root, "ungauged")
    subset = frame.loc[frame["lead_hours"].eq(int(lead))]
    if subset.empty:
        raise ValueError(f"Ungauged lead +{lead} h is unavailable.")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.85), constrained_layout=True)
    for letter, (metric, label, xcol, ycol, efficiency), ax in zip(
        "abcd", METRICS, axes.flat, strict=True
    ):
        values = subset[[xcol, ycol]].to_numpy(dtype=float).ravel()
        _one_to_one_panel(
            ax,
            subset,
            x_column=xcol,
            y_column=ycol,
            efficiency=efficiency,
            limits=_limits(values, efficiency=efficiency),
        )
        _panel_label(ax, letter)
        ax.set_title(label, pad=5)
        ax.set_xlabel(_metric_axis_label(metric, label, r"MF\!-\!LSTM"))
        ax.set_ylabel(_metric_axis_label(metric, label, r"MFQ\!-\!X"))
    legend = [
        Line2D([0], [0], marker="o", ls="", color=BETTER_COLOR, label="MFQ-X better", markersize=5),
        Line2D([0], [0], marker="o", ls="", color=WORSE_COLOR, label="MF-LSTM better or tied", markersize=5),
        Line2D([0], [0], color=COLORS["ink"], ls=(0, (4, 2)), lw=0.9, label="1:1"),
    ]
    fig.legend(
        legend,
        [item.get_label() for item in legend],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    return _save(fig, output_dir, "Figure_05_ungauged_performance", dpi=dpi)


def _read_prediction_cache(path: Path) -> pd.DataFrame:
    columns = [
        "gauge_mode",
        "station_id",
        "issue_time",
        "verification_time",
        "lead_hours",
        "prediction_mm_h",
        "observation_mm_h",
        "valid_pair",
    ]
    try:
        frame = pd.read_parquet(path, columns=columns)
    except (KeyError, ValueError):
        frame = pd.read_parquet(path)
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"MFQ-X event cache is missing columns: {missing}")
    frame = frame.loc[:, columns].copy()
    frame["station_id"] = frame["station_id"].map(normalize_station_id)
    frame["issue_time"] = pd.to_datetime(frame["issue_time"], errors="raise")
    frame["verification_time"] = pd.to_datetime(frame["verification_time"], errors="raise")
    return frame


def _source_sha256(path: str | Path) -> str:
    """Return a stable content digest for one file or a directory tree."""

    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    digest = hashlib.sha256()
    files = [source] if source.is_file() else sorted(
        candidate for candidate in source.rglob("*") if candidate.is_file()
    )
    if not files:
        raise ValueError(f"Cannot hash an empty source directory: {source}")
    for candidate in files:
        relative = (
            candidate.name
            if source.is_file()
            else candidate.relative_to(source).as_posix()
        )
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with candidate.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _event_cache_source_metadata(
    prediction_root: str | Path,
    lstm_predictions_path: str | Path,
) -> dict[str, Any]:
    """Build the source identity that guards the derived Figure 6 cache."""

    root = Path(prediction_root).expanduser().resolve()
    manifest_path = root / "_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"The calibrated prediction cache has no manifest: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("The calibrated prediction manifest is not complete.")
    issue_stride_hours = int(manifest.get("issue_stride_hours", -1))
    if issue_stride_hours != DAILY_ISSUE_STRIDE_HOURS:
        raise ValueError(
            "Figure 6 requires daily forecast issues "
            f"({DAILY_ISSUE_STRIDE_HOURS} h), but the prediction cache uses "
            f"{issue_stride_hours} h."
        )
    return {
        "prediction_manifest_sha256": _source_sha256(manifest_path),
        "lstm_prediction_source_sha256": _source_sha256(lstm_predictions_path),
        "issue_stride_hours": issue_stride_hours,
    }


def _complete_prediction_jobs(cache: Path) -> tuple[list[Path], str]:
    """Return the 11 complete frozen-inference job directories, or progress."""

    expected = [cache / "gauge_mode=gauged" / "held_out_fold=none"]
    expected.extend(
        cache / "gauge_mode=ungauged" / f"held_out_fold={fold}"
        for fold in range(10)
    )
    complete: list[Path] = []
    for directory in expected:
        completion = directory / "completion.json"
        if not completion.is_file():
            continue
        try:
            import json

            payload = json.loads(completion.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parts = [directory / str(item["part"]) for item in payload.get("parts", ())]
        if (
            payload.get("status") == "complete"
            and int(payload.get("part_count", -1)) == len(parts)
            and parts
            and all(part.is_file() for part in parts)
        ):
            complete.append(directory)
    return complete, f"{len(complete)}/{len(expected)} frozen inference jobs complete"


def event_metrics_from_predictions(
    mfgap_predictions: pd.DataFrame,
    lstm_predictions_path: str | Path = DEFAULT_LSTM_PREDICTIONS,
    *,
    event_quantile: float = 0.95,
    event_thresholds: Mapping[str, float] | pd.Series | None = None,
    minimum_valid_leads: int = 39,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate issue-level peak and event-detection metrics on exact support.

    ``event_thresholds`` should normally contain station-specific quantiles
    estimated from pre-test observations. If omitted, thresholds are derived
    from unique observations on forecast-verification support and all output
    rows are labelled ``evaluation_support``. Peak time is restricted to the
    requested irregular 39-lead lattice; it is not an hourly hydrograph peak.
    """

    if not 0.9 <= event_quantile < 1:
        raise ValueError("event_quantile must be in [0.9, 1).")
    if not 2 <= minimum_valid_leads <= 39:
        raise ValueError("minimum_valid_leads must be between 2 and 39.")
    event_rows: list[pd.DataFrame] = []
    detection_rows: list[dict[str, Any]] = []
    for mode in ("gauged", "ungauged"):
        mfgap = mfgap_predictions.loc[mfgap_predictions["gauge_mode"].eq(mode)].copy()
        if mfgap.empty:
            continue
        stations = sorted(mfgap["station_id"].astype(str).str.zfill(8).unique())
        lstm = read_lstm_prediction_chunk(
            Path(lstm_predictions_path), gauge_mode=mode, station_ids=stations
        )
        joined = join_lstm_mfgap_common_support(mfgap, lstm, gauge_mode=mode)
        joined = joined.loc[joined["both_valid"].astype(bool)].copy()
        if event_thresholds is None:
            unique_obs = joined.drop_duplicates(["station_id", "verification_time"])
            thresholds = unique_obs.groupby("station_id", observed=True)[
                "observation_mm_h"
            ].quantile(event_quantile)
            threshold_source = "evaluation_support"
        else:
            thresholds = pd.Series(event_thresholds, dtype=float)
            thresholds.index = [normalize_station_id(value) for value in thresholds.index]
            threshold_source = "pretest_hourly_observations_through_2014"
        joined["event_threshold_mm_h"] = joined["station_id"].map(thresholds)
        joined = joined.loc[np.isfinite(joined["event_threshold_mm_h"])].copy()
        if joined.empty:
            continue
        keys = ["station_id", "issue_time"]
        grouped = joined.groupby(keys, sort=True, observed=True)
        issues = grouped.agg(
            threshold_mm_h=("event_threshold_mm_h", "first"),
            n_valid_leads=("lead_hours", "size"),
            observed_peak_mm_h=("observation_mm_h", "max"),
            **{
                "MFGAP-X_peak_mm_h": ("prediction_mm_h_mfgap", "max"),
                "MF-LSTM_peak_mm_h": ("prediction_mm_h_lstm", "max"),
            },
        )
        issues = issues.loc[issues["n_valid_leads"] >= minimum_valid_leads].copy()
        for output_column, value_column in (
            ("observed_peak_lead_h", "observation_mm_h"),
            ("MFGAP-X_peak_lead_h", "prediction_mm_h_mfgap"),
            ("MF-LSTM_peak_lead_h", "prediction_mm_h_lstm"),
        ):
            peak_index = grouped[value_column].idxmax()
            peak_leads = (
                joined.loc[peak_index.to_numpy(), [*keys, "lead_hours"]]
                .set_index(keys)["lead_hours"]
                .rename(output_column)
            )
            issues = issues.join(peak_leads, how="left")
        issues = issues.reset_index()
        issues.insert(0, "gauge_mode", mode)
        issues.insert(1, "threshold_source", threshold_source)
        issues["station_id"] = issues["station_id"].astype(str).str.zfill(8)
        issues["is_event"] = (
            issues["observed_peak_mm_h"] >= issues["threshold_mm_h"]
        )
        for model in ("MFGAP-X", "MF-LSTM"):
            issues[f"{model}_forecast_event"] = (
                issues[f"{model}_peak_mm_h"] >= issues["threshold_mm_h"]
            )
        if issues.empty:
            continue
        long_parts: list[pd.DataFrame] = []
        for model in ("MFGAP-X", "MF-LSTM"):
            part = issues.loc[issues["is_event"]].copy()
            part["model"] = model
            part["peak_error_pct"] = 100.0 * (
                part[f"{model}_peak_mm_h"] - part["observed_peak_mm_h"]
            ) / np.maximum(part["observed_peak_mm_h"], np.finfo(float).eps)
            part["absolute_peak_error_pct"] = part["peak_error_pct"].abs()
            part["peak_timing_error_h"] = (
                part[f"{model}_peak_lead_h"] - part["observed_peak_lead_h"]
            )
            long_parts.append(part)
            observed_event = issues["is_event"].to_numpy(dtype=bool)
            forecast_event = issues[f"{model}_forecast_event"].to_numpy(dtype=bool)
            hit = int(np.sum(observed_event & forecast_event))
            miss = int(np.sum(observed_event & ~forecast_event))
            false_alarm = int(np.sum(~observed_event & forecast_event))
            detection_rows.append(
                {
                    "gauge_mode": mode,
                    "model": model,
                    "events": int(observed_event.sum()),
                    "n_basins": int(issues["station_id"].nunique()),
                    "hits": hit,
                    "misses": miss,
                    "false_alarms": false_alarm,
                    "POD": hit / (hit + miss) if hit + miss else np.nan,
                    "FAR": false_alarm / (hit + false_alarm) if hit + false_alarm else np.nan,
                    "CSI": hit / (hit + miss + false_alarm) if hit + miss + false_alarm else np.nan,
                }
            )
        event_rows.append(pd.concat(long_parts, ignore_index=True))
    if not event_rows:
        raise ValueError("No event issues survived exact-support screening.")
    return pd.concat(event_rows, ignore_index=True), pd.DataFrame(detection_rows)


def load_or_build_pretest_flow_thresholds(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    event_quantile: float = 0.95,
    cutoff: str = "2014-12-31T23:00:00.000000000",
) -> pd.DataFrame:
    """Load the shared leakage-free Q90/Q95/Q99 threshold cache.

    The shared builder converts hourly CAMELS-H discharge to mm/h and uses
    observations no later than 2014-12-31 23:00. Only the three precomputed
    sensitivity levels are accepted so an arbitrary test-informed threshold
    cannot enter this figure accidentally.
    """

    supported = (0.90, 0.95, 0.99)
    if not any(np.isclose(event_quantile, value) for value in supported):
        raise ValueError("event_quantile must be one of 0.90, 0.95, or 0.99.")
    results = Path(results_dir).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    cache = results / "step3_cache" / "pretest_flow_thresholds.csv"
    if not cache.is_file():
        build_pretest_flow_thresholds(
            project_root=results.parent,
            camels_root=camels,
            output_path=cache,
        )
    frame = pd.read_csv(cache, dtype={"station_id": "string"})
    frame["station_id"] = frame["station_id"].map(normalize_station_id)
    cohort = load_analysis_cohort(results)
    cohort_ids = set(cohort["station_id"])
    frame = frame.loc[frame["station_id"].isin(cohort_ids)].copy()
    required = {
        "station_id",
        "pretest_end",
        "n_pretest_observations",
        "q90_mm_h",
        "q95_mm_h",
        "q99_mm_h",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"pre-test flow-threshold cache is missing: {missing}")
    if set(frame["pretest_end"].astype(str)) != {cutoff}:
        raise ValueError("flow thresholds were not frozen through 2014-12-31 23:00.")
    if frame["station_id"].duplicated().any():
        raise ValueError("pre-test flow-threshold cache has duplicate stations.")
    if set(frame["station_id"]) != cohort_ids:
        raise ValueError(
            "pre-test flow-threshold cache does not cover the canonical "
            f"{EXPECTED_ANALYSIS_COHORT_SIZE}-basin cohort."
        )
    if frame[["q90_mm_h", "q95_mm_h", "q99_mm_h"]].isna().any().any():
        raise ValueError("pre-test flow-threshold cache contains missing thresholds.")
    return frame


def event_metrics_from_cache(
    cache: str | Path,
    lstm_predictions_path: str | Path = DEFAULT_LSTM_PREDICTIONS,
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    event_quantile: float = 0.95,
    minimum_valid_leads: int = 39,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream completed Parquet parts into compact issue-event diagnostics."""

    root = Path(cache).expanduser().resolve()
    jobs, progress = _complete_prediction_jobs(root)
    if len(jobs) != 11:
        raise FileNotFoundError(
            f"The calibrated prediction cache is incomplete ({progress})."
        )
    suffix = (
        f"pretest_q{int(round(event_quantile * 1000)):03d}_"
        f"min{minimum_valid_leads}"
    )
    derived_root = root.parent
    event_cache = derived_root / f"figure06_event_metrics_{suffix}.parquet"
    detection_cache = derived_root / f"figure06_detection_metrics_{suffix}.csv"
    metadata_cache = derived_root / f"figure06_event_metrics_{suffix}.metadata.json"
    cohort = load_analysis_cohort(results_dir)
    cohort_ids = set(cohort["station_id"])
    cohort_hash = cohort_id_sha256(cohort_ids)
    source_metadata = _event_cache_source_metadata(root, lstm_predictions_path)
    expected_metadata = {
        "schema_version": 3,
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": cohort_hash,
        "event_quantile": float(event_quantile),
        "minimum_valid_leads": int(minimum_valid_leads),
        **source_metadata,
    }
    existing_metadata: dict[str, Any] = {}
    if metadata_cache.is_file():
        try:
            existing_metadata = json.loads(metadata_cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_metadata = {}
    if (
        event_cache.is_file()
        and detection_cache.is_file()
        and all(existing_metadata.get(key) == value for key, value in expected_metadata.items())
    ):
        return pd.read_parquet(event_cache), pd.read_csv(detection_cache)

    threshold_table = load_or_build_pretest_flow_thresholds(
        results_dir=results_dir,
        camels_root=camels_root,
        event_quantile=event_quantile,
    )
    threshold_column = f"q{int(round(event_quantile * 100)):02d}_mm_h"
    thresholds = threshold_table.set_index("station_id")[threshold_column]
    event_parts: list[pd.DataFrame] = []
    detection_parts: list[pd.DataFrame] = []
    for job in jobs:
        manifest = json.loads((job / "completion.json").read_text(encoding="utf-8"))
        if manifest.get("analysis_cohort_sha256") != cohort_hash:
            raise ValueError(
                f"prediction-cache job {job} does not use the canonical cohort."
            )
        if int(manifest.get("issue_stride_hours", -1)) != DAILY_ISSUE_STRIDE_HOURS:
            raise ValueError(f"prediction-cache job {job} does not use daily issues.")
        for item in manifest["parts"]:
            predictions = _read_prediction_cache(job / str(item["part"]))
            predictions = predictions.loc[
                predictions["station_id"].isin(cohort_ids)
            ].copy()
            if predictions.empty:
                continue
            events, detection = event_metrics_from_predictions(
                predictions,
                lstm_predictions_path,
                event_quantile=event_quantile,
                event_thresholds=thresholds,
                minimum_valid_leads=minimum_valid_leads,
            )
            event_parts.append(events)
            detection_parts.append(detection)
    combined_events = pd.concat(event_parts, ignore_index=True)
    counts = (
        pd.concat(detection_parts, ignore_index=True)
        .groupby(["gauge_mode", "model"], observed=True)[
            ["events", "n_basins", "hits", "misses", "false_alarms"]
        ]
        .sum()
        .reset_index()
    )
    counts["POD"] = counts["hits"] / (counts["hits"] + counts["misses"])
    counts["FAR"] = counts["false_alarms"] / (
        counts["hits"] + counts["false_alarms"]
    )
    counts["CSI"] = counts["hits"] / (
        counts["hits"] + counts["misses"] + counts["false_alarms"]
    )
    event_cache.parent.mkdir(parents=True, exist_ok=True)
    combined_events.to_parquet(event_cache, index=False, compression="zstd")
    counts.to_csv(detection_cache, index=False)
    metadata = {
        **expected_metadata,
        "event_metric_rows": int(len(combined_events)),
        "event_metric_basins": int(combined_events["station_id"].nunique()),
        "detection_rows": int(len(counts)),
        "threshold_source": "hourly observations through 2014-12-31 23:00",
    }
    temporary_metadata = metadata_cache.with_name(f".{metadata_cache.name}.tmp")
    temporary_metadata.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_metadata.replace(metadata_cache)
    return combined_events, counts


def _event_status_figure(
    cache: Path,
    *,
    output_dir: str | Path,
    dpi: int,
    progress: str = "0/11 frozen inference jobs complete",
) -> FigurePaths:
    _style()
    fig, ax = plt.subplots(figsize=(7.25, 4.6), constrained_layout=True)
    ax.set_axis_off()
    ax.add_patch(
        mpl.patches.FancyBboxPatch(
            (0.03, 0.69),
            0.94,
            0.22,
            boxstyle="round,pad=0.02",
            transform=ax.transAxes,
            facecolor=COLORS["sand"],
            edgecolor=COLORS["terracotta"],
            lw=1.1,
        )
    )
    ax.text(0.5, 0.82, "EVENT DIAGNOSTIC PENDING ROW-LEVEL INFERENCE", transform=ax.transAxes, ha="center", va="center", fontsize=12, fontweight="bold", color=COLORS["rust"])
    ax.text(0.5, 0.755, "No flood metric is reconstructed from aggregate NSE/KGE/RMSE/MAE.", transform=ax.transAxes, ha="center", va="center", fontsize=9)
    ax.text(0.5, 0.715, progress, transform=ax.transAxes, ha="center", va="center", fontsize=8, fontweight="bold")
    try:
        cache_label = str(cache.relative_to(PROJECT_ROOT))
    except ValueError:
        cache_label = str(cache)
    blocks = [
        (0.04, 0.45, "Required cache", cache_label),
        (0.52, 0.45, "Exact comparison", "Join MFQ-X and MF-LSTM by basin, issue, verification time, and lead."),
        (0.04, 0.17, "Event definition", "Station Q95 threshold from hourly observations through 2014; all 39 requested leads required for each issue."),
        (0.52, 0.17, "Planned evidence", "Peak error, timing error, and POD/FAR/CSI for gauged and ungauged experiments."),
    ]
    for x, y, title, body in blocks:
        ax.add_patch(mpl.patches.FancyBboxPatch((x, y), 0.44, 0.19, boxstyle="round,pad=0.014", transform=ax.transAxes, facecolor=COLORS["pale_grey"], edgecolor=COLORS["light_grey"], lw=0.7))
        ax.text(x + 0.02, y + 0.145, title, transform=ax.transAxes, ha="left", va="center", fontsize=9, fontweight="bold")
        ax.text(
            x + 0.02,
            y + 0.115,
            textwrap.fill(body, width=48),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.1,
            linespacing=1.25,
        )
    ax.text(0.5, 0.04, "This status panel is deliberate: event behavior cannot be inferred honestly from retained basin-level averages.", transform=ax.transAxes, ha="center", va="center", fontsize=7.5, style="italic")
    return _save(fig, output_dir, "Figure_06_flood_extremes", dpi=dpi, status="awaiting_row_predictions")


def plot_figure06_flood_extremes(
    *,
    event_cache: str | Path = DEFAULT_EVENT_CACHE,
    lstm_predictions_path: str | Path = DEFAULT_LSTM_PREDICTIONS,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    event_quantile: float = 0.95,
    minimum_valid_leads: int = 39,
    dpi: int = 600,
    style: Mapping[str, Any] | None = None,
) -> FigurePaths:
    """Plot peak magnitude, timing, and event detection for both experiments."""

    cache = Path(event_cache).expanduser().resolve()
    jobs, progress = _complete_prediction_jobs(cache) if cache.exists() else ([], "0/11 frozen inference jobs complete")
    if len(jobs) != 11:
        return _event_status_figure(
            cache, output_dir=output_dir, dpi=dpi, progress=progress
        )
    _style(style)
    events, detection = event_metrics_from_cache(
        cache,
        lstm_predictions_path,
        results_dir=results_dir,
        camels_root=camels_root,
        event_quantile=event_quantile,
        minimum_valid_leads=minimum_valid_leads,
    )
    data_dir = Path(output_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    event_path = data_dir / "Figure_06_flood_extremes_event_metrics.csv"
    detection_path = data_dir / "Figure_06_flood_extremes_detection_metrics.csv"
    events.to_csv(event_path, index=False)
    detection.to_csv(detection_path, index=False)

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.95), constrained_layout=True)
    palette = {"MFGAP-X": MFQ_COLOR, "MF-LSTM": LSTM_COLOR}
    line_styles = {"MFGAP-X": "-", "MF-LSTM": "--"}
    model_order = ("MFGAP-X", "MF-LSTM")
    letters = iter("abcdef")
    for row, mode in enumerate(("gauged", "ungauged")):
        subset = events.loc[events["gauge_mode"].eq(mode)]
        score = detection.loc[detection["gauge_mode"].eq(mode)]
        ax = axes[row, 0]
        for model in model_order:
            values = subset.loc[
                subset["model"].eq(model), "absolute_peak_error_pct"
            ]
            sns.ecdfplot(
                x=values,
                ax=ax,
                color=palette[model],
                linestyle=line_styles[model],
                lw=1.55,
            )
        ax.set_xlabel("Absolute peak error [%]")
        ax.set_ylabel("Cumulative fraction [-]")
        ax.set_xscale("symlog", linthresh=10, linscale=0.8, base=10)
        ax.set_xlim(0, 10_000)
        ax.set_xticks([0, 10, 100, 1_000, 10_000])
        ax.set_xticklabels(["0", "10", "100", "1,000", "10,000"])
        _panel_label(ax, next(letters))
        _tidy(ax)

        ax = axes[row, 1]
        absolute_timing = subset.assign(
            absolute_peak_timing_error_h=subset["peak_timing_error_h"].abs()
        )
        for model in model_order:
            values = absolute_timing.loc[
                absolute_timing["model"].eq(model),
                "absolute_peak_timing_error_h",
            ]
            sns.ecdfplot(
                x=values,
                ax=ax,
                color=palette[model],
                linestyle=line_styles[model],
                lw=1.55,
            )
        ax.set_xscale("symlog", linthresh=1, linscale=0.8, base=10)
        ax.set_xlim(0, 240)
        ax.set_xticks([0, 1, 6, 24, 240])
        ax.set_xticklabels(["0", "1", "6", "24", "240"])
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Absolute peak-timing error [h]")
        ax.set_ylabel("")
        _panel_label(ax, next(letters))
        _tidy(ax)

        ax = axes[row, 2]
        score_names = ("POD", "FAR", "CSI")
        x = np.arange(len(score_names), dtype=float)
        width = 0.36
        indexed_score = score.set_index("model")
        for offset, model in zip((-width / 2, width / 2), model_order, strict=True):
            values = indexed_score.reindex([model]).loc[model, list(score_names)]
            ax.bar(
                x + offset,
                values.to_numpy(dtype=float),
                width=width,
                color=palette[model],
                edgecolor="white",
                linewidth=0.45,
            )
        ax.set_ylim(0, 1)
        ax.set_xticks(x, ["POD ↑", "FAR ↓", "CSI ↑"])
        ax.set_xlabel("")
        ax.set_ylabel("Event-detection score [-]")
        _panel_label(ax, next(letters))
        _tidy(ax)
        axes[row, -1].annotate(
            "Gauged" if mode == "gauged" else "Ungauged",
            xy=(1.0, 0.5),
            xycoords="axes fraction",
            xytext=(12, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            rotation=-90,
            fontsize=7.4,
            fontweight="bold",
            color=COLORS["ink"],
            annotation_clip=False,
        )
    axes[0, 0].set_title("Peak-magnitude error", pad=5)
    axes[0, 1].set_title("Peak-timing error\n(lower is better)", pad=5)
    axes[0, 2].set_title("Flood-event detection", pad=5)
    legend = [
        Line2D(
            [0],
            [0],
            color=palette[model],
            ls=line_styles[model],
            lw=1.7,
            label=DISPLAY_MODEL[model],
        )
        for model in model_order
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    return _save(fig, output_dir, "Figure_06_flood_extremes", dpi=dpi, data=event_path)


def _geology_family(value: Any) -> str:
    text = str(value).strip().lower()
    if "unconsolidated" in text:
        return "Unconsolidated"
    if "metamorph" in text:
        return "Metamorphic"
    if any(token in text for token in ("plutonic", "volcanic", "pyroclastic", "igneous")):
        return "Igneous"
    return "Sedimentary"


def _bootstrap_median_interval(
    values: np.ndarray,
    *,
    seed: int,
    repetitions: int,
) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    for start in range(0, repetitions, 250):
        stop = min(start + 250, repetitions)
        samples = rng.choice(finite, size=(stop - start, len(finite)), replace=True)
        estimates[start:stop] = np.median(samples, axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(np.median(finite)), float(lower), float(upper)


def condition_summary(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    gauged_lead: int = 24,
    ungauged_lead: int = 1,
    bootstrap_repetitions: int = 2000,
    seed: int = 110,
) -> pd.DataFrame:
    """Return station-balanced gain summaries by climate, geology, and area."""

    data = load_step3_data(results_dir, camels_root)
    metadata = data.metadata[["station_id", "drainage_area_km2"]].copy()
    metadata["station_id"] = metadata["station_id"].map(normalize_station_id)
    attributes = data.attributes[["station_id", "aridity", "frac_snow"]].copy()
    attributes["station_id"] = attributes["station_id"].map(normalize_station_id)
    geol_path = Path(camels_root).expanduser().resolve() / "attributes" / "camels_attributes_v2.0" / "camels_geol.txt"
    geology = pd.read_csv(geol_path, sep=";", dtype={"gauge_id": "string"})
    geology["station_id"] = geology["gauge_id"].map(normalize_station_id)
    geology["geology"] = geology["geol_1st_class"].map(_geology_family)
    context = metadata.merge(attributes, on="station_id", validate="one_to_one").merge(
        geology[["station_id", "geology"]], on="station_id", how="left", validate="one_to_one"
    )
    dry = context["aridity"] > 1.0
    snow = context["frac_snow"] >= 0.20
    context["climate"] = np.select(
        [~dry & ~snow, ~dry & snow, dry & ~snow, dry & snow],
        ["Humid / rain", "Humid / snow", "Dry / rain", "Dry / snow"],
        default="Unclassified",
    )
    context["area"] = pd.cut(
        context["drainage_area_km2"],
        bins=[0, 100, 500, 1000, np.inf],
        labels=[r"<100", r"100–500", r"500–1000", r"$\geq 1000$"],
        include_lowest=True,
        right=False,
    ).astype("string")

    orders = {
        "climate": ["Humid / rain", "Humid / snow", "Dry / rain", "Dry / snow"],
        "geology": ["Igneous", "Metamorphic", "Sedimentary", "Unconsolidated"],
        "area": [r"<100", r"100–500", r"500–1000", r"$\geq 1000$"],
    }
    rows: list[dict[str, Any]] = []
    for mode, lead in (("gauged", gauged_lead), ("ungauged", ungauged_lead)):
        frame = data.calibrated.loc[
            data.calibrated["gauge_mode"].eq(mode)
            & data.calibrated["lead_hours"].eq(int(lead))
        ].merge(context, on="station_id", how="left", validate="one_to_one")
        for family, order in orders.items():
            for group_index, group in enumerate(order):
                selected = frame.loc[frame[family].eq(group)]
                for metric_index, (metric, column) in enumerate(
                    (("NSE", "mfgap_minus_lstm_nse"), ("KGE", "mfgap_minus_lstm_kge"))
                ):
                    median, lower, upper = _bootstrap_median_interval(
                        selected[column].to_numpy(dtype=float),
                        seed=seed + 1000 * (0 if mode == "gauged" else 1) + 100 * list(orders).index(family) + 10 * group_index + metric_index,
                        repetitions=bootstrap_repetitions,
                    )
                    rows.append(
                        {
                            "gauge_mode": mode,
                            "lead_hours": int(lead),
                            "condition_family": family,
                            "group": group,
                            "metric": metric,
                            "n_basins": int(len(selected)),
                            "median_gain": median,
                            "ci_lower": lower,
                            "ci_upper": upper,
                        }
                    )
    return pd.DataFrame(rows)


def plot_figure07_condition_stratification(
    *,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    gauged_lead: int = 24,
    ungauged_lead: int = 1,
    bootstrap_repetitions: int = 2000,
    seed: int = 110,
    dpi: int = 600,
    style: Mapping[str, Any] | None = None,
) -> FigurePaths:
    """Plot paired NSE/KGE gains across climate, geology, and basin size."""

    _style(style)
    summary = condition_summary(
        results_dir=results_dir,
        camels_root=camels_root,
        gauged_lead=gauged_lead,
        ungauged_lead=ungauged_lead,
        bootstrap_repetitions=bootstrap_repetitions,
        seed=seed,
    )
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "Figure_07_condition_stratification_summary.csv"
    summary.to_csv(data_path, index=False)
    orders = {
        "climate": ["Humid / rain", "Humid / snow", "Dry / rain", "Dry / snow"],
        "geology": ["Igneous", "Metamorphic", "Sedimentary", "Unconsolidated"],
        "area": [r"<100", r"100–500", r"500–1000", r"$\geq 1000$"],
    }
    headings = {
        "climate": "Climate regime",
        "geology": "Dominant geology",
        "area": r"Drainage area [km$^2$]",
    }
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.15), sharey=True, constrained_layout=True)
    letters = iter("abcdef")
    colors = {"NSE": NSE_COLOR, "KGE": KGE_COLOR}
    markers = {"NSE": "o", "KGE": "s"}
    for row, (mode, lead) in enumerate((("gauged", gauged_lead), ("ungauged", ungauged_lead))):
        for col, (family, order) in enumerate(orders.items()):
            ax = axes[row, col]
            panel = summary.loc[
                summary["gauge_mode"].eq(mode)
                & summary["condition_family"].eq(family)
            ]
            x = np.arange(len(order), dtype=float)
            for metric, offset in (("NSE", -0.10), ("KGE", 0.10)):
                values = panel.loc[panel["metric"].eq(metric)].set_index("group").reindex(order)
                median = values["median_gain"].to_numpy(dtype=float)
                lower = values["ci_lower"].to_numpy(dtype=float)
                upper = values["ci_upper"].to_numpy(dtype=float)
                ax.errorbar(
                    x + offset,
                    median,
                    yerr=np.vstack((median - lower, upper - median)),
                    fmt=markers[metric],
                    ms=4.7,
                    color=colors[metric],
                    capsize=2.4,
                    elinewidth=1.0,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    label=rf"$\Delta${metric}",
                    zorder=3,
                )
            counts = panel.loc[panel["metric"].eq("NSE")].set_index("group").reindex(order)["n_basins"].fillna(0).astype(int)
            transform = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
            for position, count in zip(x, counts, strict=True):
                ax.text(position, 0.985, f"n={count}", transform=transform, ha="center", va="top", fontsize=6.2, color=COLORS["warm_grey"])
            ax.axhline(0, color=COLORS["warm_grey"], lw=0.75, ls="--", zorder=1)
            if family == "climate":
                tick_labels = [label.replace(" / ", "\n") for label in order]
                rotation, alignment = 0, "center"
            elif family == "geology":
                tick_labels = order
                rotation, alignment = 18, "right"
            else:
                tick_labels = order
                rotation, alignment = 0, "center"
            ax.set_xticks(x, tick_labels, rotation=rotation, ha=alignment)
            ax.tick_params(axis="x", labelsize=6.6)
            ax.set_xlabel("")
            if row == 0:
                ax.set_title(headings[family], pad=5)
            if col == 0:
                ax.set_ylabel("Accuracy gain [-]")
            _panel_label(ax, next(letters))
            _tidy(ax)
        row_label = f"Gauged ({int(lead)}h)" if mode == "gauged" else "Ungauged"
        axes[row, -1].annotate(
            row_label,
            xy=(1.0, 0.5),
            xycoords="axes fraction",
            xytext=(12, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            rotation=-90,
            fontsize=7.4,
            fontweight="bold",
            color=COLORS["ink"],
            annotation_clip=False,
        )
    handles = [
        Line2D([0], [0], color=NSE_COLOR, marker="o", ls="", label=r"$\Delta$NSE"),
        Line2D([0], [0], color=KGE_COLOR, marker="s", ls="", label=r"$\Delta$KGE"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
    )
    return _save(fig, output_dir, "Figure_07_condition_stratification", dpi=dpi, data=data_path)


__all__ = [
    "DEFAULT_EVENT_CACHE",
    "DEFAULT_OUTPUT_DIR",
    "FigurePaths",
    "condition_summary",
    "event_metrics_from_cache",
    "event_metrics_from_predictions",
    "load_or_build_pretest_flow_thresholds",
    "plot_figure04_gauged_performance",
    "plot_figure05_ungauged_performance",
    "plot_figure06_flood_extremes",
    "plot_figure07_condition_stratification",
]
