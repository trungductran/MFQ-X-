"""Build supplementary spatial diagnostic maps for the MFQ-X paper.

Figure S2 maps the difference between basin-median absolute peak errors.
Figure S3 maps central 90% interval coverage error at 1 h and 240 h.
All calculations use the fixed 503-basin cohort and daily test issues.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .paths import STATE_BOUNDARY

from .analysis_cohort import EXPECTED_ANALYSIS_COHORT_SIZE
from .figure_style import COLORS, DIVERGING_CMAP, apply_reference_style, panel_title


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "Results"
OUTPUT_DIR = RESULTS_DIR / "figures" / "step3_main"
SUBMISSION_FIGURE_DIR = PROJECT_ROOT / "Results" / "figures" / "spatial"
STATE_SHAPEFILE = STATE_BOUNDARY

PEAK_SOURCE = (
    RESULTS_DIR
    / "step3_cache"
    / "figure06_event_metrics_pretest_q950_min39.parquet"
)
PROBABILISTIC_SOURCE = (
    RESULTS_DIR / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv"
)
COHORT_SOURCE = RESULTS_DIR / "step2_analysis_cohort_503.csv"
NSE_SOURCE = RESULTS_DIR / "step2_mfgap_calibrated_lstm_common_support_metrics.csv"

MAP_XLIM = (-2.55e6, 2.35e6)
MAP_YLIM = (0.15e6, 3.25e6)
MODE_LABELS = {"gauged": "Gauged", "ungauged": "Ungauged"}


def _station_id(values: pd.Series) -> pd.Series:
    return values.astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(8)


def _load_metadata(path: Path = COHORT_SOURCE) -> pd.DataFrame:
    metadata = pd.read_csv(path, dtype={"station_id": "string"})
    metadata["station_id"] = _station_id(metadata["station_id"])
    required = {
        "station_id",
        "longitude",
        "latitude",
        "agg_ecoregion_code",
        "agg_ecoregion_name",
    }
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise KeyError(f"Cohort metadata are missing columns: {missing}")
    if len(metadata) != EXPECTED_ANALYSIS_COHORT_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_ANALYSIS_COHORT_SIZE} cohort rows, found {len(metadata)}."
        )
    if metadata["station_id"].duplicated().any():
        raise ValueError("Cohort metadata contain duplicate station IDs.")
    return metadata


def _load_states(path: Path = STATE_SHAPEFILE) -> gpd.GeoDataFrame:
    states = gpd.read_file(path)
    if "STUSPS" in states:
        states = states.loc[
            ~states["STUSPS"].isin(["AK", "HI", "PR", "GU", "VI", "MP", "AS"])
        ]
    return states.to_crs("EPSG:5070")


def _station_geodata(frame: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        frame.copy(),
        geometry=gpd.points_from_xy(frame["longitude"], frame["latitude"]),
        crs="EPSG:4326",
    ).to_crs("EPSG:5070")


def _draw_map_base(ax: mpl.axes.Axes, states: gpd.GeoDataFrame) -> None:
    states.plot(
        ax=ax,
        facecolor=COLORS["pale_grey"],
        edgecolor="#A9A096",
        linewidth=0.35,
        zorder=1,
    )
    ax.set_xlim(*MAP_XLIM)
    ax.set_ylim(*MAP_YLIM)
    ax.set_axis_off()


def _save_figure(
    fig: mpl.figure.Figure,
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(
        pdf,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Title": stem,
            "Author": "MFQ-X analysis",
            "Subject": "Spatial diagnostics for daily 2015-2025 test forecasts",
        },
    )
    plt.close(fig)
    return png, pdf


def _copy_outputs(paths: tuple[Path, Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copy2(path, destination / path.name)


def build_peak_error_data(
    peak_source: Path = PEAK_SOURCE,
    metadata_source: Path = COHORT_SOURCE,
) -> pd.DataFrame:
    """Return one peak-magnitude comparison row per basin and experiment."""

    columns = [
        "gauge_mode",
        "station_id",
        "issue_time",
        "model",
        "absolute_peak_error_pct",
    ]
    events = pd.read_parquet(peak_source, columns=columns)
    events["station_id"] = _station_id(events["station_id"])
    if set(events["model"].astype(str)) != {"MFGAP-X", "MF-LSTM"}:
        raise ValueError("Peak-event cache does not contain both model families.")

    grouped = (
        events.groupby(["gauge_mode", "station_id", "model"], observed=True)
        .agg(
            median_absolute_peak_error_pct=("absolute_peak_error_pct", "median"),
            event_issue_count=("issue_time", "nunique"),
        )
        .reset_index()
    )
    errors = grouped.pivot(
        index=["gauge_mode", "station_id"],
        columns="model",
        values="median_absolute_peak_error_pct",
    )
    counts = grouped.pivot(
        index=["gauge_mode", "station_id"],
        columns="model",
        values="event_issue_count",
    )
    if errors.isna().any().any():
        raise ValueError("A basin is missing peak-error results for one model.")
    if not counts["MFGAP-X"].equals(counts["MF-LSTM"]):
        raise ValueError("The two peak-error models do not share event-window support.")

    basin = errors.rename(
        columns={
            "MFGAP-X": "mfqx_median_absolute_peak_error_pct",
            "MF-LSTM": "mflstm_median_absolute_peak_error_pct",
        }
    ).reset_index()
    basin["event_issue_count"] = counts["MFGAP-X"].to_numpy(dtype=int)
    basin["peak_error_reduction_pp"] = (
        basin["mflstm_median_absolute_peak_error_pct"]
        - basin["mfqx_median_absolute_peak_error_pct"]
    )

    metadata = _load_metadata(metadata_source)
    basin = basin.merge(metadata, on="station_id", how="left", validate="many_to_one")
    for mode, part in basin.groupby("gauge_mode", observed=True):
        if len(part) != EXPECTED_ANALYSIS_COHORT_SIZE:
            raise ValueError(
                f"Peak-error map has {len(part)} {mode} basins, expected "
                f"{EXPECTED_ANALYSIS_COHORT_SIZE}."
            )
    return basin


def build_coverage_data(
    probabilistic_source: Path = PROBABILISTIC_SOURCE,
    metadata_source: Path = COHORT_SOURCE,
) -> pd.DataFrame:
    """Return 90% coverage diagnostics for 1 h and 240 h."""

    frame = pd.read_csv(probabilistic_source, dtype={"station_id": "string"})
    frame["station_id"] = _station_id(frame["station_id"])
    frame = frame.loc[
        frame["metric_reportable"].astype(bool)
        & frame["lead_hours"].isin([1, 240])
    ].copy()
    frame["coverage_error_pp"] = 100.0 * (frame["coverage_90"] - 0.90)
    frame["absolute_coverage_error_pp"] = frame["coverage_error_pp"].abs()
    metadata = _load_metadata(metadata_source)
    frame = frame.merge(metadata, on="station_id", how="left", validate="many_to_one")

    if frame.duplicated(["gauge_mode", "station_id", "lead_hours"]).any():
        raise ValueError("Coverage map data contain duplicate basin-lead rows.")
    for mode in ("gauged", "ungauged"):
        for lead in (1, 240):
            size = len(
                frame.loc[
                    frame["gauge_mode"].eq(mode) & frame["lead_hours"].eq(lead)
                ]
            )
            if size != EXPECTED_ANALYSIS_COHORT_SIZE:
                raise ValueError(
                    f"Coverage map has {size} rows for {mode} +{lead} h, "
                    f"expected {EXPECTED_ANALYSIS_COHORT_SIZE}."
                )
    return frame


def plot_peak_error_map(
    data: pd.DataFrame,
    *,
    output_dir: Path = OUTPUT_DIR,
    submission_dir: Path | None = SUBMISSION_FIGURE_DIR,
    state_shapefile: Path = STATE_SHAPEFILE,
) -> tuple[Path, Path, float]:
    """Plot Figure S2 and return output paths and the color limit."""

    apply_reference_style()
    states = _load_states(state_shapefile)
    points = _station_geodata(data)
    cap = float(data["peak_error_reduction_pp"].abs().quantile(0.95))
    norm = mcolors.TwoSlopeNorm(vmin=-cap, vcenter=0.0, vmax=cap)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), constrained_layout=True)
    for letter, mode, ax in zip("ab", ("gauged", "ungauged"), axes, strict=True):
        _draw_map_base(ax, states)
        subset = points.loc[points["gauge_mode"].eq(mode)].copy()
        subset["display_value"] = subset["peak_error_reduction_pp"].clip(-cap, cap)
        subset.plot(
            ax=ax,
            column="display_value",
            cmap=DIVERGING_CMAP,
            norm=norm,
            markersize=11.5,
            edgecolor="white",
            linewidth=0.20,
            alpha=0.94,
            zorder=3,
        )
        panel_title(ax, letter, MODE_LABELS[mode])
        win = 100.0 * float((subset["peak_error_reduction_pp"] > 0).mean())
        ax.text(
            0.50,
            0.015,
            f"n={len(subset)} | MFQ-X lower: {win:.1f}%",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.3},
        )

    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING_CMAP)
    colorbar = fig.colorbar(
        scalar,
        ax=axes,
        location="bottom",
        shrink=0.68,
        aspect=36,
        pad=0.025,
        extend="both",
    )
    colorbar.set_label(
        "Peak-error reduction [percentage points]; positive favors MFQ-X"
    )
    colorbar.ax.tick_params(labelsize=7.0)
    paths = _save_figure(fig, output_dir, "Figure_S2_peak_error_spatial")
    if submission_dir is not None:
        _copy_outputs(paths, submission_dir)
    return paths[0], paths[1], cap


def plot_coverage_map(
    data: pd.DataFrame,
    *,
    output_dir: Path = OUTPUT_DIR,
    submission_dir: Path | None = SUBMISSION_FIGURE_DIR,
    state_shapefile: Path = STATE_SHAPEFILE,
) -> tuple[Path, Path, float]:
    """Plot Figure S3 and return output paths and the color limit."""

    apply_reference_style()
    states = _load_states(state_shapefile)
    points = _station_geodata(data)
    cap = float(data["coverage_error_pp"].abs().quantile(0.95))
    norm = mcolors.TwoSlopeNorm(vmin=-cap, vcenter=0.0, vmax=cap)

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.55), constrained_layout=True)
    panels = (
        ("a", "gauged", 1),
        ("b", "gauged", 240),
        ("c", "ungauged", 1),
        ("d", "ungauged", 240),
    )
    for (letter, mode, lead), ax in zip(panels, axes.flat, strict=True):
        _draw_map_base(ax, states)
        subset = points.loc[
            points["gauge_mode"].eq(mode) & points["lead_hours"].eq(lead)
        ].copy()
        subset["display_value"] = subset["coverage_error_pp"].clip(-cap, cap)
        subset.plot(
            ax=ax,
            column="display_value",
            cmap=DIVERGING_CMAP,
            norm=norm,
            markersize=8.2,
            edgecolor="white",
            linewidth=0.18,
            alpha=0.94,
            zorder=3,
        )
        panel_title(ax, letter, f"{MODE_LABELS[mode]} | +{lead} h")
        median = float(subset["coverage_error_pp"].median())
        ax.text(
            0.50,
            0.015,
            f"n={len(subset)} | median={median:+.1f} pp",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.3},
        )

    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=DIVERGING_CMAP)
    colorbar = fig.colorbar(
        scalar,
        ax=axes,
        location="bottom",
        shrink=0.64,
        aspect=38,
        pad=0.02,
        extend="both",
    )
    colorbar.set_label(
        "90% coverage error [percentage points]; 0 is nominal coverage"
    )
    colorbar.ax.tick_params(labelsize=7.0)
    paths = _save_figure(fig, output_dir, "Figure_S3_coverage_spatial")
    if submission_dir is not None:
        _copy_outputs(paths, submission_dir)
    return paths[0], paths[1], cap


def _nse_correlations(
    peak: pd.DataFrame,
    coverage: pd.DataFrame,
    nse_source: Path = NSE_SOURCE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparison = pd.read_csv(nse_source, dtype={"station_id": "string"})
    comparison["station_id"] = _station_id(comparison["station_id"])
    comparison = comparison.loc[comparison["metric_reportable"].astype(bool)].copy()

    peak_rows: list[dict[str, Any]] = []
    for mode in ("gauged", "ungauged"):
        basin = peak.loc[
            peak["gauge_mode"].eq(mode),
            ["station_id", "peak_error_reduction_pp"],
        ]
        for lead in (1, 24, 120, 240):
            nse = comparison.loc[
                comparison["gauge_mode"].eq(mode)
                & comparison["lead_hours"].eq(lead),
                ["station_id", "mfgap_minus_lstm_nse"],
            ]
            joined = basin.merge(nse, on="station_id", validate="one_to_one")
            rho = spearmanr(
                joined["peak_error_reduction_pp"],
                joined["mfgap_minus_lstm_nse"],
            ).statistic
            peak_rows.append(
                {
                    "gauge_mode": mode,
                    "lead_hours": lead,
                    "spearman_rho_peak_reduction_vs_nse_gain": float(rho),
                }
            )

    coverage_rows: list[dict[str, Any]] = []
    for mode in ("gauged", "ungauged"):
        for lead in (1, 240):
            basin = coverage.loc[
                coverage["gauge_mode"].eq(mode)
                & coverage["lead_hours"].eq(lead),
                ["station_id", "coverage_error_pp", "absolute_coverage_error_pp"],
            ]
            nse = comparison.loc[
                comparison["gauge_mode"].eq(mode)
                & comparison["lead_hours"].eq(lead),
                ["station_id", "mfgap_minus_lstm_nse"],
            ]
            joined = basin.merge(nse, on="station_id", validate="one_to_one")
            signed = spearmanr(
                joined["coverage_error_pp"], joined["mfgap_minus_lstm_nse"]
            ).statistic
            absolute = spearmanr(
                joined["absolute_coverage_error_pp"],
                joined["mfgap_minus_lstm_nse"],
            ).statistic
            coverage_rows.append(
                {
                    "gauge_mode": mode,
                    "lead_hours": lead,
                    "spearman_rho_signed_coverage_error_vs_nse_gain": float(signed),
                    "spearman_rho_absolute_coverage_error_vs_nse_gain": float(absolute),
                }
            )
    return peak_rows, coverage_rows


def build_summary(
    peak: pd.DataFrame,
    coverage: pd.DataFrame,
    *,
    peak_cap: float,
    coverage_cap: float,
) -> dict[str, Any]:
    peak_modes: dict[str, Any] = {}
    for mode, part in peak.groupby("gauge_mode", observed=True):
        regions = (
            part.groupby("agg_ecoregion_name", observed=True)[
                "peak_error_reduction_pp"
            ]
            .median()
            .sort_values(ascending=False)
        )
        peak_modes[str(mode)] = {
            "n_basins": int(len(part)),
            "mfqx_lower_error_count": int((part["peak_error_reduction_pp"] > 0).sum()),
            "mfqx_lower_error_percent": float(
                100.0 * (part["peak_error_reduction_pp"] > 0).mean()
            ),
            "median_reduction_percentage_points": float(
                part["peak_error_reduction_pp"].median()
            ),
            "ecoregion_median_reduction_percentage_points": {
                str(key): float(value) for key, value in regions.items()
            },
        }

    coverage_panels: list[dict[str, Any]] = []
    for (mode, lead), part in coverage.groupby(
        ["gauge_mode", "lead_hours"], observed=True
    ):
        regions = (
            part.groupby("agg_ecoregion_name", observed=True)["coverage_90"]
            .median()
            .sort_values()
        )
        coverage_panels.append(
            {
                "gauge_mode": str(mode),
                "lead_hours": int(lead),
                "n_basins": int(len(part)),
                "median_coverage_90": float(part["coverage_90"].median()),
                "median_coverage_error_percentage_points": float(
                    part["coverage_error_pp"].median()
                ),
                "undercoverage_percent": float(
                    100.0 * (part["coverage_error_pp"] < 0).mean()
                ),
                "overcoverage_percent": float(
                    100.0 * (part["coverage_error_pp"] > 0).mean()
                ),
                "ecoregion_median_coverage_90": {
                    str(key): float(value) for key, value in regions.items()
                },
            }
        )

    peak_rho, coverage_rho = _nse_correlations(peak, coverage)
    return {
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "test_issue_cadence_hours": 24,
        "peak_error_definition": (
            "MF-LSTM basin-median absolute peak error minus MFQ-X basin-median "
            "absolute peak error"
        ),
        "peak_error_unit": "percentage points",
        "peak_color_limit_95th_absolute_percentile": peak_cap,
        "peak_error_by_mode": peak_modes,
        "peak_error_nse_correlations": peak_rho,
        "coverage_error_definition": "100 * (coverage_90 - 0.90)",
        "coverage_error_unit": "percentage points",
        "coverage_color_limit_95th_absolute_percentile": coverage_cap,
        "coverage_panels": coverage_panels,
        "coverage_nse_correlations": coverage_rho,
        "sources": {
            "peak_events": str(PEAK_SOURCE),
            "probabilistic_metrics": str(PROBABILISTIC_SOURCE),
            "cohort": str(COHORT_SOURCE),
            "nse_comparison": str(NSE_SOURCE),
        },
    }


def write_supporting_files(
    peak: pd.DataFrame,
    coverage: pd.DataFrame,
    summary: dict[str, Any],
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    peak_path = output_dir / "Figure_S2_peak_error_spatial_data.csv"
    coverage_path = output_dir / "Figure_S3_coverage_spatial_data.csv"
    summary_path = output_dir / "Figure_S2_S3_spatial_summary.json"
    peak.drop(columns="geometry", errors="ignore").to_csv(peak_path, index=False)
    coverage.drop(columns="geometry", errors="ignore").to_csv(
        coverage_path, index=False
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return peak_path, coverage_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--submission-dir", type=Path, default=SUBMISSION_FIGURE_DIR)
    parser.add_argument("--no-copy", action="store_true")
    args = parser.parse_args()

    submission = None if args.no_copy else args.submission_dir
    peak = build_peak_error_data()
    coverage = build_coverage_data()
    peak_png, peak_pdf, peak_cap = plot_peak_error_map(
        peak, output_dir=args.output_dir, submission_dir=submission
    )
    coverage_png, coverage_pdf, coverage_cap = plot_coverage_map(
        coverage, output_dir=args.output_dir, submission_dir=submission
    )
    summary = build_summary(
        peak, coverage, peak_cap=peak_cap, coverage_cap=coverage_cap
    )
    peak_data, coverage_data, summary_path = write_supporting_files(
        peak, coverage, summary, output_dir=args.output_dir
    )
    print(peak_png)
    print(peak_pdf)
    print(coverage_png)
    print(coverage_pdf)
    print(peak_data)
    print(coverage_data)
    print(summary_path)


if __name__ == "__main__":
    main()
