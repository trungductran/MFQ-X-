"""Publication-ready Step 3 figures 1--3.

The functions in this module deliberately keep scientific content and visual
styling separate.  Each companion notebook exposes the relevant paths,
colours, and dimensions in a short configuration cell so a figure can be
edited without rerunning the complete Step 2 workflow.

Figures
-------
1. Code-grounded MFQ-X architecture and experiment design.
2. CAMELS-H study basins and aggregated ecoregions (the Step 1 map).
3. Normalized MFQ-X and MF-LSTM training convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from .paths import STATE_BOUNDARY, ECOREGION_BOUNDARY

from .figure_style import (
    COLORS,
    ECOREGION_COLORS,
    ECOREGION_LABELS,
    ECOREGION_ORDER,
    MODEL_COLORS,
    WARM_CMAP,
    clean_axis,
    style_parameters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "Results"
DEFAULT_FIGURE_DIR = DEFAULT_RESULTS_DIR / "figures" / "step3_main"
DEFAULT_ECOREGION_PATH = ECOREGION_BOUNDARY
DEFAULT_STATE_PATH = STATE_BOUNDARY

MFGAP_COLOR = MODEL_COLORS["MFQ-X"]
LSTM_COLOR = MODEL_COLORS["MF-LSTM"]
HISTORY_COLOR = COLORS["blue"]
FUTURE_COLOR = COLORS["ochre"]
STATIC_COLOR = COLORS["earth"]
FLOW_COLOR = COLORS["rust"]
UNGAUGED_COLOR = COLORS["warm_grey"]
DECODER_COLOR = COLORS["clay"]
INK = COLORS["ink"]
MUTED = COLORS["warm_grey"]
PALE = COLORS["pale_grey"]
GRID = COLORS["grid"]
ECOREGION_NAME_MAP = ECOREGION_LABELS
MODEL_DISPLAY = {"MFGAP-X": "MFQ-X", "MF-LSTM": "MF-LSTM"}


@dataclass(frozen=True)
class OutputPaths:
    """PNG and PDF files written for one figure."""

    png: Path
    pdf: Path


def paper_style(extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the reference-paper Matplotlib configuration."""

    style: dict[str, Any] = dict(style_parameters())
    if extra:
        style.update(extra)
    return style


def _save_figure(
    fig: mpl.figure.Figure,
    output_dir: Path,
    stem: str,
    *,
    dpi: int = 600,
    close: bool = False,
) -> OutputPaths:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return OutputPaths(png=png, pdf=pdf)


def _round_box(
    ax: mpl.axes.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 1.1,
    radius: float = 0.012,
    zorder: float = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax: mpl.axes.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = MUTED,
    linewidth: float = 1.1,
    connectionstyle: str = "arc3,rad=0",
    zorder: float = 3,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=linewidth,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1.5,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def _card_text(
    ax: mpl.axes.Axes,
    x: float,
    y: float,
    title: str,
    detail: str,
    *,
    title_color: str = INK,
    title_size: float = 9.2,
    detail_size: float = 7.3,
    align: str = "left",
) -> None:
    scale = 1.0
    ax.text(
        x,
        y,
        title,
        transform=ax.transAxes,
        ha=align,
        va="top",
        fontsize=title_size * scale,
        fontweight="bold",
        color=title_color,
        zorder=5,
    )
    ax.text(
        x,
        y - 0.033,
        detail,
        transform=ax.transAxes,
        ha=align,
        va="top",
        fontsize=detail_size * scale,
        color=MUTED,
        linespacing=1.25,
        zorder=5,
    )


def plot_figure_01_framework(
    *,
    output_dir: Path = DEFAULT_FIGURE_DIR,
    figsize: tuple[float, float] = (11.4, 6.1),
    style_overrides: Mapping[str, Any] | None = None,
    save: bool = True,
) -> tuple[mpl.figure.Figure, OutputPaths | None]:
    """Draw the implemented MFQ-X architecture and experiment protocol.

    The labels are derived from ``src.step2_model.MFGAPX`` and the selected
    Step 2 run configuration.  The diagram distinguishes learned network
    components from validation-only calibration and from the experimental
    train/test protocol.
    """

    with mpl.rc_context(paper_style(style_overrides)):
        fig, ax = plt.subplots(figsize=figsize)
        fig.subplots_adjust(left=0.012, right=0.99, top=0.955, bottom=0.04)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Stage headings and separators.
        headings = [
            (0.028, "a", "Inputs at forecast issue time"),
            (0.292, "b", "Frequency-specific representation"),
            (0.675, "c", "Lead-conditioned probabilistic decoder"),
        ]
        for x, letter, label in headings:
            ax.text(x, 0.962, letter, transform=ax.transAxes, fontsize=13.0,
                    fontweight="bold", va="top")
            ax.text(x + 0.026, 0.960, label, transform=ax.transAxes, fontsize=11.5,
                    fontweight="bold", va="top")
        for x in (0.27, 0.655):
            ax.plot([x, x], [0.17, 0.93], transform=ax.transAxes,
                    color=COLORS["grid"], linewidth=0.9, linestyle=(0, (2, 3)), zorder=0)

        # Inputs.
        input_cards = [
            (0.030, 0.715, 0.215, 0.170, HISTORY_COLOR, "Historical meteorology",
             "11 NLDAS variables\n168 hourly steps (7 d)\n120 six-hourly steps (30 d)\n365 daily steps (1 y)"),
            (0.030, 0.530, 0.215, 0.135, FUTURE_COLOR, "Future meteorology",
             "dense +1 … +240 h trajectory\n11 forcings + validity mask\nobserved-NLDAS oracle in this study"),
            (0.030, 0.372, 0.215, 0.108, STATIC_COLOR, "Basin attributes",
             "33 static descriptors\ntopography • soil • climate • land cover"),
            (0.030, 0.246, 0.215, 0.100, FLOW_COLOR, "Gauged: discharge history",
             "168 hourly values + validity mask\nlast usable value ≤ 24 h old"),
            (0.030, 0.155, 0.215, 0.073, UNGAUGED_COLOR,
             "Ungauged: no discharge",
             "target-basin Q is structurally absent"),
        ]
        for x, y, w, h, color, title, detail in input_cards:
            _round_box(ax, (x, y), w, h, facecolor="white", edgecolor=color, linewidth=1.35)
            ax.add_patch(FancyBboxPatch(
                (x, y), 0.010, h, boxstyle="round,pad=0,rounding_size=0.006",
                transform=ax.transAxes, facecolor=color, edgecolor=color, linewidth=0,
                zorder=4,
            ))
            _card_text(ax, x + 0.018, y + h - 0.022, title, detail,
                       title_color=color, detail_size=7.15)

        # Encoders.
        encoder_cards = [
            (0.300, 0.715, 0.195, 0.170, HISTORY_COLOR, "Multi-frequency encoders",
             "three independent branches\n2 Transformer layers • 4 heads\n96-D tokens retained by scale"),
            (0.300, 0.530, 0.195, 0.135, FUTURE_COLOR, "Causal future encoder",
             "Linear 12→96 + lead embedding\n1-layer GRU (96) over dense trajectory"),
            (0.300, 0.372, 0.195, 0.108, STATIC_COLOR, "Static encoder",
             "MLP 33→192→96\nGELU • dropout • layer normalization"),
            (0.300, 0.246, 0.195, 0.100, FLOW_COLOR, "Discharge-state encoder",
             "6 h patches → depthwise-separable block\nrecency pooling + last Q, slope, age"),
            (0.300, 0.155, 0.195, 0.073, UNGAUGED_COLOR,
             "Ungauged state token",
             "trainable 96-D vector; no Q proxy"),
        ]
        for x, y, w, h, color, title, detail in encoder_cards:
            _round_box(ax, (x, y), w, h, facecolor=mpl.colors.to_rgba(color, 0.055),
                       edgecolor=color, linewidth=1.15)
            _card_text(ax, x + 0.014, y + h - 0.021, title, detail,
                       title_color=color, detail_size=7.05)
        for y in (0.800, 0.598, 0.426, 0.296, 0.1915):
            _arrow(ax, (0.246, y), (0.299, y), color=COLORS["warm_grey"])

        # Memory and gauge-adaptive state.
        _round_box(ax, (0.535, 0.555), 0.098, 0.258,
                   facecolor=mpl.colors.to_rgba(HISTORY_COLOR, 0.07),
                   edgecolor=HISTORY_COLOR, linewidth=1.35)
        ax.text(0.584, 0.770, "encoded memory", transform=ax.transAxes, ha="center", va="top",
                fontsize=8.7, fontweight="bold", color=HISTORY_COLOR)
        ax.text(0.584, 0.730,
                "653 historical\ntokens\n\n+ 240 causal\nfuture tokens\n\n96 features",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.4,
                color=MUTED, linespacing=1.22)
        _arrow(ax, (0.496, 0.800), (0.534, 0.747), color=HISTORY_COLOR)
        _arrow(ax, (0.496, 0.598), (0.534, 0.627), color=FUTURE_COLOR)

        _round_box(ax, (0.520, 0.225), 0.130, 0.230, facecolor=COLORS["pale_grey"],
                   edgecolor=COLORS["warm_grey"], linewidth=1.35)
        ax.text(0.585, 0.422, "mode-specific state", transform=ax.transAxes,
                ha="center", va="top", fontsize=8.8, fontweight="bold", color=INK)
        ax.text(0.585, 0.391, "static state + mode embedding",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.8,
                color=STATIC_COLOR, fontweight="bold")
        _round_box(ax, (0.531, 0.304), 0.108, 0.054,
                   facecolor=mpl.colors.to_rgba(FLOW_COLOR, 0.09),
                   edgecolor=FLOW_COLOR, linewidth=0.85, radius=0.007, zorder=4)
        ax.text(0.585, 0.331, "gauged + encoded Q",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.1,
                color=FLOW_COLOR, fontweight="bold", zorder=5)
        _round_box(ax, (0.531, 0.242), 0.108, 0.046,
                   facecolor=mpl.colors.to_rgba(UNGAUGED_COLOR, 0.08),
                   edgecolor=UNGAUGED_COLOR, linewidth=0.85, radius=0.007, zorder=4)
        ax.text(0.585, 0.265, "ungauged + learned token",
                transform=ax.transAxes, ha="center", va="center", fontsize=6.8,
                color=UNGAUGED_COLOR, fontweight="bold", zorder=5)
        ax.text(0.585, 0.232, "one route is active in each separately fitted model",
                transform=ax.transAxes, ha="center", va="top", fontsize=6.35,
                color=MUTED, zorder=5)
        _arrow(ax, (0.496, 0.426), (0.519, 0.397), color=STATIC_COLOR)
        _arrow(ax, (0.496, 0.296), (0.530, 0.331), color=FLOW_COLOR)
        _arrow(ax, (0.496, 0.1915), (0.530, 0.265), color=UNGAUGED_COLOR,
               connectionstyle="arc3,rad=-0.10")

        # Decoder and output.
        _round_box(ax, (0.688, 0.265), 0.125, 0.125, facecolor=COLORS["pale_grey"],
                   edgecolor=FUTURE_COLOR, linewidth=1.25)
        _card_text(ax, 0.7505, 0.361, "39 lead queries",
                   "+1…24, 30, 36, 42,\n48:12:120, 144:24:240 h",
                   title_color=FUTURE_COLOR, detail_size=7.1, align="center")
        _arrow(ax, (0.651, 0.335), (0.687, 0.326), color=COLORS["warm_grey"])

        _round_box(ax, (0.688, 0.838), 0.286, 0.059, facecolor=COLORS["pale_grey"],
                   edgecolor=COLORS["light_grey"], linewidth=0.8, radius=0.008)
        ax.text(
            0.831,
            0.875,
            "same decoder design  •  separately trained parameters",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.55,
            color=MUTED,
            fontweight="bold",
        )
        ax.text(
            0.831,
            0.853,
            "1 gauged fit  |  10 spatial-fold ungauged fits",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.05,
            color=MUTED,
        )

        _round_box(ax, (0.688, 0.575), 0.125, 0.192, facecolor=COLORS["pale_grey"],
                   edgecolor=DECODER_COLOR, linewidth=1.35)
        _card_text(ax, 0.7505, 0.733, "Cross-attention",
                   "4 heads • d = 96\nall history is visible; future forcing\nis causal to the requested lead\n\nresidual FFN 96→384→96",
                   title_color=DECODER_COLOR, title_size=8.8,
                   detail_size=6.8, align="center")
        _arrow(ax, (0.634, 0.684), (0.687, 0.684), color=HISTORY_COLOR)
        _arrow(ax, (0.751, 0.391), (0.751, 0.574), color=FUTURE_COLOR)

        _round_box(ax, (0.844, 0.575), 0.130, 0.192,
                   facecolor=mpl.colors.to_rgba(MFGAP_COLOR, 0.06),
                   edgecolor=MFGAP_COLOR, linewidth=1.4)
        _card_text(ax, 0.909, 0.733, "Ordered quantile head",
                   "9 ordered quantiles\n0.01 • 0.05 • 0.10 • 0.25 • 0.50\n0.75 • 0.90 • 0.95 • 0.99\n\n39 × 9 outputs",
                   title_color=MFGAP_COLOR, title_size=8.7,
                   detail_size=6.75, align="center")
        _arrow(ax, (0.814, 0.674), (0.843, 0.674), color=DECODER_COLOR)

        # Tiny forecast fan makes the output visual rather than text-only.
        fan_x = np.linspace(0.852, 0.968, 80)
        t = np.linspace(0, 1, fan_x.size)
        median = 0.405 + 0.045 * np.sin(2.4 * np.pi * t) + 0.095 * np.exp(-((t - 0.62) / 0.13) ** 2)
        spread = 0.014 + 0.035 * t
        ax.fill_between(fan_x, median - 1.65 * spread, median + 1.65 * spread,
                        transform=ax.transAxes, color=MFGAP_COLOR, alpha=0.12, linewidth=0)
        ax.fill_between(fan_x, median - spread, median + spread,
                        transform=ax.transAxes, color=MFGAP_COLOR, alpha=0.24, linewidth=0)
        ax.plot(fan_x, median, transform=ax.transAxes, color=MFGAP_COLOR, linewidth=1.8)
        ax.text(0.910, 0.315, "probabilistic hydrograph to 10 d", transform=ax.transAxes,
                ha="center", va="top", fontsize=7.95, color=MUTED)
        _arrow(ax, (0.909, 0.574), (0.909, 0.505), color=MFGAP_COLOR)

        # Training/calibration protocol strip.
        _round_box(ax, (0.030, 0.024), 0.944, 0.117, facecolor=COLORS["pale_grey"],
                   edgecolor=COLORS["light_grey"], linewidth=0.9, radius=0.008)
        protocol_items = [
            (0.050, MFGAP_COLOR, "Objective",
             "pinball loss + 0.10 median Smooth-L1\nshort/medium/long lead groups balanced"),
            (0.285, FLOW_COLOR, "Two gauge conditions",
             "1 gauged fit + 10 ungauged spatial-fold fits\nweights and scalers are not shared"),
            (0.555, STATIC_COLOR, "Validation-only calibration",
             "station-by-lead offsets (gauged)\nglobal affine transform (ungauged)"),
            (0.795, FUTURE_COLOR, "Final protocol",
             "train 1980–2005 • validate 2006–2014\ntest 2015–2025 • one seed • 951,275 params/fit"),
        ]
        for x, color, title, detail in protocol_items:
            ax.text(x, 0.118, title, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8.6, fontweight="bold", color=color)
            ax.text(x, 0.088, detail, transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.35, color=MUTED, linespacing=1.22)
        ax.text(
            0.974,
            0.008,
            "NWM prior disabled. Observed future NLDAS forcing defines an oracle/hindcast experiment, not an operational forecast.",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.15,
            color=COLORS["rust"],
            fontstyle="italic",
        )

        paths = _save_figure(fig, Path(output_dir), "Figure_01_MFQX_framework") if save else None
    return fig, paths


def _read_selected_basins(path: Path) -> pd.DataFrame:
    required = {
        "station_id",
        "longitude",
        "latitude",
        "data_availability_years",
        "agg_ecoregion_code",
    }
    frame = pd.read_csv(path, dtype={"station_id": "string"})
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Study-area table is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Study-area table is empty.")
    return frame


def plot_figure_02_study_area(
    *,
    selected_path: Path = DEFAULT_RESULTS_DIR / "step2_analysis_cohort_503.csv",
    ecoregion_path: Path = DEFAULT_ECOREGION_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    output_dir: Path = DEFAULT_FIGURE_DIR,
    figsize: tuple[float, float] = (10.8, 4.5),
    marker_size: float = 18.0,
    legend_fontsize: float = 9.4,
    style_overrides: Mapping[str, Any] | None = None,
    save: bool = True,
) -> tuple[mpl.figure.Figure, OutputPaths | None]:
    """Plot the canonical 503-basin cohort and its aggregated ecoregions."""

    selected = _read_selected_basins(Path(selected_path))
    ecoregions = gpd.read_file(ecoregion_path)
    if "agg_ecoregion" not in ecoregions:
        raise ValueError("Ecoregion file has no 'agg_ecoregion' field.")
    if not set(ECOREGION_ORDER).issubset(set(ecoregions["agg_ecoregion"])):
        raise ValueError("Ecoregion polygons do not contain all nine expected classes.")
    map_crs = ecoregions.crs
    states = gpd.read_file(state_path)
    states = states.loc[~states["STUSPS"].isin(["AK", "HI", "PR"])].to_crs(map_crs)
    stations = gpd.GeoDataFrame(
        selected.copy(),
        geometry=gpd.points_from_xy(selected["longitude"], selected["latitude"]),
        crs="EPSG:4326",
    ).to_crs(map_crs)
    ecoregions = ecoregions.copy()
    ecoregions["plot_color"] = ecoregions["agg_ecoregion"].map(ECOREGION_COLORS)
    ecoregions["sort_order"] = ecoregions["agg_ecoregion"].map(
        {code: i for i, code in enumerate(ECOREGION_ORDER)}
    )
    ecoregions = ecoregions.sort_values("sort_order")
    counts = stations["agg_ecoregion_code"].value_counts()
    bounds = ecoregions.total_bounds
    xpad = 0.015 * (bounds[2] - bounds[0])
    ypad = 0.020 * (bounds[3] - bounds[1])

    with mpl.rc_context(paper_style(style_overrides)):
        fig = plt.figure(figsize=figsize)
        grid = fig.add_gridspec(
            2,
            2,
            height_ratios=(1.0, 0.145),
            left=0.014,
            right=0.992,
            top=0.985,
            bottom=0.025,
            wspace=0.012,
            hspace=-0.12,
        )
        ax_a = fig.add_subplot(grid[0, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        cb_host = fig.add_subplot(grid[1, 0])
        legend_host = fig.add_subplot(grid[1, 1])
        cb_host.axis("off")
        legend_host.axis("off")

        # (a) Basin locations and record availability.
        states.dissolve().plot(ax=ax_a, facecolor="white", edgecolor=INK, linewidth=0.85)
        vmax = float(5 * np.ceil(stations["data_availability_years"].max() / 5))
        dots = ax_a.scatter(
            stations.geometry.x,
            stations.geometry.y,
            c=stations["data_availability_years"],
            cmap=WARM_CMAP,
            vmin=0,
            vmax=vmax,
            s=marker_size,
            alpha=0.94,
            edgecolors="white",
            linewidths=0.22,
            zorder=3,
        )
        cb_ax = cb_host.inset_axes([0.13, 0.54, 0.74, 0.24])
        colorbar = fig.colorbar(dots, cax=cb_ax, orientation="horizontal")
        colorbar.set_label("Data availability [years]", fontsize=10.8, labelpad=3)
        colorbar.ax.tick_params(labelsize=9.3, length=3, width=0.7)
        colorbar.outline.set_linewidth(0.6)

        # (b) Spatial hydroclimatic context.
        ecoregions.plot(
            ax=ax_b,
            color=ecoregions["plot_color"],
            edgecolor="white",
            linewidth=0.58,
        )
        states.boundary.plot(ax=ax_b, edgecolor="#A9A096", linewidth=0.34, alpha=0.85, zorder=2)
        ax_b.scatter(
            stations.geometry.x,
            stations.geometry.y,
            s=max(5.2, marker_size * 0.36),
            color=COLORS["charcoal"],
            alpha=0.42,
            linewidths=0,
            zorder=3,
        )
        handles = [
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="",
                markersize=8.7,
                markerfacecolor=ECOREGION_COLORS[code],
                markeredgecolor="none",
                label=f"{ECOREGION_NAME_MAP[code]} (n={int(counts.get(code, 0))})",
            )
            for code in ECOREGION_ORDER
        ]
        legend_host.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.94),
            frameon=False,
            fontsize=legend_fontsize,
            ncol=3,
            labelspacing=0.22,
            handletextpad=0.38,
            columnspacing=0.72,
            borderaxespad=0,
        )

        for label, axis in zip(("a", "b"), (ax_a, ax_b)):
            axis.set_xlim(bounds[0] - xpad, bounds[2] + xpad)
            axis.set_ylim(bounds[1] - ypad, bounds[3] + ypad)
            axis.set_aspect("equal")
            axis.set_axis_off()
            axis.text(
                0.006,
                0.985,
                label,
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=13.0,
                fontweight="bold",
                color=INK,
            )

        paths = _save_figure(fig, Path(output_dir), "Figure_02_study_area") if save else None
    return fig, paths


def _history_path(root: Path, model: str, mode: str, fold: int | None = None) -> Path:
    checkpoint = "step2_mfgap_checkpoints" if model == "MFGAP-X" else "step2_lstm_checkpoints"
    base = root / checkpoint / mode
    if mode == "ungauged":
        if fold is None:
            raise ValueError("Ungauged histories require a fold ID.")
        base = base / f"fold_{fold}"
    return base / "seed_110" / "history.csv"


def load_training_histories(results_dir: Path = DEFAULT_RESULTS_DIR) -> pd.DataFrame:
    """Read one gauged and ten ungauged histories for both models."""

    records: list[pd.DataFrame] = []
    for model in ("MFGAP-X", "MF-LSTM"):
        jobs: Iterable[tuple[str, int | None]] = [
            ("gauged", None),
            *(("ungauged", fold) for fold in range(10)),
        ]
        for mode, fold in jobs:
            path = _history_path(Path(results_dir), model, mode, fold)
            if not path.is_file():
                raise FileNotFoundError(f"Missing training history: {path}")
            frame = pd.read_csv(path)
            required = {"epoch", "learning_rate", "train_loss", "validation_loss"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Malformed training history: {path}")
            frame = frame.assign(model=model, gauge_mode=mode, fold=fold)
            train_baseline = float(frame.loc[frame["epoch"].idxmin(), "train_loss"])
            valid = frame.loc[frame["validation_loss"].notna()].sort_values("epoch")
            if valid.empty:
                raise ValueError(f"No validation losses in {path}")
            val_baseline = float(valid.iloc[0]["validation_loss"])
            frame["normalized_train_loss"] = frame["train_loss"] / train_baseline
            frame["normalized_validation_loss"] = frame["validation_loss"] / val_baseline
            records.append(frame)
    return pd.concat(records, ignore_index=True)


def summarize_training(histories: pd.DataFrame) -> pd.DataFrame:
    """Summarize normalized improvement and validation-selected epochs."""

    rows: list[dict[str, Any]] = []
    keys = ["model", "gauge_mode", "fold"]
    for (model, mode, fold), frame in histories.groupby(keys, dropna=False, sort=False):
        frame = frame.sort_values("epoch")
        valid = frame.loc[frame["validation_loss"].notna()]
        best = valid.loc[valid["validation_loss"].idxmin()]
        rows.append(
            {
                "model": model,
                "gauge_mode": mode,
                "fold": None if pd.isna(fold) else int(fold),
                "train_reduction_pct": 100 * (1 - float(frame.iloc[-1]["normalized_train_loss"])),
                "validation_reduction_pct": 100 * (1 - float(best["normalized_validation_loss"])),
                "best_validation_epoch": int(best["epoch"]),
                "best_validation_loss": float(best["validation_loss"]),
            }
        )
    return pd.DataFrame(rows)


def _median_band(
    ax: mpl.axes.Axes,
    frame: pd.DataFrame,
    value: str,
    *,
    color: str,
    label: str,
    marker: str | None = None,
) -> None:
    grouped = frame.groupby("epoch")[value]
    x = np.asarray(sorted(grouped.groups), dtype=float)
    median = grouped.median().reindex(x).to_numpy(dtype=float)
    lower = grouped.quantile(0.25).reindex(x).to_numpy(dtype=float)
    upper = grouped.quantile(0.75).reindex(x).to_numpy(dtype=float)
    ax.fill_between(x, lower, upper, color=color, alpha=0.16, linewidth=0)
    ax.plot(x, median, color=color, linewidth=1.9, label=label, marker=marker,
            markersize=3.2 if marker else 0)


def _format_loss_axis(ax: mpl.axes.Axes, panel: str, title: str) -> None:
    ax.text(-0.12, 1.05, panel, transform=ax.transAxes, fontsize=11.5,
            fontweight="bold", va="top", ha="left")
    ax.set_title(title, loc="left", pad=7)
    ax.set_xlim(1, 30)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Epoch [-]")
    ax.set_ylabel("Normalized loss [-]")
    clean_axis(ax, grid_axis="y")
    for epoch in (10.5, 25.5):
        ax.axvline(epoch, color=COLORS["warm_grey"], linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)


def plot_figure_03_training_process(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path = DEFAULT_FIGURE_DIR,
    figsize: tuple[float, float] = (10.2, 4.0),
    style_overrides: Mapping[str, Any] | None = None,
    save: bool = True,
) -> tuple[mpl.figure.Figure, OutputPaths | None, pd.DataFrame]:
    """Compare normalized training/validation convergence for both models."""

    histories = load_training_histories(Path(results_dir))
    summary = summarize_training(histories)
    colors = {"MFGAP-X": MFGAP_COLOR, "MF-LSTM": LSTM_COLOR}
    # Earlier notebooks requested a 2 x 2 canvas.  Keep those notebooks
    # backward compatible while preventing an excessively tall two-panel plot.
    effective_figsize = (
        float(figsize[0]),
        min(float(figsize[1]), max(3.7, 0.44 * float(figsize[0]))),
    )

    with mpl.rc_context(paper_style(style_overrides)):
        fig, axes = plt.subplots(1, 2, figsize=effective_figsize)
        fig.subplots_adjust(left=0.080, right=0.985, top=0.875, bottom=0.160,
                            wspace=0.24)

        # (a) Gauged: one fit for each architecture.
        ax = axes[0]
        gauged = histories.loc[histories["gauge_mode"].eq("gauged")]
        for model in ("MFGAP-X", "MF-LSTM"):
            f = gauged.loc[gauged["model"].eq(model)].sort_values("epoch")
            color = colors[model]
            ax.plot(f["epoch"], f["normalized_train_loss"], color=color,
                    linewidth=1.9, label=f"{MODEL_DISPLAY[model]} train")
            v = f.loc[f["normalized_validation_loss"].notna()]
            ax.plot(v["epoch"], v["normalized_validation_loss"], color=color,
                    linewidth=1.35, linestyle="--", marker="o", markersize=3.4,
                    label=f"{MODEL_DISPLAY[model]} validation")
        _format_loss_axis(ax, "a", "Gauged experiment")
        ax.set_ylim(0.18, 1.06)
        ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2,
                  handlelength=2.2, columnspacing=0.8)

        # (b) Ungauged training and validation distributions over spatial folds.
        ax = axes[1]
        ungauged = histories.loc[histories["gauge_mode"].eq("ungauged")]
        for model in ("MFGAP-X", "MF-LSTM"):
            _median_band(
                ax,
                ungauged.loc[ungauged["model"].eq(model)],
                "normalized_train_loss",
                color=colors[model],
                label=f"{MODEL_DISPLAY[model]} train",
            )
        uv = ungauged.loc[ungauged["normalized_validation_loss"].notna()]
        for model in ("MFGAP-X", "MF-LSTM"):
            _median_band(
                ax,
                uv.loc[uv["model"].eq(model)],
                "normalized_validation_loss",
                color=colors[model],
                label=f"{MODEL_DISPLAY[model]} validation",
                marker="o",
            )
        _format_loss_axis(ax, "b", "Ungauged experiment")
        ax.set_ylim(0.28, 1.06)
        ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2,
                  handlelength=2.2, columnspacing=0.8)
        ax.text(
            0.03,
            0.08,
            "lines: fold medians   bands: interquartile ranges",
            transform=ax.transAxes,
            fontsize=7.2,
            color=MUTED,
        )

        handles = [
            Line2D([0], [0], color=COLORS["warm_grey"], linestyle=(0, (2, 2)), linewidth=0.8,
                   label="learning-rate transition"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 0.978),
                   frameon=False, fontsize=7.8)
        paths = _save_figure(fig, Path(output_dir), "Figure_03_training_process") if save else None

    if save:
        summary_path = Path(output_dir) / "Figure_03_training_process_summary.csv"
        summary.to_csv(summary_path, index=False)
    return fig, paths, summary


__all__ = [
    "DEFAULT_FIGURE_DIR",
    "OutputPaths",
    "load_training_histories",
    "paper_style",
    "plot_figure_01_framework",
    "plot_figure_02_study_area",
    "plot_figure_03_training_process",
    "summarize_training",
]
