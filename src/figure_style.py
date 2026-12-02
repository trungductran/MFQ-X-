"""Shared publication style for the MFQ-X figure suite.

The visual language follows the supplied CONUS flow-analysis paper: warm
earth colours, warm-grey reference marks, restrained solid grids, sans-serif
type, bold unparenthesized panel letters, and a small number of semantic
colours used consistently across figures.  Scientific encodings remain
unchanged; this module only centralizes presentation.
"""

from __future__ import annotations

from typing import Mapping

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


COLORS: Mapping[str, str] = {
    "ink": "#2F2A26",
    "charcoal": "#2F2A26",
    "warm_grey": "#8C8379",
    "light_grey": "#D8D1C8",
    "pale_grey": "#F3EFE9",
    "grid": "#E8E1D8",
    "sand": "#E8C994",
    "gold": "#DDBB70",
    "ochre": "#D69A3A",
    "terracotta": "#B85C3F",
    "clay": "#9B6653",
    "rust": "#7B3329",
    "deep_rust": "#43231F",
    "earth": "#8A795D",
    "blue": "#33658A",
    "pale_blue": "#A8C0CC",
    "teal": "#2A9D8F",
}

WARM_SEQUENCE: tuple[str, ...] = (
    "#F7F0E5",
    "#E8C994",
    "#D69A3A",
    "#B85C3F",
    "#7B3329",
    "#43231F",
)

WARM_CMAP = LinearSegmentedColormap.from_list(
    "mfgap_reference_warm", WARM_SEQUENCE, N=256
)
WARM_CMAP_R = WARM_CMAP.reversed()

# A signed scale is required for paired model differences.  Blue is reserved
# for MF-LSTM-favouring values, warm terracotta for MFQ-X-favouring values,
# and the midpoint is the same pale sand used throughout the reference paper.
DIVERGING_SEQUENCE: tuple[str, ...] = (
    "#244D68",
    "#5D87A0",
    "#B8CCD3",
    "#F7F0E5",
    "#E8C994",
    "#B85C3F",
    "#7B3329",
)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "mfgap_reference_diverging", DIVERGING_SEQUENCE, N=256
)

MODEL_COLORS: Mapping[str, str] = {
    "MFQ-X": COLORS["terracotta"],
    # Legacy key retained for old plotting code and serialized result schemas.
    "MFGAP-X": COLORS["terracotta"],
    "MF-LSTM": COLORS["charcoal"],
}

MODE_COLORS: Mapping[str, str] = {
    "gauged": COLORS["rust"],
    "ungauged": COLORS["ochre"],
}

ECOREGION_ORDER: tuple[str, ...] = (
    "CntlPlains",
    "EastHghlnds",
    "MxWdShld",
    "NorthEast",
    "SECstPlain",
    "SEPlains",
    "WestMnts",
    "WestPlains",
    "WestXeric",
)

ECOREGION_LABELS: Mapping[str, str] = {
    "CntlPlains": "Central Plains",
    "EastHghlnds": "Eastern Highlands",
    "MxWdShld": "Mixed Wood Shield",
    "NorthEast": "Northeast",
    "SECstPlain": "Coastal Plains",
    "SEPlains": "Southeast Plains",
    "WestMnts": "Western Mountains",
    "WestPlains": "Western Plains",
    "WestXeric": "West Xeric",
}

ECOREGION_COLORS: Mapping[str, str] = {
    "CntlPlains": "#33658A",
    "EastHghlnds": "#2A9D8F",
    "MxWdShld": "#324956",
    "NorthEast": "#6A4C93",
    "SECstPlain": "#88A05E",
    "SEPlains": "#D8A03D",
    "WestMnts": "#B4524B",
    "WestPlains": "#E07B39",
    "WestXeric": "#A69466",
}


def warm_samples(
    count: int,
    *,
    low: float = 0.18,
    high: float = 0.88,
) -> list[tuple[float, float, float, float]]:
    """Return evenly spaced colours from the shared warm sequence."""

    if count < 1:
        return []
    return [WARM_CMAP(value) for value in np.linspace(low, high, count)]


def style_parameters(scale: float = 1.0) -> dict[str, object]:
    """Return the reference-aligned Matplotlib configuration."""

    return {
        "font.family": "DejaVu Sans",
        "font.size": 8.0 * scale,
        "axes.titlesize": 9.0 * scale,
        "axes.labelsize": 8.2 * scale,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.7,
        "axes.edgecolor": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"],
        "axes.titlecolor": COLORS["ink"],
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.labelsize": 7.2 * scale,
        "ytick.labelsize": 7.2 * scale,
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "legend.fontsize": 7.2 * scale,
        "legend.title_fontsize": 7.4 * scale,
        "legend.frameon": False,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.5,
        "patch.edgecolor": COLORS["ink"],
        "figure.dpi": 140,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": COLORS["ink"],
    }


def apply_reference_style(scale: float = 1.0) -> None:
    """Apply the manuscript-wide visual style."""

    mpl.rcParams.update(style_parameters(scale))
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(
        color=[
            COLORS["terracotta"],
            COLORS["charcoal"],
            COLORS["ochre"],
            COLORS["rust"],
            COLORS["sand"],
            COLORS["warm_grey"],
        ]
    )


def clean_axis(
    ax: mpl.axes.Axes,
    *,
    grid_axis: str | None = "y",
    zero_line: bool = False,
) -> None:
    """Apply the reference paper's restrained Cartesian-axis treatment."""

    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.8, width=0.65, pad=2.2)
    if grid_axis:
        ax.grid(
            True,
            axis=grid_axis,
            color=COLORS["grid"],
            linewidth=0.55,
            linestyle="-",
            alpha=1.0,
            zorder=0,
        )
        ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color=COLORS["warm_grey"], linewidth=0.75, zorder=1)


def panel_title(
    ax: mpl.axes.Axes,
    letter: str,
    title: str = "",
    *,
    pad: float = 4.0,
    y: float = 1.0,
) -> None:
    """Set a bold, unparenthesized panel label and optional title."""

    label = f"{letter}  {title}" if title else letter
    ax.set_title(label, loc="left", y=y, pad=pad, fontweight="bold")


def lead_background(ax: mpl.axes.Axes, *, labels: bool = False) -> None:
    """Show the three lead-time regimes with subtle warm tonal bands."""

    ax.axvspan(0, 24, color=COLORS["pale_grey"], alpha=0.80, zorder=0)
    ax.axvspan(24, 120, color=COLORS["sand"], alpha=0.20, zorder=0)
    ax.axvspan(120, 240, color=COLORS["terracotta"], alpha=0.08, zorder=0)
    ax.axvline(24, color=COLORS["warm_grey"], lw=0.55, ls="--", zorder=1)
    ax.axvline(120, color=COLORS["warm_grey"], lw=0.55, ls="--", zorder=1)
    ax.set_xlim(0, 242)
    ax.set_xticks([1, 24, 48, 120, 240])
    if labels:
        y0, y1 = ax.get_ylim()
        y_text = y1 - 0.05 * (y1 - y0)
        for x, text, color in (
            (12, "hourly", COLORS["warm_grey"]),
            (72, "mixed", COLORS["earth"]),
            (180, "daily", COLORS["terracotta"]),
        ):
            ax.text(x, y_text, text, ha="center", va="top", fontsize=6.7, color=color)


__all__ = [
    "COLORS",
    "DIVERGING_CMAP",
    "ECOREGION_COLORS",
    "ECOREGION_LABELS",
    "ECOREGION_ORDER",
    "MODE_COLORS",
    "MODEL_COLORS",
    "WARM_CMAP",
    "WARM_CMAP_R",
    "apply_reference_style",
    "clean_axis",
    "lead_background",
    "panel_title",
    "style_parameters",
    "warm_samples",
]
