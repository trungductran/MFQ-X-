"""Recreate revised figures and paired summaries from the frozen and new results."""

from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import seaborn as sns

from .paths import RESULTS, CAMELSH_ROOT
from .figure_style import DIVERGING_CMAP, apply_reference_style, panel_title
from .step3_spatial_diagnostic_maps import (
    _load_states,
    _station_geodata,
    _draw_map_base,
    build_peak_error_data,
)
from .step3_model_comparison_figures import (
    attribute_correlations,
    _ecoregion_table,
    ATTRIBUTE_META,
)

from .step2_lstm_data import load_camels_v2_attributes

FIGURES = RESULTS / "figures" / "paper"
ANALYSIS = RESULTS / "revision"
TERRA, GRAY, BLUE = "#AE4B32", "#505050", "#087887"
KEY_LEADS = (1, 24, 120, 240)
PROB = RESULTS / "step2_mfgap_calibrated_per_basin_probabilistic_metrics.csv"
PAIRS = RESULTS / "step2_mfgap_calibrated_lstm_common_support_metrics.csv"


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURES / f"{stem}.{extension}",
            dpi=500,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def xlead(ax, all_leads=False):
    ax.set_xscale("log")
    ax.set_xticks([1, 6, 24, 72, 240], ["1", "6", "24", "72", "240"])
    ax.set_xlabel("Lead time [h]")
    ax.minorticks_off()


def training():
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.5), constrained_layout=True)
    for row, (model, root) in enumerate(
        [("MFQ-X", "step2_mfgap_checkpoints"), ("MF-LSTM", "step2_lstm_checkpoints")]
    ):
        for col, mode in enumerate(["gauged", "ungauged"]):
            ax = axs[row, col]
            directory = RESULTS / root / mode
            paths = sorted(directory.rglob("seed_110/history.csv"))
            for stat, color in [("train_loss", TERRA), ("validation_loss", BLUE)]:
                values = pd.concat(
                    [pd.read_csv(path).set_index("epoch")[stat] for path in paths],
                    axis=1,
                )
                med = values.median(axis=1).dropna()
                ax.plot(med.index, med, ".-", ms=1.8, lw=1, c=color)
                if mode == "ungauged":
                    lower, upper = values.quantile(0.25, axis=1), values.quantile(
                        0.75, axis=1
                    )
                    ax.fill_between(values.index, lower, upper, color=color, alpha=0.13)
            panel_title(ax, "abcd"[row * 2 + col], f"{model}, {mode}")
            ax.set(xlabel="Epoch", ylabel="Native objective", yscale="log")
    fig.legend(
        handles=[
            Line2D([0], [0], color=TERRA, label="Training"),
            Line2D([0], [0], color=BLUE, label="Validation"),
        ],
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )
    save(fig, "Figure_03_training_process")


def atlas_and_heatmaps():
    metadata = pd.read_csv(
        RESULTS / "step2_analysis_cohort_503.csv", dtype={"station_id": str}
    )
    pairs = pd.read_csv(PAIRS, dtype={"station_id": str})
    pairs = pairs.loc[
        pairs.metric_reportable
        & (pairs.gauge_mode.eq("gauged") | pairs.lead_hours.eq(1))
    ]
    frozen = RESULTS / "revision" / "hydroclimate_attributes.csv"
    if frozen.is_file():
        attrs = pd.read_csv(frozen, dtype={"station_id": str})
    else:
        attrs = load_camels_v2_attributes(
            CAMELSH_ROOT,
            metadata.station_id,
            attribute_names=[item[0] for item in ATTRIBUTE_META],
        ).reset_index()
    data = SimpleNamespace(calibrated=pairs, metadata=metadata, attributes=attrs)
    states = _load_states()
    points = _station_geodata(
        pairs.merge(metadata, on="station_id", validate="many_to_one")
    )
    panels = [("gauged", 1), ("gauged", 24), ("gauged", 240), ("ungauged", 1)]
    for metric, stem in [
        ("nse", "Figure_05_nse_improvement_atlas"),
        ("kge", "Figure_06_kge_improvement_atlas"),
    ]:
        column = f"mfgap_minus_lstm_{metric}"
        subsets = [
            points.loc[points.gauge_mode.eq(mode) & points.lead_hours.eq(lead)].copy()
            for mode, lead in panels
        ]
        cap = pd.concat(subsets)[column].abs().quantile(0.95)
        norm = TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.15), layout="constrained")
        for i, (ax, subset, (mode, lead)) in enumerate(zip(axs.flat, subsets, panels)):
            _draw_map_base(ax, states)
            subset["display"] = subset[column].clip(-cap, cap)
            subset.plot(
                ax=ax,
                column="display",
                cmap=DIVERGING_CMAP,
                norm=norm,
                markersize=9,
                linewidth=0.2,
                edgecolor="white",
                zorder=3,
            )
            panel_title(ax, "abcd"[i], f"{mode.capitalize()}, +{lead} h")
            fraction = (subset[column] > 0).mean()
            ax.text(
                0.5,
                0.02,
                f"{len(subset)} basins, {fraction:.1%} favor MFQ-X",
                ha="center",
                transform=ax.transAxes,
                fontsize=7,
            )
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING_CMAP),
            ax=axs,
            location="bottom",
            shrink=0.63,
            aspect=35,
            label=f"Paired {metric.upper()} difference (MFQ-X median minus MF-LSTM)",
        )
        save(fig, stem)
    correlations = attribute_correlations(data)
    for kind, stem, quantile in [
        ("attr", "Figure_08_hydroclimate_controls", 1),
        ("eco", "Figure_09_ecoregion_summary", 0.98),
    ]:
        tables = []
        for mode in ["gauged", "ungauged"]:
            leads = KEY_LEADS if mode == "gauged" else [1]
            for metric in ["nse", "kge"]:
                if kind == "attr":
                    subset = correlations.loc[
                        correlations.gauge_mode.eq(mode)
                        & correlations.metric.eq(metric)
                    ]
                    table = subset.pivot(
                        index="attribute_label", columns="lead_hours", values="rho"
                    ).reindex(index=[a[1] for a in ATTRIBUTE_META], columns=leads)
                else:
                    table = _ecoregion_table(data, metric, mode).reindex(columns=leads)
                tables.append(table)
        cap = np.nanquantile(
            np.abs(np.concatenate([t.to_numpy().ravel() for t in tables])), quantile
        )
        norm = TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
        fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout="constrained")
        for i, (ax, table) in enumerate(zip(axs.flat, tables)):
            sns.heatmap(
                table,
                ax=ax,
                cmap=DIVERGING_CMAP,
                norm=norm,
                annot=True,
                fmt=".2f",
                cbar=False,
                linewidths=0.5,
                linecolor="white",
                annot_kws={"fontsize": 7},
            )
            ax.tick_params(axis="y", rotation=0)
            ax.set(xlabel="Lead time [h]", ylabel="")
            panel_title(
                ax,
                "abcd"[i],
                f'{"Gauged" if i<2 else "Ungauged"}, {"NSE" if i%2==0 else "KGE"}',
            )
        label = (
            "Spearman correlation"
            if kind == "attr"
            else "Ecoregion median paired difference"
        )
        fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING_CMAP),
            ax=axs,
            shrink=0.75,
            label=label,
        )
        save(fig, stem)
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.6), layout="constrained")
    metrics = [
        ("mfgap_minus_lstm_nse", "NSE"),
        ("mfgap_minus_lstm_kge", "KGE"),
        ("lstm_minus_mfgap_rmse_mm_h", "RMSE [mm/h]"),
        ("lstm_minus_mfgap_mae_mm_h", "MAE [mm/h]"),
    ]
    labels = [f"G +{l} h" for l in KEY_LEADS] + ["U +1 h"]
    for i, (ax, (col, label)) in enumerate(zip(axs.flat, metrics)):
        sample = [
            pairs.loc[
                pairs.gauge_mode.eq("gauged") & pairs.lead_hours.eq(l), col
            ].dropna()
            for l in KEY_LEADS
        ]
        sample.append(pairs.loc[pairs.gauge_mode.eq("ungauged"), col].dropna())
        ax.boxplot(
            sample,
            tick_labels=labels,
            whis=(5, 95),
            showfliers=False,
            medianprops={"color": TERRA, "linewidth": 1.5},
            vert=False,
        )
        ax.axvline(0, c=GRAY, lw=0.7, ls="--")
        ax.set_xscale("symlog", linthresh=0.02 if i < 2 else 0.002)
        ax.set_xlabel(f"Oriented difference in {label}")
        panel_title(ax, "abcd"[i], label)
    save(fig, "Figure_S1_basin_distributions")


def events():
    event_cache = (
        RESULTS / "step3_cache/figure06_event_metrics_pretest_q950_min39.parquet"
    )
    events = None
    if event_cache.is_file():
        events = pd.read_parquet(event_cache, filters=[("gauge_mode", "=", "gauged")])
    detection = pd.read_csv(
        RESULTS / "step3_cache/figure06_detection_metrics_pretest_q950_min39.csv"
    )
    detection = detection.loc[detection.gauge_mode.eq("gauged")].set_index("model")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.45), layout="constrained")
    for model, color, style, offset in [
        ("MFGAP-X", TERRA, "-", -0.17),
        ("MF-LSTM", GRAY, "--", 0.17),
    ]:
        for ax, col in zip(axs[:2], ["absolute_peak_error_pct", "peak_timing_error_h"]):
            if events is None:
                index = 0 if model == "MF-LSTM" else 1
                v = np.load(ANALYSIS / f"event_{index}_{col}.npy", allow_pickle=False)
            else:
                v = np.sort(events.loc[events.model.eq(model), col].abs())
            ax.step(v, np.arange(1, len(v) + 1) / len(v), color=color, ls=style, lw=1.3)
        axs[2].bar(
            np.arange(3) + offset,
            detection.loc[model, ["POD", "FAR", "CSI"]],
            0.33,
            color=color,
        )
    for i, (ax, title) in enumerate(
        zip(axs, ["Peak magnitude", "Peak timing", "Event detection"])
    ):
        panel_title(ax, "abc"[i], title)
        ax.set_ylim(0, 1)
    axs[0].set(
        xscale="symlog",
        xlim=(0, 10000),
        xlabel="Absolute error [%]",
        ylabel="Cumulative fraction",
    )
    axs[1].set(xscale="symlog", xlim=(0, 240), xlabel="Absolute error [h]")
    axs[2].set_xticks([0, 1, 2], ["POD", "FAR", "CSI"])
    axs[2].set_ylabel("Score")
    fig.legend(
        handles=[
            Line2D([0], [0], c=TERRA, label="MFQ-X median"),
            Line2D([0], [0], c=GRAY, ls="--", label="MF-LSTM"),
        ],
        loc="outside upper center",
        ncol=2,
        frameon=False,
    )
    save(fig, "Figure_11_flood_extremes")
    if event_cache.is_file():
        peaks = build_peak_error_data().query("gauge_mode == 'gauged'").copy()
    else:
        peaks = pd.read_csv(
            ANALYSIS / "gauged_peak_by_basin.csv", dtype={"station_id": str}
        )
    points = _station_geodata(peaks)
    value = "peak_error_reduction_pp"
    cap = points[value].abs().quantile(0.95)
    points["display"] = points[value].clip(-cap, cap)
    norm = TwoSlopeNorm(vmin=-cap, vcenter=0, vmax=cap)
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    _draw_map_base(ax, _load_states())
    points.plot(
        ax=ax,
        column="display",
        cmap=DIVERGING_CMAP,
        norm=norm,
        markersize=12,
        linewidth=0.25,
        edgecolor="white",
        zorder=3,
    )
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING_CMAP),
        ax=ax,
        location="bottom",
        shrink=0.68,
        aspect=35,
        label="Reduction in median absolute peak error [percentage points]",
    )
    save(fig, "Figure_S2_peak_error_spatial")


def probabilistic():
    data = pd.read_csv(PROB).query("metric_reportable")
    brier = pd.read_csv(RESULTS / "step3_cache/figure08_q95_brier_per_basin.csv")
    mappings = [
        ("mean_crps_mm_h", "Approximate CRPS [mm/h]"),
        ("coverage_90", "Empirical coverage"),
        ("mean_width_90_mm_h", "Mean interval width [mm/h]"),
        ("brier_skill", "Brier skill vs. 5%"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    for i, (ax, (metric, label)) in enumerate(zip(axs.flat, mappings)):
        source = brier if i == 3 else data
        for mode, color in [("gauged", TERRA), ("ungauged", BLUE)]:
            group = source.loc[source.gauge_mode.eq(mode)].groupby("lead_hours")
            for col, linestyle in [(metric, "-")] + (
                [(metric.replace("90", "50"), "--")] if i in [1, 2] else []
            ):
                s = group[col].median()
                ax.plot(
                    s.index,
                    s,
                    color=color,
                    ls=linestyle,
                    marker="." if i == 1 else None,
                    ms=2.7,
                    lw=1.35,
                )
                if i in [0, 3]:
                    bands = group[col].quantile([0.25, 0.75]).unstack()
                    ax.fill_between(
                        bands.index, bands[0.25], bands[0.75], color=color, alpha=0.14
                    )
        if i == 1:
            for nominal in [0.5, 0.9]:
                ax.axhline(nominal, color=GRAY, ls=":", lw=0.75)
            ax.set_ylim(0.3, 1)
        xlead(ax)
        panel_title(ax, "abcd"[i], label)
    fig.legend(
        handles=[
            Line2D([0], [0], c=TERRA, label="Gauged"),
            Line2D([0], [0], c=BLUE, label="Ungauged"),
            Line2D([0], [0], c=GRAY, label="90% interval"),
            Line2D([0], [0], c=GRAY, ls="--", label="50% interval"),
        ],
        loc="outside upper center",
        ncol=4,
        frameon=False,
    )
    save(fig, "Figure_12_probabilistic_value")
    if not (ANALYSIS / "residual_comparison.csv").exists():
        return
    data = pd.read_csv(ANALYSIS / "residual_comparison.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    for i, (ax, (metric, label)) in enumerate(
        zip(
            axs.flat,
            [
                ("crps", "Approximate CRPS [mm/h]"),
                ("coverage90", "Empirical coverage"),
                ("width90", "Mean interval width [mm/h]"),
                ("brier", "Brier score"),
            ],
        )
    ):
        for model, color in [("MFQ-X", TERRA), ("MF-LSTM + residuals", GRAY)]:
            group = data.loc[data.model.eq(model)].groupby("lead_hours")
            for col, ls in [(metric, "-")] + (
                [(metric.replace("90", "50"), "--")] if i in [1, 2] else []
            ):
                s = group[col].median()
                ax.plot(s.index, s, color=color, ls=ls, lw=1.3)
        if i == 1:
            for level in [0.5, 0.9]:
                ax.axhline(level, color=GRAY, ls=":", lw=0.65)
        xlead(ax)
        panel_title(ax, "abcd"[i], label)
    fig.legend(
        handles=[
            Line2D([0], [0], c=TERRA, label="MFQ-X"),
            Line2D([0], [0], c=GRAY, label="MF-LSTM + residuals"),
            Line2D([0], [0], c=GRAY, ls="--", label="50% interval (where shown)"),
        ],
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    save(fig, "Figure_S4_gauged_residual_benchmark")


def main():
    apply_reference_style()
    training()
    atlas_and_heatmaps()
    events()
    probabilistic()


if __name__ == "__main__":
    main()
