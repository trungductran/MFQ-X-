"""Verify identical support and summarize the controlled benchmark by seed and lead."""

from pathlib import Path
import argparse
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .paths import RESULTS
from .controlled_benchmark import OUTPUT, PREDICTIONS, MED, LEVELS, LEADS, MODELS
from .paper_figures import FIGURES, save, xlead, TERRA, BLUE, GRAY
from .residual_reference import probability
from .figure_style import apply_reference_style, panel_title
from .step2_training import deterministic_metrics


def summarize(complete):
    summaries, events, metadata = [], [], []
    thresholds = (
        pd.read_csv(
            RESULTS / "step3_cache/pretest_flow_thresholds.csv",
            dtype={"station_id": str},
        )
        .set_index("station_id")
        .q95_mm_h
    )
    expected = {
        f"benchmark_{i:02d}_{seed}.npz"
        for i in range(len(MODELS))
        for seed in (110, 211, 312)
    }
    files = sorted(PREDICTIONS.glob("benchmark_*.npz"))
    if complete and {f.name for f in files} != expected:
        raise ValueError(f"Missing runs {expected - {f.name for f in files}}")
    support = None
    for file in files:
        with np.load(file) as data:
            meta = json.loads(str(data["metadata"]))
            metadata.append(meta)
            y, stations, issue = data["y"], data["stations"], data["issue"]
            if support is None:
                support = (y, stations, issue)
            for a, b in zip(support, (y, stations, issue)):
                np.testing.assert_array_equal(a, b)
            assert (
                not pd.DataFrame({"station": stations, "issue": issue})
                .duplicated()
                .any()
            )
            t = thresholds.loc[stations].to_numpy()
            for method in (
                ("raw", "adjusted", "wrapped")
                if meta["model"] == "Quantile MF-LSTM"
                else ("raw", "adjusted")
            ):
                p = data[method]
                assert np.isfinite(p).all() and (np.diff(p, axis=-1) >= 0).all()
                label = (
                    meta["model"]
                    if method != "wrapped"
                    else "Quantile MF-LSTM median + residuals"
                )
                calibration = "calibrated" if method == "adjusted" else method
                for j, lead in enumerate(LEADS):
                    for station in np.unique(stations):
                        keep = (stations == station) & np.isfinite(y[:, j])
                        q, obs, th = p[keep, j], y[keep, j], t[keep]
                        scores = deterministic_metrics(obs, q[:, MED])
                        e = obs[:, None] - q
                        scores["crps"] = np.mean(
                            2
                            * np.trapezoid(
                                np.maximum(LEVELS * e, (LEVELS - 1) * e),
                                LEVELS,
                                axis=-1,
                            )
                        )
                        scores["coverage50"] = np.mean(
                            (obs >= q[:, 3]) & (obs <= q[:, 5])
                        )
                        scores["coverage90"] = np.mean(
                            (obs >= q[:, 1]) & (obs <= q[:, 7])
                        )
                        scores["width90"] = np.mean(q[:, 7] - q[:, 1])
                        scores["brier"] = np.mean(
                            (probability(q, th) - (obs > th)) ** 2
                        )
                        summaries.append(
                            dict(
                                model=label,
                                seed=meta["seed"],
                                calibration=calibration,
                                lead=int(lead),
                                station=station,
                                **scores,
                            )
                        )
                valid = np.isfinite(y).all(axis=1)
                central, obs, threshold = p[valid, :, MED], y[valid], t[valid]
                pred_event, obs_event = (
                    central.max(axis=1) >= threshold,
                    obs.max(axis=1) >= threshold,
                )
                h = np.sum(pred_event & obs_event)
                m = np.sum(~pred_event & obs_event)
                f = np.sum(pred_event & ~obs_event)
                peak = obs[obs_event].max(axis=1)
                sim = central[obs_event]
                peak_error = (
                    100
                    * abs(sim.max(axis=1) - peak)
                    / np.maximum(peak, np.finfo(float).eps)
                )
                timing_error = abs(
                    LEADS[sim.argmax(axis=1)] - LEADS[obs[obs_event].argmax(axis=1)]
                )
                events.append(
                    dict(
                        model=label,
                        seed=meta["seed"],
                        calibration=calibration,
                        windows=len(obs),
                        observed=int(obs_event.sum()),
                        POD=h / (h + m),
                        FAR=f / (h + f),
                        CSI=h / (h + m + f),
                        APE=float(np.median(peak_error)),
                        ATE=float(np.median(timing_error)),
                    )
                )
    pd.DataFrame(metadata).to_csv(OUTPUT / "benchmark_runs.csv", index=False)
    pd.DataFrame(events).to_csv(OUTPUT / "benchmark_events.csv", index=False)
    per_basin = pd.DataFrame(summaries)
    per_basin.to_csv(OUTPUT / "benchmark_per_basin.csv", index=False)
    lead = (
        per_basin.groupby(["model", "seed", "calibration", "lead"], sort=False)
        .median(numeric_only=True)
        .reset_index()
    )
    lead.to_csv(OUTPUT / "benchmark_by_lead.csv", index=False)
    return lead


def plot(lead):
    apply_reference_style()
    selection = [
        ("MFQ-X", TERRA, "-"),
        ("Hourly Transformer", BLUE, "--"),
        ("Quantile MF-LSTM", GRAY, "-."),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    for i, (ax, (column, label)) in enumerate(
        zip(
            axes.flat,
            [
                ("nse", "Median NSE"),
                ("mae", "Median MAE [mm/h]"),
                ("crps", "Approximate CRPS [mm/h]"),
                ("coverage90", "90% interval coverage"),
            ],
        )
    ):
        for name, color, style in selection:
            values = lead.loc[lead.model.eq(name) & lead.calibration.eq("raw")].pivot(
                index="lead", columns="seed", values=column
            )
            med = values.median(axis=1)
            ax.plot(med.index, med, c=color, ls=style, lw=1.4)
            ax.fill_between(
                values.index,
                values.min(axis=1),
                values.max(axis=1),
                color=color,
                alpha=0.12,
                lw=0,
            )
        if i == 3:
            ax.axhline(0.9, c=GRAY, ls=":", lw=0.8)
        panel_title(ax, "abcd"[i], label)
        xlead(ax)
    fig.legend(
        handles=[Line2D([0], [0], c=c, ls=s, label=n) for n, c, s in selection],
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    save(fig, "Figure_15_lead_matched_ungauged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    lead = summarize(not args.partial)
    if not args.partial:
        plot(lead)
