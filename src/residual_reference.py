"""Evaluate a validation-only residual distribution on the frozen gauged MF-LSTM."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .paths import RESULTS, CAMELSH_ROOT
from .step2_lstm import GaugedMFLSTM
from .step2_lstm_batches import HESSBatchFactory, HESSStationStore
from .step2_lstm_evaluation import (
    load_hess_checkpoint,
    predict_gauged_lstm,
    load_hess_scaler,
)
from .step2_lstm_data import load_camels_v2_attributes
from .step2_model import DEFAULT_QUANTILES

OUTPUT = RESULTS / "revision"
LEVELS = np.asarray(DEFAULT_QUANTILES)
QCOLS = [f'prediction_q_{str(q).replace(".", "p")}_mm_h' for q in LEVELS]
KEYS = ["station_id", "issue_time", "lead_hours"]


def probability(q, threshold):
    below = q <= threshold[:, None]
    k = below.sum(axis=1)
    row = np.arange(len(k))
    lo, hi = np.clip(k - 1, 0, len(LEVELS) - 2), np.clip(k, 1, len(LEVELS) - 1)
    delta = q[row, hi] - q[row, lo]
    frac = np.divide(
        threshold - q[row, lo], delta, out=np.zeros_like(delta), where=delta > 0
    )
    cdf = LEVELS[lo] + np.clip(frac, 0, 1) * (LEVELS[hi] - LEVELS[lo])
    return 1 - np.where(k == 0, LEVELS[0], np.where(k == len(LEVELS), LEVELS[-1], cdf))


def read_predictions(files, columns, lstm=False):
    parts = []
    origin = np.datetime64("2015-01-01T00", "h").astype(int)
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=columns, batch_size=260000
        ):
            issue = batch.column(batch.schema.get_field_index("issue_time"))
            hours = (
                issue.to_numpy(zero_copy_only=False)
                .astype("datetime64[h]")
                .astype("int64")
            )
            keep = (hours - origin) % 168 == 0
            keep &= batch.column(batch.schema.get_field_index("valid_pair")).to_numpy(
                zero_copy_only=False
            )
            if lstm:
                keep &= pc.equal(
                    batch.column(batch.schema.get_field_index("gauge_mode")), "gauged"
                ).to_numpy(zero_copy_only=False)
            if keep.any():
                parts.append(batch.filter(keep).to_pandas())
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--camels", type=Path, default=CAMELSH_ROOT)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    checkpoint = RESULTS / "step2_lstm_checkpoints/gauged/seed_110"
    scaler = load_hess_scaler(checkpoint / "scaler.json")
    ids = (RESULTS / "step2_analysis_cohort_503_ids.txt").read_text().split()
    scales = pd.Series(scaler.basin_target_std).clip(lower=0.01)
    thresholds = pd.read_csv(
        RESULTS / "step3_cache/pretest_flow_thresholds.csv", dtype={"station_id": str}
    )
    thresholds = thresholds.set_index("station_id").q95_mm_h
    calibration_file = OUTPUT / "residual_offsets.csv"
    if not calibration_file.exists():
        attrs = load_camels_v2_attributes(args.camels, ids)
        model = GaugedMFLSTM()
        load_hess_checkpoint(model, checkpoint / "best.pt", device=args.device)
        blocks = []
        for start in range(0, len(ids), 40):
            store = HESSStationStore.from_camels_h(
                args.camels,
                ids[start : start + 40],
                scaler=scaler,
                static_attributes=attrs,
            )
            factory = HESSBatchFactory(
                store,
                mode="gauged",
                start="2006-01-01",
                end="2014-12-31T23",
                stride_hours=24 * 21,
                batch_size=256,
                shuffle=False,
                minimum_flow_history_fraction=0.8,
                allow_observed_future_forcing=True,
            )
            frame = predict_gauged_lstm(model, factory, scaler, device=args.device)
            blocks.append(
                frame.loc[
                    frame.valid_pair,
                    ["station_id", "lead_hours", "prediction_mm_h", "observation_mm_h"],
                ]
            )
            print("Validation basins sampled", min(start + 40, len(ids)), flush=True)
        validation = pd.concat(blocks, ignore_index=True)
        station_scale = validation.station_id.map(scales).to_numpy()
        validation["scaled_forecast"] = validation.prediction_mm_h / station_scale
        validation["scaled_error"] = (
            validation.observation_mm_h - validation.prediction_mm_h
        ) / station_scale
        cuts = (
            validation.groupby("lead_hours")
            .scaled_forecast.quantile([0.2, 0.4, 0.6, 0.8])
            .unstack()
            .to_numpy()
        )
        leads = np.sort(validation.lead_hours.unique())
        ix = np.searchsorted(leads, validation.lead_hours)
        validation["bin"] = (
            validation.scaled_forecast.to_numpy()[:, None] > cuts[ix]
        ).sum(axis=1)
        fits = (
            validation.groupby(["lead_hours", "bin"])
            .scaled_error.quantile(LEVELS)
            .unstack()
        )
        assert fits.shape == (39 * 5, 9)
        cuts = pd.DataFrame(
            cuts,
            index=pd.Index(leads, name="lead_hours"),
            columns=["edge0", "edge1", "edge2", "edge3"],
        )
        fits.join(cuts, on="lead_hours").reset_index().to_csv(
            calibration_file, index=False
        )
    fits = pd.read_csv(calibration_file)
    offsets = fits[[str(q) for q in LEVELS]].to_numpy().reshape(39, 5, 9)
    cuts = fits.drop_duplicates("lead_hours")[
        ["edge0", "edge1", "edge2", "edge3"]
    ].to_numpy()
    lstm = read_predictions(
        [RESULTS / "step2_lstm_predictions.parquet"],
        KEYS + ["prediction_mm_h", "valid_pair", "gauge_mode"],
        lstm=True,
    )
    mfq = read_predictions(
        sorted(
            (
                RESULTS / "step3_cache/mfgap_calibrated_predictions/gauge_mode=gauged"
            ).rglob("*.parquet")
        ),
        KEYS + ["observation_mm_h", "valid_pair"] + QCOLS,
    )
    frame = mfq.merge(lstm[KEYS + ["prediction_mm_h"]], on=KEYS, validate="one_to_one")
    ix = np.searchsorted(fits.lead_hours.unique(), frame.lead_hours)
    scale = frame.station_id.map(scales).to_numpy()
    level = ((frame.prediction_mm_h.to_numpy() / scale)[:, None] > cuts[ix]).sum(axis=1)
    threshold = frame.station_id.map(thresholds).to_numpy()
    assert np.isfinite(scale).all() and np.isfinite(threshold).all()
    observed = frame.observation_mm_h.to_numpy()
    significance = observed > threshold
    metrics = []
    for label, q in [
        ("MFQ-X", frame[QCOLS].to_numpy()),
        (
            "MF-LSTM + residuals",
            np.maximum(
                0,
                frame.prediction_mm_h.to_numpy()[:, None]
                + scale[:, None] * offsets[ix, level],
            ),
        ),
    ]:
        e = observed[:, None] - q
        values = frame[["station_id", "lead_hours"]].copy()
        values["n"] = 1
        values["crps"] = 2 * np.trapezoid(
            np.maximum(LEVELS * e, (LEVELS - 1) * e), LEVELS, axis=1
        )
        for tag, lo, hi in [("50", 3, 5), ("90", 1, 7)]:
            values["coverage" + tag] = (observed >= q[:, lo]) & (observed <= q[:, hi])
            values["width" + tag] = q[:, hi] - q[:, lo]
        values["brier"] = (probability(q, threshold) - significance) ** 2
        values["brier_05"] = (0.05 - significance) ** 2
        groups = values.groupby(["station_id", "lead_hours"])
        stats = groups.mean()
        stats["n"] = groups.size()
        stats["model"] = label
        metrics.append(stats.reset_index())
    pd.concat(metrics, ignore_index=True).to_csv(
        OUTPUT / "residual_comparison.csv", index=False
    )
    print(
        f"{len(frame):,} common verification rows from {frame.station_id.nunique()} basins",
        flush=True,
    )


if __name__ == "__main__":
    main()
