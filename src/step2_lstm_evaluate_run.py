"""Evaluate trained Step-2 LSTMs on the 2015--2025 test period.

The development report uses one daily (24 h) issuance cycle for the gauged
direct model and complete non-overlapping daily blocks for the ungauged
observed-forcing simulation.
All ten ungauged fold predictions are out of basin and pooled before summary.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import gc
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .paths import CAMELSH_ROOT

from .analysis_cohort import analysis_cohort_mask
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm import GaugedMFLSTM, HESSMFLSTMConfig, UngaugedMFLSTM
from .step2_lstm_batches import HESSBatchFactory, HESSStationStore
from .step2_lstm_data import HESS_STATIC_ATTRIBUTES, load_camels_v2_attributes
from .step2_lstm_evaluation import (
    evaluate_gauged_lstm,
    evaluate_ungauged_lstm,
    load_hess_checkpoint,
    summarize_basin_metrics,
)
from .step2_lstm_training import HESSScaler


LSTM_PREDICTION_SCHEMA = pa.schema(
    [
        pa.field("gauge_mode", pa.string(), nullable=False),
        pa.field("experiment", pa.string(), nullable=False),
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("issue_time", pa.timestamp("ns"), nullable=True),
        pa.field("verification_time", pa.timestamp("ns"), nullable=False),
        pa.field("lead_hours", pa.int16(), nullable=True),
        pa.field("prediction_mm_h", pa.float32(), nullable=False),
        pa.field("observation_mm_h", pa.float32(), nullable=True),
        pa.field("target_available", pa.bool_(), nullable=False),
        pa.field("valid_pair", pa.bool_(), nullable=False),
    ],
    metadata={
        b"schema_version": b"1",
        b"content": b"Step-2 LSTM row-level predictions",
    },
)


def _required_prediction_columns(gauge_mode: str) -> set[str]:
    required = {
        "experiment",
        "station_id",
        "verification_time",
        "prediction_mm_h",
        "observation_mm_h",
        "target_available",
        "valid_pair",
    }
    if gauge_mode == "gauged":
        required.update(("issue_time", "lead_hours"))
    elif gauge_mode != "ungauged":
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'.")
    return required


def _prediction_arrow_table(frame: pd.DataFrame, gauge_mode: str) -> pa.Table:
    """Coerce one prediction chunk to the fixed compact Parquet schema."""

    missing = _required_prediction_columns(gauge_mode).difference(frame.columns)
    if missing:
        raise KeyError(f"prediction rows are missing columns: {sorted(missing)}")
    if frame.empty:
        return pa.Table.from_batches([], schema=LSTM_PREDICTION_SCHEMA)

    station = frame["station_id"].astype("string").str.strip().str.zfill(8)
    experiment = frame["experiment"].astype("string")
    verification = pd.to_datetime(frame["verification_time"], errors="raise")
    prediction = pd.to_numeric(frame["prediction_mm_h"], errors="raise")
    observation = pd.to_numeric(frame["observation_mm_h"], errors="coerce")
    target_available = frame["target_available"].astype("boolean")
    valid_pair = frame["valid_pair"].astype("boolean")
    if station.isna().any() or experiment.isna().any():
        raise ValueError("experiment and station_id must be non-null.")
    if verification.isna().any():
        raise ValueError("verification_time must be non-null.")
    if not np.isfinite(prediction.to_numpy(dtype=np.float64)).all():
        raise ValueError("prediction_mm_h must be finite.")
    if target_available.isna().any() or valid_pair.isna().any():
        raise ValueError("prediction validity flags must be non-null.")

    if gauge_mode == "gauged":
        issue = pd.to_datetime(frame["issue_time"], errors="raise")
        lead = pd.to_numeric(frame["lead_hours"], errors="raise")
        if issue.isna().any() or lead.isna().any():
            raise ValueError("gauged issue_time and lead_hours must be non-null.")
        lead_values = lead.to_numpy(dtype=np.float64)
        if (
            not np.equal(lead_values, np.floor(lead_values)).all()
            or np.any(lead_values < np.iinfo(np.int16).min)
            or np.any(lead_values > np.iinfo(np.int16).max)
        ):
            raise ValueError("lead_hours must contain int16-compatible integers.")
        issue_array = pa.Array.from_pandas(issue, type=pa.timestamp("ns"))
        lead_array = pa.array(lead_values.astype(np.int16), type=pa.int16())
    else:
        issue_array = pa.nulls(len(frame), type=pa.timestamp("ns"))
        lead_array = pa.nulls(len(frame), type=pa.int16())

    arrays = [
        pa.array([gauge_mode] * len(frame), type=pa.string()),
        pa.Array.from_pandas(experiment, type=pa.string()),
        pa.Array.from_pandas(station, type=pa.string()),
        issue_array,
        pa.Array.from_pandas(verification, type=pa.timestamp("ns")),
        lead_array,
        pa.array(prediction.to_numpy(dtype=np.float32), type=pa.float32()),
        pa.Array.from_pandas(
            observation.to_numpy(dtype=np.float32), type=pa.float32()
        ),
        pa.array(target_available.to_numpy(dtype=bool), type=pa.bool_()),
        pa.array(valid_pair.to_numpy(dtype=bool), type=pa.bool_()),
    ]
    return pa.Table.from_arrays(arrays, schema=LSTM_PREDICTION_SCHEMA)


class LSTMPredictionParquetWriter:
    """Incrementally write predictions and atomically publish on completion."""

    def __init__(
        self,
        destination: str | Path,
        *,
        chunk_rows: int = 250_000,
    ) -> None:
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive.")
        self.destination = Path(destination).expanduser().resolve()
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=f".{self.destination.name}.",
            suffix=".tmp",
            dir=self.destination.parent,
            delete=False,
        )
        handle.close()
        self.temporary_path = Path(handle.name)
        self.chunk_rows = int(chunk_rows)
        self.row_count = 0
        self._writer: pq.ParquetWriter | None = None
        self._committed = False
        try:
            self._writer = pq.ParquetWriter(
                self.temporary_path,
                LSTM_PREDICTION_SCHEMA,
                compression="zstd",
                use_dictionary=("gauge_mode", "experiment", "station_id"),
                write_statistics=True,
            )
        except BaseException:
            self.temporary_path.unlink(missing_ok=True)
            raise

    def write(self, predictions: pd.DataFrame, *, gauge_mode: str) -> None:
        """Write one model/fold table in bounded row chunks."""

        if self._writer is None or self._committed:
            raise RuntimeError("prediction writer is closed.")
        for start in range(0, len(predictions), self.chunk_rows):
            chunk = predictions.iloc[start : start + self.chunk_rows]
            table = _prediction_arrow_table(chunk, gauge_mode)
            if table.num_rows:
                self._writer.write_table(table, row_group_size=table.num_rows)
                self.row_count += table.num_rows

    def commit(self) -> None:
        """Close the Parquet footer and atomically replace the destination."""

        if self._writer is None or self._committed:
            raise RuntimeError("prediction writer is already closed.")
        try:
            self._writer.close()
            self._writer = None
            os.replace(self.temporary_path, self.destination)
            self._committed = True
        except BaseException:
            self._writer = None
            self.temporary_path.unlink(missing_ok=True)
            raise

    def abort(self) -> None:
        """Close an incomplete writer and remove only its private temp file."""

        if self._writer is not None:
            with suppress(Exception):
                self._writer.close()
            self._writer = None
        if not self._committed:
            self.temporary_path.unlink(missing_ok=True)

    def __enter__(self) -> "LSTMPredictionParquetWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.abort()


def _device(requested: str | None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_model(
    checkpoint_directory: Path,
    mode: str,
    device: torch.device,
) -> tuple[torch.nn.Module, HESSScaler]:
    run = json.loads((checkpoint_directory / "run_config.json").read_text())
    architecture = HESSMFLSTMConfig(**run["architecture"])
    model = UngaugedMFLSTM(architecture) if mode == "ungauged" else GaugedMFLSTM(architecture)
    load_hess_checkpoint(model, checkpoint_directory / "best.pt", device=device)
    scaler = HESSScaler.from_json(checkpoint_directory / "scaler.json")
    return model, scaler


def _eligible_ids(
    folds: pd.DataFrame,
    *,
    mode: str,
    held_out_fold: int | None = None,
) -> list[str]:
    keep = analysis_cohort_mask(folds)
    if mode == "gauged":
        pass
    else:
        if held_out_fold is None:
            raise ValueError("held_out_fold is required for ungauged evaluation.")
        keep &= folds["spatial_fold"].astype(int) == held_out_fold
    return folds.loc[keep, "station_id"].tolist()


def _save_performance_figure(summary: pd.DataFrame, path: Path) -> None:
    colors = {
        "gauged_direct_multilead": "#7B3329",
        "ungauged_observed_forcing": "#D69A3A",
    }
    labels = {
        "gauged_direct_multilead": "Gauged direct forecast",
        "ungauged_observed_forcing": "Ungauged observed-forcing simulation",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
    for experiment, frame in summary.groupby("experiment", sort=False):
        frame = frame.sort_values("lead_hours")
        x = frame["lead_hours"].to_numpy()
        color = colors[experiment]
        for axis, metric, title in zip(
            axes,
            ("nse", "kge"),
            ("Median basin NSE", "Median basin KGE"),
            strict=True,
        ):
            median = frame[f"median_{metric}"].to_numpy()
            lower = frame[f"q25_{metric}"].to_numpy()
            upper = frame[f"q75_{metric}"].to_numpy()
            axis.plot(x, median, color=color, linewidth=2, label=labels[experiment])
            axis.fill_between(x, lower, upper, color=color, alpha=0.15)
            axis.set_title(title)
            axis.axhline(0, color="0.4", linewidth=0.8, linestyle="--")
            axis.grid(alpha=0.25)
            axis.set_xlabel("Nominal lead time [h]")
    axes[0].set_ylabel("NSE [-]")
    axes[1].set_ylabel("KGE [-]")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("MF-LSTM test performance, 2015–2025 (503 basins)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def evaluate_development_suite(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    seed: int = 110,
    device: str | None = None,
    minimum_pairs_per_basin: int = 365,
    gauged_issue_stride_hours: int = 24,
    prediction_output: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one gauged checkpoint and ten ungauged fold checkpoints."""

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    results = project / "Results"
    checkpoints = results / "step2_lstm_checkpoints"
    folds = pd.read_csv(
        results / "step2_spatial_folds.csv", dtype={"station_id": "string"}
    )
    folds["station_id"] = folds["station_id"].str.zfill(8)
    attributes = load_camels_v2_attributes(camels, folds["station_id"])
    if attributes.shape[1] != len(HESS_STATIC_ATTRIBUTES):
        raise ValueError("evaluation attribute profile differs from training.")
    runtime_device = _device(device)
    per_basin_parts: list[pd.DataFrame] = []
    prediction_path = (
        results / "step2_lstm_predictions.parquet"
        if prediction_output is None
        else Path(prediction_output).expanduser().resolve()
    )

    gauged_directory = checkpoints / "gauged" / f"seed_{seed}"
    gauged_model, gauged_scaler = _load_model(gauged_directory, "gauged", runtime_device)
    gauged_ids = _eligible_ids(folds, mode="gauged")
    print(f"GAUGED evaluation: {len(gauged_ids)} basins", flush=True)
    gauged_store = HESSStationStore.from_camels_h(
        camels,
        gauged_ids,
        scaler=gauged_scaler,
        static_attributes=attributes,
    )
    gauged_batches = HESSBatchFactory(
        gauged_store,
        mode="gauged",
        start=TEMPORAL_SPLITS["test"][0],
        end=TEMPORAL_SPLITS["test"][1],
        batch_size=1024,
        seed=seed,
        shuffle=False,
        stride_hours=gauged_issue_stride_hours,
        minimum_flow_history_fraction=0.80,
        allow_observed_future_forcing=True,
    )
    gauged_tables = evaluate_gauged_lstm(
        gauged_model,
        gauged_batches,
        gauged_scaler,
        device=runtime_device,
    )
    prediction_writer = LSTMPredictionParquetWriter(prediction_path)
    try:
        prediction_writer.write(gauged_tables.predictions, gauge_mode="gauged")
        gauged_metrics = gauged_tables.per_basin
        gauged_metrics["spatial_fold"] = pd.NA
        per_basin_parts.append(gauged_metrics)
        del gauged_tables, gauged_batches, gauged_store, gauged_model, gauged_scaler
        gc.collect()
        if runtime_device.type == "mps":
            torch.mps.empty_cache()

        for fold in range(10):
            directory = checkpoints / "ungauged" / f"fold_{fold}" / f"seed_{seed}"
            model, scaler = _load_model(directory, "ungauged", runtime_device)
            station_ids = _eligible_ids(folds, mode="ungauged", held_out_fold=fold)
            print(
                f"UNGAUGED fold {fold}: {len(station_ids)} held-out basins",
                flush=True,
            )
            store = HESSStationStore.from_camels_h(
                camels,
                station_ids,
                scaler=scaler,
                static_attributes=attributes,
            )
            batches = HESSBatchFactory(
                store,
                mode="ungauged",
                start=TEMPORAL_SPLITS["test"][0],
                end=TEMPORAL_SPLITS["test"][1],
                batch_size=1024,
                seed=seed,
                shuffle=False,
                stride_hours=24,
                require_basin_target_std=False,
            )
            tables = evaluate_ungauged_lstm(
                model,
                batches,
                scaler,
                device=runtime_device,
                split="test",
            )
            prediction_writer.write(tables.predictions, gauge_mode="ungauged")
            metrics = tables.per_basin
            metrics["spatial_fold"] = fold
            per_basin_parts.append(metrics)
            del tables, batches, store, model, scaler
            gc.collect()
            if runtime_device.type == "mps":
                torch.mps.empty_cache()
        prediction_writer.commit()
    except BaseException:
        prediction_writer.abort()
        raise

    per_basin = pd.concat(per_basin_parts, ignore_index=True)
    per_basin["reportable"] = (
        (per_basin["n"] >= minimum_pairs_per_basin)
        & np.isfinite(per_basin["nse"])
        & np.isfinite(per_basin["kge"])
    )
    reportable = per_basin.loc[per_basin["reportable"]].copy()
    summary = summarize_basin_metrics(reportable)
    per_basin.to_csv(results / "step2_lstm_per_basin_metrics.csv", index=False)
    summary.to_csv(results / "step2_lstm_performance_summary.csv", index=False)
    figure_path = results / "figures" / "step2_lstm_performance.png"
    _save_performance_figure(summary, figure_path)
    metadata: dict[str, Any] = {
        "status": "preliminary one-seed development performance",
        "seed": seed,
        "static_attribute_count": len(HESS_STATIC_ATTRIBUTES),
        "minimum_pairs_per_basin": minimum_pairs_per_basin,
        "gauged_issue_stride_hours": gauged_issue_stride_hours,
        "ungauged_endpoint_stride_hours": 24,
        "test_period": TEMPORAL_SPLITS["test"],
        "gauged_forcing_semantics": "observed NLDAS oracle/perfect-forcing hindcast",
        "ungauged_semantics": "observed-forcing regional simulation; lead invariant",
        "row_level_predictions": str(prediction_path),
        "row_level_prediction_rows": prediction_writer.row_count,
        "row_level_prediction_schema_version": 1,
        "row_level_prediction_storage": (
            "incremental PyArrow ParquetWriter; Zstandard compression; atomic publish"
        ),
        "per_basin_rows": len(per_basin),
        "reportable_rows": len(reportable),
    }
    (results / "step2_lstm_performance_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return per_basin, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--camels-root",
        type=Path,
        default=CAMELSH_ROOT,
    )
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument("--gauged-issue-stride-hours", type=int, default=24)
    parser.add_argument(
        "--prediction-output",
        type=Path,
        default=None,
        help=(
            "Combined row-level Parquet destination (default: "
            "Results/step2_lstm_predictions.parquet)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    _, summary = evaluate_development_suite(
        project_root=args.project_root,
        camels_root=args.camels_root,
        seed=args.seed,
        device=args.device,
        gauged_issue_stride_hours=args.gauged_issue_stride_hours,
        prediction_output=args.prediction_output,
    )
    columns = [
        "experiment",
        "lead_hours",
        "n_basins",
        "median_nse",
        "median_kge",
        "median_rmse_mm_h",
        "fraction_nse_positive",
    ]
    print(summary.loc[:, columns].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
