"""Command-line orchestration for Step-2 HESS-style LSTM experiments.

This module turns the reusable model/data/training components into resumable
jobs.  It trains one conventional gauged regional model and ten independently
fit outer-fold models for the ungauged experiment.  The default development
run retains the paper's architecture, optimizer, 30 epochs, and 24-hour
non-overlapping target blocks while capping each stochastic epoch at 50 000
basin-balanced windows so a complete ten-fold audit is computationally
practical on the local Apple-silicon workstation. The active model input is
the documented 33-attribute extension of the paper's 26 static features.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from .paths import CAMELSH_ROOT

from .step2_data import load_camels_h_station
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm import GaugedMFLSTM, HESSMFLSTMConfig, UngaugedMFLSTM
from .step2_lstm_batches import HESSBatchFactory, HESSStationStore
from .step2_lstm_data import (
    HESS_FORCING_VARIABLES,
    HESS_STATIC_ATTRIBUTES,
    load_camels_v2_attributes,
)
from .step2_lstm_training import (
    HESSLSTMTrainingConfig,
    fit_hess_lstm,
    fit_hess_scaler,
    set_reproducible_seed,
)


@dataclass(frozen=True)
class LSTMDevelopmentRunConfig:
    """Settings for a reproducible one-seed development run."""

    seed: int = 110
    samples_per_epoch: int = 50_000
    validation_samples: int = 20_000
    ungauged_stride_hours: int = 24
    gauged_training_stride_hours: int = 1
    evaluation_issue_stride_hours: int = 24
    minimum_gauged_history_fraction: float = 0.80
    epochs: int = 30
    train_batch_size: int = 256
    evaluation_batch_size: int = 1024

    def __post_init__(self) -> None:
        for name in (
            "samples_per_epoch",
            "validation_samples",
            "ungauged_stride_hours",
            "gauged_training_stride_hours",
            "evaluation_issue_stride_hours",
            "epochs",
            "train_batch_size",
            "evaluation_batch_size",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if not 0 <= self.minimum_gauged_history_fraction <= 1:
            raise ValueError("minimum_gauged_history_fraction must be in [0, 1].")


def _load_tables(
    project_root: Path,
    camels_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_path = project_root / "Results" / "step2_spatial_folds.csv"
    if not fold_path.is_file():
        raise FileNotFoundError(fold_path)
    folds = pd.read_csv(fold_path, dtype={"station_id": "string"})
    folds["station_id"] = folds["station_id"].str.zfill(8)
    required = {"station_id", "spatial_fold", "training_eligible"}
    missing = required.difference(folds.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    attributes = load_camels_v2_attributes(camels_root, folds["station_id"])
    if attributes.shape != (len(folds), len(HESS_STATIC_ATTRIBUTES)):
        raise ValueError(
            "every selected basin must have every configured static attribute."
        )
    return folds, attributes


def _training_records(
    station_ids: list[str],
    *,
    camels_root: Path,
    attributes: pd.DataFrame,
):
    start, end = (np.datetime64(value) for value in TEMPORAL_SPLITS["train"])
    total = len(station_ids)
    for position, station in enumerate(station_ids, start=1):
        series = load_camels_h_station(
            camels_root,
            station,
            forcing_variables=HESS_FORCING_VARIABLES,
        )
        keep = (series.time >= start) & (series.time <= end)
        area = float(attributes.loc[station, "area_gages2"])
        target = series.discharge_m3s.astype(np.float32) * np.float32(3.6 / area)
        target[(~np.isfinite(target)) | (target < 0)] = np.nan
        if position == 1 or position % 50 == 0 or position == total:
            print(
                f"  scaler data {position:>3}/{total}: {station}",
                flush=True,
            )
        yield station, series.forcing[keep], target[keep]


def _job_basins(
    folds: pd.DataFrame,
    mode: str,
    held_out_fold: int | None,
) -> list[str]:
    eligible = folds["training_eligible"].astype(bool)
    if mode == "ungauged":
        if held_out_fold is None or held_out_fold not in range(10):
            raise ValueError("ungauged jobs require held_out_fold 0 through 9.")
        eligible &= folds["spatial_fold"].astype(int) != held_out_fold
    elif mode != "gauged":
        raise ValueError("mode must be gauged or ungauged.")
    return folds.loc[eligible, "station_id"].tolist()


def _completed(output_directory: Path, epochs: int) -> bool:
    history_path = output_directory / "history.csv"
    checkpoint_path = output_directory / "best.pt"
    if not history_path.is_file() or not checkpoint_path.is_file():
        return False
    history = pd.read_csv(history_path)
    return bool(len(history) and int(history["epoch"].max()) >= epochs)


def train_lstm_job(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    mode: str,
    held_out_fold: int | None,
    device: torch.device | str,
    run_config: LSTMDevelopmentRunConfig = LSTMDevelopmentRunConfig(),
    skip_completed: bool = True,
) -> dict[str, Any]:
    """Train one gauged or outer-fold ungauged checkpoint."""

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    folds, attributes = _load_tables(project, camels)
    station_ids = _job_basins(folds, mode, held_out_fold)
    group = (
        f"gauged/seed_{run_config.seed}"
        if mode == "gauged"
        else f"ungauged/fold_{held_out_fold}/seed_{run_config.seed}"
    )
    output = project / "Results" / "step2_lstm_checkpoints" / group
    if skip_completed and _completed(output, run_config.epochs):
        print(f"SKIP completed {group}", flush=True)
        return {"checkpoint_group": group, "status": "skipped_complete"}

    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(
        f"START {group}: {len(station_ids)} training basins, "
        f"{run_config.samples_per_epoch} samples/epoch",
        flush=True,
    )
    scaler = fit_hess_scaler(
        _training_records(
            station_ids,
            camels_root=camels,
            attributes=attributes,
        ),
        attributes.loc[station_ids],
    )
    scaler.save_json(output / "scaler.json")
    print(f"  loading and indexing {len(station_ids)} station arrays", flush=True)
    store = HESSStationStore.from_camels_h(
        camels,
        station_ids,
        scaler=scaler,
        static_attributes=attributes,
    )
    print(f"  in-memory store: {store.memory_bytes / 2**30:.2f} GiB", flush=True)

    minimum_history = (
        run_config.minimum_gauged_history_fraction if mode == "gauged" else 0.0
    )
    common = {
        "store": store,
        "mode": mode,
        "seed": run_config.seed,
        "minimum_flow_history_fraction": minimum_history,
        "allow_observed_future_forcing": mode == "gauged",
    }
    training_stride = (
        run_config.ungauged_stride_hours
        if mode == "ungauged"
        else run_config.gauged_training_stride_hours
    )
    train = HESSBatchFactory(
        start=TEMPORAL_SPLITS["train"][0],
        end=TEMPORAL_SPLITS["train"][1],
        batch_size=run_config.train_batch_size,
        shuffle=True,
        samples_per_epoch=run_config.samples_per_epoch,
        stride_hours=training_stride,
        **common,
    )
    validation = HESSBatchFactory(
        start=TEMPORAL_SPLITS["validation"][0],
        end=TEMPORAL_SPLITS["validation"][1],
        batch_size=run_config.evaluation_batch_size,
        shuffle=True,
        samples_per_epoch=run_config.validation_samples,
        stride_hours=run_config.evaluation_issue_stride_hours,
        **common,
    )
    architecture = HESSMFLSTMConfig()
    # Weight initialization occurs in the constructor, so seed before it.
    set_reproducible_seed(run_config.seed)
    model = UngaugedMFLSTM(architecture) if mode == "ungauged" else GaugedMFLSTM(architecture)
    training = HESSLSTMTrainingConfig(
        epochs=run_config.epochs,
        train_batch_size=run_config.train_batch_size,
        evaluation_batch_size=run_config.evaluation_batch_size,
        samples_per_epoch=run_config.samples_per_epoch,
        seed=run_config.seed,
    )
    (output / "run_config.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "held_out_fold": held_out_fold,
                "station_count": len(station_ids),
                "development_run": asdict(run_config),
                "architecture": asdict(architecture),
                "temporal_splits": TEMPORAL_SPLITS,
                "forcing_semantics": "observed NLDAS oracle/hindcast",
            },
            indent=2,
        )
        + "\n"
    )
    history = fit_hess_lstm(
        model,
        train,
        validation,
        output_directory=output,
        device=device,
        config=training,
        resume=True,
        verbose=True,
    )
    elapsed = time.time() - started
    final = history.iloc[-1].to_dict()
    result = {
        "checkpoint_group": group,
        "status": "complete",
        "elapsed_seconds": elapsed,
        "final_epoch": int(final["epoch"]),
        "final_train_loss": float(final["train_loss"]),
        "best_validation_loss": float(history["validation_loss"].min()),
        "training_basins": len(station_ids),
    }
    (output / "completion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"DONE {group}: {json.dumps(result)}", flush=True)
    del model, train, validation, store, scaler
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def run_development_suite(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    modes: tuple[str, ...] = ("gauged", "ungauged"),
    folds: tuple[int, ...] = tuple(range(10)),
    device: torch.device | str | None = None,
    run_config: LSTMDevelopmentRunConfig = LSTMDevelopmentRunConfig(),
) -> pd.DataFrame:
    """Run one gauged job and/or selected ungauged outer folds sequentially."""

    if device is None:
        device = (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
    jobs: list[tuple[str, int | None]] = []
    if "gauged" in modes:
        jobs.append(("gauged", None))
    if "ungauged" in modes:
        jobs.extend(("ungauged", fold) for fold in folds)
    results = [
        train_lstm_job(
            project_root=project_root,
            camels_root=camels_root,
            mode=mode,
            held_out_fold=fold,
            device=device,
            run_config=run_config,
        )
        for mode, fold in jobs
    ]
    frame = pd.DataFrame(results)
    destination = Path(project_root) / "Results" / "step2_lstm_training_status.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--camels-root",
        type=Path,
        default=CAMELSH_ROOT,
    )
    parser.add_argument(
        "--mode",
        choices=("both", "gauged", "ungauged"),
        default="both",
    )
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--samples-per-epoch", type=int, default=50_000)
    parser.add_argument("--validation-samples", type=int, default=20_000)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    modes = ("gauged", "ungauged") if args.mode == "both" else (args.mode,)
    config = LSTMDevelopmentRunConfig(
        samples_per_epoch=args.samples_per_epoch,
        validation_samples=args.validation_samples,
    )
    frame = run_development_suite(
        project_root=args.project_root,
        camels_root=args.camels_root,
        modes=modes,
        folds=tuple(args.folds),
        device=args.device,
        run_config=config,
    )
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
