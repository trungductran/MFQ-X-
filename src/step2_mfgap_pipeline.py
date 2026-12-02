"""Resumable command-line training for the Step-2 MFGAP-X experiments.

The suite fits eleven independent models for seed 110: one gauged regional
model using every training-eligible basin and ten ungauged outer-fold models,
each excluding its held-out basin fold from weights and preprocessing.  Every
model predicts the same 39 direct leads through +240 h.  The meteorology after
issue time is CAMELS-H observed NLDAS analysis and is therefore explicitly
labelled as oracle forcing, not an operational weather forecast.

Defaults mirror the active LSTM development budget (30 epochs, 50 000
training samples and 20 000 validation samples per epoch), including a batch
size of 256.  Batch sizes and sample caps are exposed on the CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from .paths import CAMELSH_ROOT

from .step2_data import load_camels_h_station
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_data import (
    HESS_FORCING_VARIABLES,
    HESS_STATIC_ATTRIBUTES,
    load_camels_v2_attributes,
)
from .step2_lstm_training import HESSScaler, fit_hess_scaler
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_paths import (
    DEFAULT_MFGAP_CHECKPOINT_ROOT,
    resolve_mfgap_checkpoint_root,
)
from .step2_mfgap_training import MFGAPTrainingConfig, fit_mfgapx
from .step2_model import HydroModelConfig, LEAD_HOURS


GaugeMode = Literal["gauged", "ungauged"]


@dataclass(frozen=True, slots=True)
class MFGAPDevelopmentRunConfig:
    """Reproducible one-seed MFGAP-X development settings."""

    seed: int = 110
    samples_per_epoch: int = 50_000
    validation_samples: int = 20_000
    ungauged_training_stride_hours: int = 24
    gauged_training_stride_hours: int = 1
    validation_issue_stride_hours: int = 24
    minimum_gauged_history_fraction: float = 0.80
    epochs: int = 30
    train_batch_size: int = 256
    evaluation_batch_size: int = 256
    d_model: int = 96
    n_heads: int = 4
    encoder_layers: int = 2
    dropout: float = 0.10
    uniform_lead_weight_blend: float = 0.0
    basin_normalized_mse_weight: float = 0.0

    def __post_init__(self) -> None:
        integer_fields = (
            "samples_per_epoch",
            "validation_samples",
            "ungauged_training_stride_hours",
            "gauged_training_stride_hours",
            "validation_issue_stride_hours",
            "epochs",
            "train_batch_size",
            "evaluation_batch_size",
            "d_model",
            "n_heads",
            "encoder_layers",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 0.0 <= self.minimum_gauged_history_fraction <= 1.0:
            raise ValueError("minimum_gauged_history_fraction must be in [0, 1].")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if (
            not np.isfinite(self.uniform_lead_weight_blend)
            or not 0.0 <= self.uniform_lead_weight_blend <= 1.0
        ):
            raise ValueError("uniform_lead_weight_blend must be finite and in [0, 1].")
        if (
            not np.isfinite(self.basin_normalized_mse_weight)
            or self.basin_normalized_mse_weight < 0
        ):
            raise ValueError(
                "basin_normalized_mse_weight must be finite and non-negative."
            )


def _boolean_series(values: pd.Series, *, name: str) -> pd.Series:
    """Parse a manifest Boolean column without treating ``"False"`` as true."""

    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype("string").str.strip().str.lower()
    mapping = {"true": True, "1": True, "false": False, "0": False}
    invalid = normalized[~normalized.isin(mapping)].drop_duplicates().tolist()
    if invalid:
        raise ValueError(f"{name} contains invalid Boolean values: {invalid[:10]}")
    return normalized.map(mapping).astype(bool)


def _load_tables(
    project_root: Path,
    camels_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the shared 10-fold manifest and active attributes."""

    fold_path = project_root / "Results" / "step2_spatial_folds.csv"
    if not fold_path.is_file():
        raise FileNotFoundError(fold_path)
    folds = pd.read_csv(fold_path, dtype={"station_id": "string"})
    required = {"station_id", "spatial_fold", "training_eligible"}
    missing = required.difference(folds.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    folds["station_id"] = folds["station_id"].str.strip().str.zfill(8)
    if folds["station_id"].isna().any() or folds["station_id"].duplicated().any():
        raise ValueError("fold manifest station IDs must be present and unique.")
    folds["spatial_fold"] = pd.to_numeric(
        folds["spatial_fold"], errors="raise"
    ).astype(int)
    if sorted(folds["spatial_fold"].unique().tolist()) != list(range(10)):
        raise ValueError("spatial folds must be numbered 0 through 9.")
    folds["training_eligible"] = _boolean_series(
        folds["training_eligible"], name="training_eligible"
    )

    attributes = load_camels_v2_attributes(camels_root, folds["station_id"])
    expected = (len(folds), len(HESS_STATIC_ATTRIBUTES))
    if attributes.shape != expected:
        raise ValueError(
            f"active CAMELS attributes must have shape {expected}, got {attributes.shape}."
        )
    return folds, attributes


def _training_records(
    station_ids: list[str],
    *,
    camels_root: Path,
    attributes: pd.DataFrame,
):
    """Stream raw training-period forcing and specific discharge for scaling."""

    start, end = (np.datetime64(value) for value in TEMPORAL_SPLITS["train"])
    total = len(station_ids)
    for position, station in enumerate(station_ids, start=1):
        series = load_camels_h_station(
            camels_root,
            station,
            forcing_variables=HESS_FORCING_VARIABLES,
        )
        keep = (series.time >= start) & (series.time <= end)
        if not keep.any():
            raise ValueError(f"training-eligible station {station} has no training hours.")
        area = float(attributes.loc[station, "area_gages2"])
        target = series.discharge_m3s.astype(np.float32) * np.float32(3.6 / area)
        target[(~np.isfinite(target)) | (target < 0)] = np.nan
        if position == 1 or position % 50 == 0 or position == total:
            print(f"  scaler data {position:>3}/{total}: {station}", flush=True)
        yield station, series.forcing[keep], target[keep]


def _job_basins(
    folds: pd.DataFrame,
    mode: GaugeMode,
    held_out_fold: int | None,
) -> list[str]:
    """Return leakage-safe development basins for one independent fit."""

    required = {"station_id", "spatial_fold", "training_eligible"}
    missing = required.difference(folds.columns)
    if missing:
        raise KeyError(f"fold manifest is missing columns: {sorted(missing)}")
    eligible = _boolean_series(folds["training_eligible"], name="training_eligible")
    if mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged jobs require held_out_fold 0 through 9.")
        eligible &= folds["spatial_fold"].astype(int) != held_out_fold
    elif mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged jobs do not use a held-out fold.")
    else:  # pragma: no cover - constrained by the public type and CLI
        raise ValueError("mode must be 'gauged' or 'ungauged'.")
    basins = folds.loc[eligible, "station_id"].astype(str).str.zfill(8).tolist()
    if not basins:
        raise ValueError("no training-eligible basins remain for this job.")
    return basins


def _completed(output_directory: Path, epochs: int) -> bool:
    """Return true only when both history and best checkpoint are complete."""

    history_path = output_directory / "history.csv"
    checkpoint_path = output_directory / "best.pt"
    if not history_path.is_file() or not checkpoint_path.is_file():
        return False
    try:
        history = pd.read_csv(history_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return False
    if "epoch" not in history or history.empty:
        return False
    completed_epoch = pd.to_numeric(history["epoch"], errors="coerce").max()
    return bool(np.isfinite(completed_epoch) and int(completed_epoch) >= epochs)


def _validate_completed_objective_config(
    output_directory: Path,
    requested: MFGAPDevelopmentRunConfig,
) -> None:
    """Prevent a completed checkpoint from hiding a changed loss objective."""

    path = output_directory / "run_config.json"
    recorded: dict[str, Any] = {}
    if path.is_file():
        payload = json.loads(path.read_text())
        development = payload.get("development_run", {})
        if not isinstance(development, dict):
            raise ValueError(f"completed run has malformed development_run: {path}")
        recorded = development
    defaults = MFGAPDevelopmentRunConfig()
    mismatches: list[str] = []
    for name in (
        "uniform_lead_weight_blend",
        "basin_normalized_mse_weight",
    ):
        recorded_value = float(recorded.get(name, getattr(defaults, name)))
        requested_value = float(getattr(requested, name))
        if recorded_value != requested_value:
            mismatches.append(
                f"{name}={recorded_value:g} (completed) versus "
                f"{requested_value:g} (requested)"
            )
    if mismatches:
        raise ValueError(
            "completed checkpoint uses a different training objective: "
            + "; ".join(mismatches)
        )


def _model_config(run_config: MFGAPDevelopmentRunConfig) -> HydroModelConfig:
    """Create the fixed-information MFGAP-X architecture for every job."""

    return HydroModelConfig(
        forcing_dim=len(HESS_FORCING_VARIABLES),
        static_dim=len(HESS_STATIC_ATTRIBUTES),
        d_model=run_config.d_model,
        n_heads=run_config.n_heads,
        encoder_layers=run_config.encoder_layers,
        dropout=run_config.dropout,
        lead_hours=LEAD_HOURS,
        use_nwm_prior=False,
    )


def _job_group(mode: GaugeMode, held_out_fold: int | None, seed: int) -> str:
    if mode == "gauged":
        return f"gauged/seed_{seed}"
    return f"ungauged/fold_{held_out_fold}/seed_{seed}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write small job metadata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def train_mfgap_job(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    mode: GaugeMode,
    held_out_fold: int | None,
    device: torch.device | str,
    run_config: MFGAPDevelopmentRunConfig = MFGAPDevelopmentRunConfig(),
    checkpoint_root: str | Path | None = None,
    skip_completed: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Train one independent gauged or outer-fold ungauged MFGAP-X model."""

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    folds, attributes = _load_tables(project, camels)
    station_ids = _job_basins(folds, mode, held_out_fold)
    group = _job_group(mode, held_out_fold, run_config.seed)
    resolved_checkpoint_root = resolve_mfgap_checkpoint_root(
        project, checkpoint_root
    )
    output = resolved_checkpoint_root / group
    if skip_completed and _completed(output, run_config.epochs):
        _validate_completed_objective_config(output, run_config)
        print(f"SKIP completed {group}", flush=True)
        return {
            "checkpoint_group": group,
            "gauge_mode": mode,
            "held_out_fold": held_out_fold,
            "status": "skipped_complete",
            "checkpoint_root": str(resolved_checkpoint_root),
            "checkpoint_directory": str(output),
        }

    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(
        f"START {group}: {len(station_ids)} training basins, "
        f"{run_config.samples_per_epoch} samples/epoch on {device}",
        flush=True,
    )

    scaler_path = output / "scaler.json"
    if resume and scaler_path.is_file():
        scaler = HESSScaler.from_json(scaler_path)
        expected_std = set(station_ids)
        actual_std = set(scaler.basin_target_std)
        if expected_std != actual_std:
            raise ValueError(
                "saved scaler basin membership differs from the requested job; "
                "remove the stale checkpoint directory or disable resume."
            )
        print("  restored fold-local scaler", flush=True)
    else:
        scaler = fit_hess_scaler(
            _training_records(
                station_ids,
                camels_root=camels,
                attributes=attributes,
            ),
            attributes.loc[station_ids],
        )
        scaler.save_json(scaler_path)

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
    common: dict[str, Any] = {
        "store": store,
        "mode": mode,
        "seed": run_config.seed,
        "minimum_flow_history_fraction": minimum_history,
        "allow_observed_future_forcing": True,
        "require_basin_target_std": True,
    }
    training_stride = (
        run_config.ungauged_training_stride_hours
        if mode == "ungauged"
        else run_config.gauged_training_stride_hours
    )
    train = MFGAPBatchFactory(
        start=TEMPORAL_SPLITS["train"][0],
        end=TEMPORAL_SPLITS["train"][1],
        batch_size=run_config.train_batch_size,
        shuffle=True,
        samples_per_epoch=run_config.samples_per_epoch,
        stride_hours=training_stride,
        **common,
    )
    validation = MFGAPBatchFactory(
        start=TEMPORAL_SPLITS["validation"][0],
        end=TEMPORAL_SPLITS["validation"][1],
        batch_size=run_config.evaluation_batch_size,
        shuffle=True,
        samples_per_epoch=run_config.validation_samples,
        stride_hours=run_config.validation_issue_stride_hours,
        **common,
    )

    architecture = _model_config(run_config)
    training = MFGAPTrainingConfig(
        epochs=run_config.epochs,
        train_batch_size=run_config.train_batch_size,
        evaluation_batch_size=run_config.evaluation_batch_size,
        samples_per_epoch=run_config.samples_per_epoch,
        seed=run_config.seed,
        uniform_lead_weight_blend=run_config.uniform_lead_weight_blend,
        basin_normalized_mse_weight=run_config.basin_normalized_mse_weight,
    )
    _write_json(
        output / "run_config.json",
        {
            "model_name": "MFGAP-X",
            "mode": mode,
            "held_out_fold": held_out_fold,
            "station_count": len(station_ids),
            "checkpoint_root": str(resolved_checkpoint_root),
            "development_run": asdict(run_config),
            "architecture": asdict(architecture),
            "temporal_splits": TEMPORAL_SPLITS,
            "lead_hours": list(LEAD_HOURS),
            "static_attributes": list(HESS_STATIC_ATTRIBUTES),
            "forcing_variables": list(HESS_FORCING_VARIABLES),
            "future_forcing_semantics": "observed NLDAS oracle/hindcast",
            "frequency_scaling": (
                "hourly fold-standardized values; Rainf and PotEvap standardized "
                "anomalies summed within 6 h and 24 h blocks"
            ),
            "gauge_dropout_probability": 0.0,
            "nwm_prior": False,
            "weights_shared_between_gauge_modes": False,
        },
    )
    fit = fit_mfgapx(
        architecture,
        train,
        validation,
        gauge_mode=mode,
        output_directory=output,
        device=device,
        training_config=training,
        resume=resume,
        verbose=True,
    )
    elapsed = time.time() - started
    if fit.history.empty:
        raise RuntimeError("MFGAP-X training returned an empty history.")
    validation_losses = pd.to_numeric(
        fit.history.get("validation_loss", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    result = {
        "checkpoint_group": group,
        "gauge_mode": mode,
        "held_out_fold": held_out_fold,
        "status": "complete",
        "checkpoint_root": str(resolved_checkpoint_root),
        "checkpoint_directory": str(output),
        "elapsed_seconds": elapsed,
        "final_epoch": int(pd.to_numeric(fit.history["epoch"]).max()),
        "final_train_loss": float(fit.history.iloc[-1]["train_loss"]),
        "best_validation_loss": (
            float(validation_losses.min()) if len(validation_losses) else float("nan")
        ),
        "training_basins": len(station_ids),
        "train_samples_per_epoch": train.epoch_samples,
        "validation_samples": validation.epoch_samples,
        "forcing_semantics": "observed_nldas_oracle",
    }
    _write_json(output / "completion.json", result)
    print(f"DONE {group}: {json.dumps(result)}", flush=True)

    del fit, train, validation, store, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return selected


def run_development_suite(
    *,
    project_root: str | Path,
    camels_root: str | Path,
    modes: tuple[GaugeMode, ...] = ("gauged", "ungauged"),
    folds: tuple[int, ...] = tuple(range(10)),
    device: torch.device | str | None = None,
    run_config: MFGAPDevelopmentRunConfig = MFGAPDevelopmentRunConfig(),
    checkpoint_root: str | Path | None = None,
    status_path: str | Path | None = None,
    skip_completed: bool = True,
    resume: bool = True,
) -> pd.DataFrame:
    """Run the gauged fit and selected ungauged folds sequentially."""

    unknown_modes = sorted(set(modes).difference({"gauged", "ungauged"}))
    if unknown_modes:
        raise ValueError(f"unknown modes: {unknown_modes}")
    if not modes:
        raise ValueError("modes must not be empty.")
    if len(folds) != len(set(folds)) or any(
        isinstance(fold, bool) or fold not in range(10) for fold in folds
    ):
        raise ValueError("folds must be unique integers from 0 through 9.")
    selected_device = _resolve_device(device)
    jobs: list[tuple[GaugeMode, int | None]] = []
    if "gauged" in modes:
        jobs.append(("gauged", None))
    if "ungauged" in modes:
        jobs.extend(("ungauged", fold) for fold in folds)

    project = Path(project_root).expanduser().resolve()
    resolved_checkpoint_root = resolve_mfgap_checkpoint_root(
        project, checkpoint_root
    )
    default_checkpoint_root = resolve_mfgap_checkpoint_root(project)
    if status_path is None:
        resolved_status_path = (
            project / "Results" / "step2_mfgap_training_status.csv"
            if resolved_checkpoint_root == default_checkpoint_root
            else resolved_checkpoint_root / "training_status.csv"
        )
    else:
        requested_status_path = Path(status_path).expanduser()
        resolved_status_path = (
            requested_status_path
            if requested_status_path.is_absolute()
            else project / requested_status_path
        ).resolve()
    results: list[dict[str, Any]] = []
    for mode, fold in jobs:
        result = train_mfgap_job(
            project_root=project,
            camels_root=camels_root,
            mode=mode,
            held_out_fold=fold,
            device=selected_device,
            run_config=run_config,
            checkpoint_root=resolved_checkpoint_root,
            skip_completed=skip_completed,
            resume=resume,
        )
        results.append(result)
        resolved_status_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = resolved_status_path.with_suffix(
            resolved_status_path.suffix + ".tmp"
        )
        pd.DataFrame(results).to_csv(temporary, index=False)
        temporary.replace(resolved_status_path)
    return pd.DataFrame(results)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--camels-root",
        type=Path,
        default=CAMELSH_ROOT,
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=DEFAULT_MFGAP_CHECKPOINT_ROOT,
        help=(
            "MFGAP-X checkpoint root. Relative paths are resolved from "
            "--project-root."
        ),
    )
    parser.add_argument(
        "--status-path",
        type=Path,
        default=None,
        help=(
            "Optional worker-specific training-status CSV. Relative paths are "
            "resolved from --project-root; use one per concurrent worker."
        ),
    )
    parser.add_argument(
        "--mode", choices=("both", "gauged", "ungauged"), default="both"
    )
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--samples-per-epoch", type=int, default=50_000)
    parser.add_argument("--validation-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--evaluation-batch-size", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument(
        "--uniform-lead-weight-blend",
        type=float,
        default=0.0,
        help=(
            "Convex blend from established group-balanced lead weights (0) "
            "to uniform-per-lead weights (1)."
        ),
    )
    parser.add_argument(
        "--basin-normalized-mse-weight",
        type=float,
        default=0.0,
        help=(
            "Optional coefficient for an MF-LSTM-style basin-normalized "
            "median squared-error auxiliary."
        ),
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument(
        "--no-skip-completed",
        action="store_true",
        help="Re-enter jobs even when their requested epoch count is complete.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh rather than restoring an existing last.pt checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    modes: tuple[GaugeMode, ...] = (
        ("gauged", "ungauged") if args.mode == "both" else (args.mode,)
    )
    config = MFGAPDevelopmentRunConfig(
        seed=args.seed,
        samples_per_epoch=args.samples_per_epoch,
        validation_samples=args.validation_samples,
        epochs=args.epochs,
        train_batch_size=args.train_batch_size,
        evaluation_batch_size=args.evaluation_batch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        encoder_layers=args.encoder_layers,
        uniform_lead_weight_blend=args.uniform_lead_weight_blend,
        basin_normalized_mse_weight=args.basin_normalized_mse_weight,
    )
    frame = run_development_suite(
        project_root=args.project_root,
        camels_root=args.camels_root,
        modes=modes,
        folds=tuple(args.folds),
        device=args.device,
        run_config=config,
        checkpoint_root=args.checkpoint_root,
        status_path=args.status_path,
        skip_completed=not args.no_skip_completed,
        resume=not args.no_resume,
    )
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()


__all__ = [
    "MFGAPDevelopmentRunConfig",
    "main",
    "run_development_suite",
    "train_mfgap_job",
]
