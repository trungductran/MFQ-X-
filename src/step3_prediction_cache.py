"""Persist calibrated MFGAP-X test predictions for Step 3 diagnostics.

Step 2 intentionally discarded row-level MFGAP-X predictions after scoring.
Figures that evaluate event peaks, threshold probabilities, and forecast-window
frequency behavior need those rows.  This module reruns *frozen* checkpoints
and calibrators on the daily test schedule and writes one compressed
Parquet part per station chunk.  It never retrains or refits calibration.

The command is job-scoped so the gauged model and ten ungauged outer folds can
be run concurrently without sharing writable files::

    python -m src.step3_prediction_cache --gauge-mode gauged
    python -m src.step3_prediction_cache --gauge-mode ungauged --fold 0

Completed jobs are idempotent: a matching ``completion.json`` causes a clean
skip.  Part files are written to a temporary name and atomically published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Literal, Mapping

import pandas as pd
import torch

from .analysis_cohort import (
    EXPECTED_ANALYSIS_COHORT_SIZE,
    analysis_station_ids,
    cohort_id_sha256,
)
from .step2_experiment import TEMPORAL_SPLITS
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_data import HESS_STATIC_ATTRIBUTES, load_camels_v2_attributes
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_evaluate_run import (
    DEFAULT_CAMELS_H_ROOT,
    DEFAULT_ISSUE_STRIDE_HOURS,
    DEFAULT_STATION_CHUNK_SIZE,
    _apply_frozen_calibrator,
    _checkpoint_directory,
    _chunks,
    _load_checkpoint_model,
    _load_frozen_calibrator,
    _load_manifest,
    _release_device_cache,
    _resolve_device,
    _test_station_ids,
)
from .step2_mfgap_evaluation import predict_mfgapx_direct
from .step2_mfgap_paths import resolve_mfgap_checkpoint_root


GaugeMode = Literal["gauged", "ungauged"]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = PROJECT_ROOT / "Results" / "step3_cache" / "mfgap_calibrated_predictions"
DEFAULT_CALIBRATION_ROOT = (
    PROJECT_ROOT / "Results" / "step2_mfgap_calibration_station_bias_default"
)
_JOB_IDENTITY_FILENAME = "_JOB_IDENTITY.json"
_JOB_IDENTITY_SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _job_directory(root: Path, mode: GaugeMode, fold: int | None) -> Path:
    if mode == "gauged":
        return root / "gauge_mode=gauged" / "held_out_fold=none"
    if fold not in range(10):
        raise ValueError("ungauged prediction export requires --fold 0 through 9")
    return root / "gauge_mode=ungauged" / f"held_out_fold={fold}"


def _read_completion(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if payload.get("status") == "complete" else None


def _read_json_object(path: Path) -> dict[str, Any] | None:
    """Read one JSON object, returning ``None`` for missing or invalid data."""

    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON object atomically within its destination directory."""

    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _job_identity_matches(
    observed: Mapping[str, Any] | None,
    expected: Mapping[str, Any],
) -> bool:
    """Return whether every output-defining field matches the current job."""

    return observed is not None and all(
        observed.get(field) == value for field, value in expected.items()
    )


def _completion_parts_match(destination: Path, completion: Mapping[str, Any]) -> bool:
    """Check that a completion manifest still owns intact part files."""

    parts = completion.get("parts")
    if not isinstance(parts, list) or len(parts) != completion.get("part_count"):
        return False
    expected_names: set[str] = set()
    for item in parts:
        if not isinstance(item, dict):
            return False
        name = item.get("part")
        digest = item.get("sha256")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.startswith("part-")
            or not name.endswith(".parquet")
            or not isinstance(digest, str)
            or name in expected_names
        ):
            return False
        path = destination / name
        if not path.is_file() or _sha256(path) != digest:
            return False
        expected_names.add(name)
    actual_names = {path.name for path in destination.glob("part-*.parquet")}
    return actual_names == expected_names


def _prepare_part_cache(
    destination: Path,
    identity: Mapping[str, Any],
    *,
    force_reset: bool = False,
) -> bool:
    """Prepare a job directory and report whether its parts may be reused.

    A changed or missing identity invalidates every old part before the new
    identity is published. This ordering keeps an interrupted rebuild from
    mixing files created under different issue schedules or model artifacts.
    """

    identity_path = destination / _JOB_IDENTITY_FILENAME
    existing = _read_json_object(identity_path)
    reusable = not force_reset and _job_identity_matches(existing, identity)
    if not reusable:
        for part_path in destination.glob("part-*.parquet"):
            part_path.unlink()
        identity_path.unlink(missing_ok=True)
        _atomic_write_json(identity_path, identity)
    return reusable


def finalize_prediction_cache(
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
) -> dict[str, Any]:
    """Validate all 11 jobs and write one dataset-level manifest.

    The function intentionally refuses to publish a root manifest while any
    job is incomplete.  Figure notebooks can therefore treat its presence as
    the readiness signal for row-level diagnostics.
    """

    root = Path(cache_root).expanduser().resolve()
    job_paths = [
        root / "gauge_mode=gauged" / "held_out_fold=none" / "completion.json"
    ]
    job_paths.extend(
        root
        / "gauge_mode=ungauged"
        / f"held_out_fold={fold}"
        / "completion.json"
        for fold in range(10)
    )
    missing = [str(path) for path in job_paths if _read_completion(path) is None]
    if missing:
        raise FileNotFoundError(
            "prediction cache is not complete; missing job manifests: "
            + ", ".join(missing)
        )
    jobs = [_read_completion(path) for path in job_paths]
    assert all(job is not None for job in jobs)
    concrete = [job for job in jobs if job is not None]
    for completion_path, job in zip(job_paths, concrete, strict=True):
        if not _completion_parts_match(completion_path.parent, job):
            raise RuntimeError(
                f"prediction-cache job has missing or changed parts: "
                f"{completion_path.parent}"
            )
    station_count = sum(int(job["station_count"]) for job in concrete)
    expected_station_count = 2 * EXPECTED_ANALYSIS_COHORT_SIZE
    if station_count != expected_station_count:
        raise RuntimeError(
            f"expected {expected_station_count:,} mode-specific basins, "
            f"observed {station_count:,}"
        )
    cohort_hashes = {job.get("analysis_cohort_sha256") for job in concrete}
    if None in cohort_hashes or len(cohort_hashes) != 1:
        raise RuntimeError("prediction-cache jobs do not share one analysis cohort")
    common_fields = (
        "identity_schema_version",
        "seed",
        "issue_stride_hours",
        "batch_size",
        "station_chunk_size",
        "test_period",
        "lead_hours",
        "quantiles",
        "forcing_semantics",
        "physical_quantile_policy",
    )
    for field in common_fields:
        values = {json.dumps(job[field], sort_keys=True) for job in concrete}
        if len(values) != 1:
            raise RuntimeError(f"prediction-cache jobs disagree on {field}")
    payload = {
        "status": "complete",
        "schema_version": 3,
        "job_count": len(concrete),
        "gauged_jobs": 1,
        "ungauged_outer_fold_jobs": 10,
        "mode_specific_station_count": station_count,
        "basins_per_mode": EXPECTED_ANALYSIS_COHORT_SIZE,
        "analysis_cohort_sha256": next(iter(cohort_hashes)),
        "row_count": sum(int(job["row_count"]) for job in concrete),
        "valid_row_count": sum(int(job["valid_row_count"]) for job in concrete),
        **{field: concrete[0][field] for field in common_fields},
        "jobs": [
            {
                "gauge_mode": job["gauge_mode"],
                "held_out_fold": job["held_out_fold"],
                "station_count": job["station_count"],
                "row_count": job["row_count"],
                "valid_row_count": job["valid_row_count"],
                "part_count": job["part_count"],
                "station_ids_sha256": job["station_ids_sha256"],
                "checkpoint_sha256": job["checkpoint_sha256"],
                "run_config_sha256": job["run_config_sha256"],
                "scaler_sha256": job["scaler_sha256"],
                "calibrator_sha256": job["calibrator_sha256"],
                "calibration_metadata_sha256": job[
                    "calibration_metadata_sha256"
                ],
            }
            for job in concrete
        ],
    }
    destination = root / "_MANIFEST.json"
    temporary = root / f"._MANIFEST.{os.getpid()}.tmp"
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, destination)
    return payload


def export_calibrated_prediction_job(
    *,
    project_root: str | Path = PROJECT_ROOT,
    camels_root: str | Path = DEFAULT_CAMELS_H_ROOT,
    cache_root: str | Path = DEFAULT_CACHE_ROOT,
    calibration_root: str | Path = DEFAULT_CALIBRATION_ROOT,
    checkpoint_root: str | Path | None = None,
    gauge_mode: GaugeMode,
    held_out_fold: int | None = None,
    seed: int = 110,
    device: str | None = "cpu",
    issue_stride_hours: int = DEFAULT_ISSUE_STRIDE_HOURS,
    batch_size: int = 256,
    station_chunk_size: int = DEFAULT_STATION_CHUNK_SIZE,
    torch_threads: int | None = 4,
) -> dict[str, Any]:
    """Export one frozen model job and return its completion manifest."""

    if gauge_mode == "gauged":
        if held_out_fold is not None:
            raise ValueError("gauged prediction export must not set a fold")
    elif gauge_mode == "ungauged":
        if isinstance(held_out_fold, bool) or held_out_fold not in range(10):
            raise ValueError("ungauged prediction export requires fold 0 through 9")
    else:
        raise ValueError("gauge_mode must be 'gauged' or 'ungauged'")
    for name, value in {
        "issue_stride_hours": issue_stride_hours,
        "batch_size": batch_size,
        "station_chunk_size": station_chunk_size,
    }.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if torch_threads is not None:
        if isinstance(torch_threads, bool) or torch_threads <= 0:
            raise ValueError("torch_threads must be a positive integer or None")
        torch.set_num_threads(int(torch_threads))

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    cache = Path(cache_root).expanduser().resolve()
    calibration = Path(calibration_root).expanduser().resolve()
    checkpoints = resolve_mfgap_checkpoint_root(project, checkpoint_root)
    manifest = _load_manifest(project)
    stations = _test_station_ids(
        manifest, gauge_mode=gauge_mode, held_out_fold=held_out_fold
    )
    cohort_hash = cohort_id_sha256(
        analysis_station_ids(manifest, validate_size=True)
    )
    destination = _job_directory(cache, gauge_mode, held_out_fold)
    completion_path = destination / "completion.json"
    existing = _read_completion(completion_path)
    runtime_device = _resolve_device(device)
    checkpoint_directory = _checkpoint_directory(
        checkpoints,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    model, scaler, run, _ = _load_checkpoint_model(
        checkpoint_directory,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        device=runtime_device,
    )
    calibrator, calibration_metadata, calibration_directory = _load_frozen_calibrator(
        calibration,
        checkpoint_directory,
        gauge_mode=gauge_mode,
        held_out_fold=held_out_fold,
        seed=seed,
    )
    minimum_history = (
        float(
            run.get("development_run", {}).get(
                "minimum_gauged_history_fraction", 0.80
            )
        )
        if gauge_mode == "gauged"
        else 0.0
    )
    checkpoint_path = checkpoint_directory / "best.pt"
    run_config_path = checkpoint_directory / "run_config.json"
    scaler_path = checkpoint_directory / "scaler.json"
    calibrator_path = calibration_directory / "calibrator.json"
    calibration_metadata_path = calibration_directory / "calibration_metadata.json"
    forcing_semantics = "observed NLDAS oracle/perfect-forcing hindcast"
    physical_quantile_policy = "inverse-scaled values are not clipped at zero"
    job_identity: dict[str, Any] = {
        "identity_schema_version": _JOB_IDENTITY_SCHEMA_VERSION,
        "gauge_mode": gauge_mode,
        "held_out_fold": held_out_fold,
        "seed": seed,
        "station_count": len(stations),
        "station_ids_sha256": cohort_id_sha256(stations),
        "analysis_cohort_sha256": cohort_hash,
        "issue_stride_hours": issue_stride_hours,
        "batch_size": batch_size,
        "station_chunk_size": station_chunk_size,
        "test_period": list(TEMPORAL_SPLITS["test"]),
        "lead_hours": list(run["architecture"]["lead_hours"]),
        "quantiles": list(run["architecture"]["quantiles"]),
        "minimum_flow_history_fraction": minimum_history,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "run_config_sha256": _sha256(run_config_path),
        "scaler_sha256": _sha256(scaler_path),
        "calibrator_sha256": _sha256(calibrator_path),
        "calibration_metadata_sha256": _sha256(calibration_metadata_path),
        "calibration_maximum_input_time": calibration_metadata.get(
            "maximum_input_time"
        ),
        "forcing_semantics": forcing_semantics,
        "physical_quantile_policy": physical_quantile_policy,
    }
    completion_identity_matches = _job_identity_matches(existing, job_identity)
    completion_parts_match = (
        completion_identity_matches
        and existing is not None
        and _completion_parts_match(destination, existing)
    )
    if completion_parts_match:
        del model
        _release_device_cache(runtime_device)
        print(f"SKIP complete cache job: {destination}", flush=True)
        return existing

    destination.mkdir(parents=True, exist_ok=True)
    reuse_parts = _prepare_part_cache(
        destination,
        job_identity,
        force_reset=completion_identity_matches,
    )
    completion_path.unlink(missing_ok=True)
    (cache / "_MANIFEST.json").unlink(missing_ok=True)
    attributes = load_camels_v2_attributes(camels, manifest["station_id"])
    if attributes.shape != (len(manifest), len(HESS_STATIC_ATTRIBUTES)):
        del model
        _release_device_cache(runtime_device)
        raise ValueError("attribute profile differs from the frozen training profile")
    started = time.time()
    rows = 0
    valid_rows = 0
    parts: list[dict[str, Any]] = []
    try:
        for chunk_index, station_chunk in enumerate(
            _chunks(stations, station_chunk_size), start=1
        ):
            part_path = destination / f"part-{chunk_index:04d}.parquet"
            if reuse_parts and part_path.exists():
                frame = pd.read_parquet(
                    part_path,
                    columns=["station_id", "valid_pair"],
                )
                cached_stations = set(
                    frame["station_id"].astype(str).str.zfill(8).unique()
                )
                if cached_stations == set(station_chunk):
                    part_rows = len(frame)
                    part_valid = int(frame["valid_pair"].astype(bool).sum())
                    parts.append(
                        {
                            "part": part_path.name,
                            "station_count": len(station_chunk),
                            "rows": part_rows,
                            "valid_rows": part_valid,
                            "sha256": _sha256(part_path),
                        }
                    )
                    rows += part_rows
                    valid_rows += part_valid
                    print(f"reuse {part_path.name}: {part_rows:,} rows", flush=True)
                    continue

            print(
                f"{gauge_mode} fold={held_out_fold} chunk {chunk_index}: "
                f"{station_chunk[0]}..{station_chunk[-1]}",
                flush=True,
            )
            store = HESSStationStore.from_camels_h(
                camels,
                station_chunk,
                scaler=scaler,
                static_attributes=attributes,
            )
            batches = MFGAPBatchFactory(
                store,
                mode=gauge_mode,
                start=TEMPORAL_SPLITS["test"][0],
                end=TEMPORAL_SPLITS["test"][1],
                batch_size=batch_size,
                seed=seed,
                shuffle=False,
                stride_hours=issue_stride_hours,
                minimum_flow_history_fraction=minimum_history,
                allow_observed_future_forcing=True,
                require_basin_target_std=False,
            )
            predictions = predict_mfgapx_direct(
                model,
                batches,
                scaler,
                gauge_mode=gauge_mode,
                held_out_fold=held_out_fold,
                device=runtime_device,
            )
            calibrated_predictions = _apply_frozen_calibrator(
                predictions,
                calibrator,
                scaler,
                quantiles=model.config.quantiles,
            )
            calibrated_predictions["station_id"] = (
                calibrated_predictions["station_id"].astype(str).str.zfill(8)
            )
            calibrated_predictions["gauge_mode"] = gauge_mode
            calibrated_predictions["held_out_fold"] = (
                -1 if held_out_fold is None else int(held_out_fold)
            )
            # Put identity/provenance first while retaining all nine quantiles.
            leading = [
                "gauge_mode",
                "held_out_fold",
                "station_id",
                "issue_time",
                "verification_time",
                "lead_hours",
                "observation_mm_h",
                "prediction_mm_h",
                "target_available",
                "valid_pair",
                "experiment",
                "calibration",
            ]
            remaining = [
                column
                for column in calibrated_predictions.columns
                if column not in leading
            ]
            calibrated_predictions = calibrated_predictions.loc[:, leading + remaining]
            temporary = destination / f".{part_path.name}.{os.getpid()}.tmp"
            calibrated_predictions.to_parquet(
                temporary,
                index=False,
                engine="pyarrow",
                compression="zstd",
            )
            os.replace(temporary, part_path)
            part_rows = len(calibrated_predictions)
            part_valid = int(calibrated_predictions["valid_pair"].astype(bool).sum())
            rows += part_rows
            valid_rows += part_valid
            parts.append(
                {
                    "part": part_path.name,
                    "station_count": len(station_chunk),
                    "rows": part_rows,
                    "valid_rows": part_valid,
                    "sha256": _sha256(part_path),
                }
            )
            del calibrated_predictions, predictions, batches, store
            _release_device_cache(runtime_device)
        expected_part_names = {item["part"] for item in parts}
        for stale_part in destination.glob("part-*.parquet"):
            if stale_part.name not in expected_part_names:
                stale_part.unlink()
    finally:
        del model
        _release_device_cache(runtime_device)

    payload: dict[str, Any] = {
        "status": "complete",
        "schema_version": 3,
        **job_identity,
        "analysis_cohort_size": EXPECTED_ANALYSIS_COHORT_SIZE,
        "row_count": rows,
        "valid_row_count": valid_rows,
        "part_count": len(parts),
        "checkpoint": str(checkpoint_path),
        "calibrator": str(calibrator_path),
        "elapsed_seconds": time.time() - started,
        "parts": parts,
    }
    temporary_completion = destination / f".completion.{os.getpid()}.tmp"
    temporary_completion.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_completion, completion_path)
    print(
        f"COMPLETE {gauge_mode} fold={held_out_fold}: {rows:,} rows, "
        f"{valid_rows:,} valid ({payload['elapsed_seconds'] / 60:.1f} min)",
        flush=True,
    )
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--camels-root", default=str(DEFAULT_CAMELS_H_ROOT))
    parser.add_argument("--cache-root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--calibration-root", default=str(DEFAULT_CALIBRATION_ROOT))
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--gauge-mode", choices=("gauged", "ungauged"), required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int, default=110)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--issue-stride-hours", type=int, default=DEFAULT_ISSUE_STRIDE_HOURS
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--station-chunk-size", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser


def main() -> None:
    args = _parser().parse_args()
    export_calibrated_prediction_job(
        project_root=args.project_root,
        camels_root=args.camels_root,
        cache_root=args.cache_root,
        calibration_root=args.calibration_root,
        checkpoint_root=args.checkpoint_root,
        gauge_mode=args.gauge_mode,
        held_out_fold=args.fold,
        seed=args.seed,
        device=args.device,
        issue_stride_hours=args.issue_stride_hours,
        batch_size=args.batch_size,
        station_chunk_size=args.station_chunk_size,
        torch_threads=args.torch_threads,
    )


if __name__ == "__main__":
    main()
