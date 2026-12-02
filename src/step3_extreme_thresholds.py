"""Build leakage-free basin flood thresholds for Step 3 diagnostics.

Thresholds are calculated from observed CAMELS-H discharge no later than
2014-12-31 23:00, before the frozen 2015--2025 test period.  Streamflow is
converted from m3 s-1 to basin-normalized mm h-1 with the Step 1 drainage area.
The resulting cache is shared by the event-error and probability-value figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import xarray as xr

from .paths import CAMELSH_ROOT

from .analysis_cohort import cohort_id_sha256, load_analysis_cohort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMELSH_ROOT = CAMELSH_ROOT
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "Results" / "step3_cache" / "pretest_flow_thresholds.csv"
)
PRETEST_END = np.datetime64("2014-12-31T23:00:00", "ns")


def normalize_station_id(value: object) -> str:
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise ValueError(f"invalid station ID: {value!r}")
    return text.zfill(8)


def build_pretest_flow_thresholds(
    *,
    project_root: str | Path = PROJECT_ROOT,
    camels_root: str | Path = DEFAULT_CAMELSH_ROOT,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> pd.DataFrame:
    """Calculate q90/q95/q99 thresholds from pre-test hourly observations."""

    project = Path(project_root).expanduser().resolve()
    camels = Path(camels_root).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    selected = load_analysis_cohort(project / "Results")
    required = {"station_id", "drainage_area_km2"}
    missing = required.difference(selected.columns)
    if missing:
        raise KeyError(f"analysis-cohort table is missing columns: {sorted(missing)}")
    selected["station_id"] = selected["station_id"].map(normalize_station_id)
    if selected["station_id"].duplicated().any():
        raise ValueError("analysis-cohort table contains duplicate station IDs")

    rows: list[dict[str, object]] = []
    started = time.time()
    for position, record in enumerate(selected.itertuples(index=False), start=1):
        station = normalize_station_id(record.station_id)
        area = float(record.drainage_area_km2)
        if not np.isfinite(area) or area <= 0:
            raise ValueError(f"invalid drainage area for {station}: {area}")
        path = camels / "Hourly" / f"{station}_hourly.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        with xr.open_dataset(path) as dataset:
            if "streamflow" not in dataset or "time" not in dataset:
                raise KeyError(f"{path} lacks streamflow/time")
            time_values = dataset["time"].values.astype("datetime64[ns]")
            keep_time = time_values <= PRETEST_END
            discharge = dataset["streamflow"].values[keep_time].astype(np.float64)
        discharge = discharge[np.isfinite(discharge) & (discharge >= 0)]
        flow = discharge * (3.6 / area)
        quantiles = (
            np.quantile(flow, [0.90, 0.95, 0.99])
            if len(flow)
            else np.full(3, np.nan)
        )
        rows.append(
            {
                "station_id": station,
                "pretest_end": str(PRETEST_END),
                "n_pretest_observations": int(len(flow)),
                "q90_mm_h": float(quantiles[0]),
                "q95_mm_h": float(quantiles[1]),
                "q99_mm_h": float(quantiles[2]),
            }
        )
        if position % 50 == 0 or position == len(selected):
            print(f"thresholds: {position}/{len(selected)} basins", flush=True)

    frame = pd.DataFrame(rows).sort_values("station_id").reset_index(drop=True)
    if frame[["q90_mm_h", "q95_mm_h", "q99_mm_h"]].isna().any().any():
        absent = frame.loc[
            frame["q95_mm_h"].isna(), "station_id"
        ].tolist()
        raise ValueError(f"basins lack pre-test observations: {absent}")
    if not (
        (frame["q90_mm_h"] <= frame["q95_mm_h"])
        & (frame["q95_mm_h"] <= frame["q99_mm_h"])
    ).all():
        raise RuntimeError("computed quantile thresholds are not monotone")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    metadata = {
        "status": "complete",
        "source": str(camels / "Hourly" / "{station_id}_hourly.nc"),
        "station_count": int(len(frame)),
        "analysis_cohort_sha256": cohort_id_sha256(frame["station_id"]),
        "analysis_cohort": "common 503-basin period-eligible reporting cohort",
        "pretest_end": str(PRETEST_END),
        "units": "mm h-1",
        "negative_and_nonfinite_observations": "excluded",
        "quantiles": [0.90, 0.95, 0.99],
        "output": str(output),
        "elapsed_seconds": time.time() - started,
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--camels-root", default=str(DEFAULT_CAMELSH_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    build_pretest_flow_thresholds(
        project_root=args.project_root,
        camels_root=args.camels_root,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
