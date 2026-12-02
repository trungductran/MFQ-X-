"""Run the archived gauged MFQ-X weights on the two bundled basin excerpts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .paths import RESULTS, ROOT
from .step2_lstm_evaluation import load_hess_scaler
from .step2_lstm_batches import HESSStationStore
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_evaluation import predict_mfgapx_direct
from .step2_model import DEFAULT_QUANTILES, LEAD_HOURS, HydroModelConfig, MFGAPX

EXAMPLE = ROOT / "example"


def run_example(device: str = "cpu") -> pd.DataFrame:
    """Return raw, site-normalized forecasts and observations in mm/h."""
    attributes = pd.read_csv(
        EXAMPLE / "basin_attributes.csv", dtype={"station_id": str}
    )
    attributes = attributes.set_index("station_id")
    scaler = load_hess_scaler(EXAMPLE / "scaler.json")
    store = HESSStationStore.from_camels_h(
        EXAMPLE, list(attributes.index), scaler=scaler, static_attributes=attributes
    )
    batches = MFGAPBatchFactory(
        store,
        mode="gauged",
        start="2015-05-01",
        end="2015-07-31T23",
        batch_size=16,
        stride_hours=168,
        shuffle=False,
        minimum_flow_history_fraction=0.8,
        allow_observed_future_forcing=True,
    )
    saved = torch.load(
        EXAMPLE / "mfqx_gauged_weights.pt", map_location="cpu", weights_only=True
    )
    config = HydroModelConfig(
        11, 33, d_model=96, n_heads=4, encoder_layers=2, use_nwm_prior=False
    )
    model = MFGAPX(config)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    frame = predict_mfgapx_direct(
        model, batches, scaler, gauge_mode="gauged", device=device
    )
    assert set(frame.lead_hours) == set(LEAD_HOURS)
    assert frame.groupby("station_id").size().index.tolist() == sorted(attributes.index)
    quantiles = [
        f"prediction_q_{str(level).replace('.', 'p')}_mm_h"
        for level in DEFAULT_QUANTILES
    ]
    assert np.isfinite(frame[quantiles]).all().all()
    assert np.all(np.diff(frame[quantiles].to_numpy(), axis=1) >= 0)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument(
        "--output", type=Path, default=RESULTS / "example_predictions.csv"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    frame = run_example(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(
        f"Wrote {len(frame):,} rows from {frame.station_id.nunique()} basins to {args.output}"
    )


if __name__ == "__main__":
    main()
