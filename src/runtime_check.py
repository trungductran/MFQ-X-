"""Compare forward-pass time under the same CPU conditions and check lead causality."""

import platform
import statistics
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from .paths import RESULTS
from .controlled_benchmark import build, MODELS, LEAD_HOURS


def main():
    (RESULTS / "revision").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(715)
    device = torch.device("cpu")
    size = 32
    future = torch.randn(size, 240, 11)
    hourly = torch.randn(size, 8760, 11)
    keys = {
        "hourly": hourly[:, -168:],
        "six_hourly": hourly[:, -720:].reshape(size, 120, 6, 11).mean(dim=2),
        "daily": hourly.reshape(size, 365, 24, 11).mean(dim=2),
    }
    batch = {
        "future_forcing": future,
        "static_attributes": torch.randn(size, 33),
        "history_by_frequency": keys,
        "history_masks": {
            k: torch.ones(v.shape[:2], dtype=torch.bool) for k, v in keys.items()
        },
        "flow_history": torch.zeros(size, 168),
        "flow_mask": torch.zeros(size, 168, dtype=torch.bool),
        "gauge_available": torch.zeros(size, dtype=torch.bool),
        "future_mask": torch.ones(size, 240, dtype=torch.bool),
    }
    edited = dict(batch, future_forcing=future.clone())
    edited["future_forcing"][:, 24:] += 2.0
    lead = LEAD_HOURS.index(24)
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    rows = []
    with torch.no_grad():
        for name in MODELS:
            model = build(name).eval()
            if name == "Hourly Transformer":

                def forward(b):
                    return model(b, hourly)

            elif name == "Quantile MF-LSTM":
                daily = keys["daily"][:, :351]
                recent = hourly[:, -336:]
                missing = torch.zeros(size, 336)

                def forward(b):
                    return model(
                        daily,
                        recent,
                        b["static_attributes"],
                        missing,
                        missing.bool(),
                        b["future_forcing"],
                    )

            else:
                histories = {k: keys[k] for k in model.frequency_encoders}
                if name == "Hourly-only MFQ-X":
                    histories["hourly"] = hourly.reshape(size, 365, 264)
                masks = {
                    k: torch.ones(v.shape[:2], dtype=torch.bool)
                    for k, v in histories.items()
                }

                def forward(b):
                    return model(
                        histories,
                        b["future_forcing"],
                        b["static_attributes"],
                        b["flow_history"],
                        b["flow_mask"],
                        b["gauge_available"],
                        history_masks=masks,
                        future_mask=b["future_mask"],
                    )

            a, b = forward(batch), forward(edited)
            torch.testing.assert_close(
                a[:, : lead + 1], b[:, : lead + 1], atol=1e-5, rtol=1e-5
            )
            assert not torch.allclose(a[:, lead + 1 :], b[:, lead + 1 :])
            for _ in range(4):
                forward(batch)
            times = []
            for _ in range(30):
                start = time.perf_counter()
                forward(batch)
                times.append(time.perf_counter() - start)
            rows.append(
                dict(
                    model=name,
                    milliseconds_per_batch=statistics.median(times) * 1000,
                    p25_ms=np.quantile(times, 0.25) * 1000,
                    p75_ms=np.quantile(times, 0.75) * 1000,
                    batch_size=size,
                    threads=4,
                    processor=cpu,
                    torch=torch.__version__,
                    test="CPU forward, synthetic batch",
                )
            )
            print(name, rows[-1]["milliseconds_per_batch"], flush=True)
    pd.DataFrame(rows).to_csv(
        (RESULTS / "revision") / "benchmark_runtime.csv", index=False
    )


if __name__ == "__main__":
    main()
