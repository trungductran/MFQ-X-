"""Controlled, perfect-forcing, ungauged CAMELSH comparison. Run from project root."""

import argparse
import copy
import json
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .paths import RESULTS, CAMELSH_ROOT
from .step2_lstm import GaugedMFLSTM, HESSMFLSTMConfig
from .step2_lstm_batches import HESSStationStore
from .step2_lstm_training import fit_hess_scaler
from .step2_mfgap_batches import MFGAPBatchFactory
from .step2_mfgap_pipeline import _load_tables, _training_records
from .step2_model import (
    DEFAULT_QUANTILES,
    LEAD_HOURS,
    DurationEmbedding,
    MFGAPX,
    HydroModelConfig,
    MonotoneQuantileHead,
    count_trainable_parameters,
)
from .step2_training import HydroForecastLoss

OUTPUT = RESULTS / "revision"
PREDICTIONS = OUTPUT / "Predictions"
MODELS = (
    "MFQ-X",
    "No 6 h",
    "No cross-attention",
    "No temporal mixing",
    "Unordered head",
    "Hourly Transformer",
    "Quantile MF-LSTM",
    "Hourly-only MFQ-X",
    "No 6 h matched width",
)
LEVELS = np.asarray(DEFAULT_QUANTILES)
MED = DEFAULT_QUANTILES.index(0.5)
LEADS = np.asarray(LEAD_HOURS)


class MaskedMean(nn.Module):
    """Replace query-key weighting with a causal uniform average."""

    def __init__(self, width):
        super().__init__()
        self.values = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def forward(self, query, key, value, *, key_padding_mask, attn_mask, need_weights):
        allowed = (~attn_mask[None] & ~key_padding_mask[:, None]).to(value.dtype)
        return (
            self.output(allowed @ self.values(value) / allowed.sum(-1, keepdim=True)),
            None,
        )


class Tokenwise(nn.Module):
    """Keep the encoder's feed-forward block and replace attention by a tokenwise MLP."""

    def __init__(self, encoder):
        super().__init__()
        block = encoder.layers[0]
        self.block = block
        self.attention = nn.Sequential(
            nn.Linear(
                block.norm1.normalized_shape[0], 2 * block.norm1.normalized_shape[0]
            ),
            nn.GELU(),
            nn.Linear(
                2 * block.norm1.normalized_shape[0], block.norm1.normalized_shape[0]
            ),
        )
        del self.block.self_attn

    def forward(self, tokens, src_key_padding_mask=None):
        b = self.block
        tokens = tokens + b.dropout1(self.attention(b.norm1(tokens)))
        return tokens + b.dropout2(
            b.linear2(b.dropout(b.activation(b.linear1(b.norm2(tokens)))))
        )


class HourlyTransformer(nn.Module):
    """Single-resolution inputs with lossily projected 24-hour hourly-vector patches."""

    def __init__(self, width=40):
        super().__init__()
        self.history = nn.Linear(24 * 11, width)
        self.future = nn.Linear(11, width)
        self.static = nn.Linear(33, width)
        self.position = DurationEmbedding(width, 8760)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, 4, width * 4, 0.1, batch_first=True, norm_first=True
            ),
            2,
            enable_nested_tensor=False,
        )
        self.head = MonotoneQuantileHead(width, DEFAULT_QUANTILES)
        hour = torch.arange(1, 241)
        # Historical tokens can see all history. Future tokens can see history and their prefix.
        time_index = torch.cat((torch.zeros(365, dtype=torch.long), hour))
        self.register_buffer("mask", time_index[None, :] > time_index[:, None])
        self.register_buffer(
            "time", torch.cat((24 * torch.arange(365, 0, -1), hour)).float()
        )
        self.register_buffer("indices", torch.tensor(LEAD_HOURS) + 364)

    def forward(self, batch, hourly):
        history = self.history(hourly.reshape(len(hourly), 365, 24 * 11))
        future = self.future(batch["future_forcing"])
        tokens = torch.cat((history, future), 1)
        tokens = (
            tokens
            + self.position(self.time)[None]
            + self.static(batch["static_attributes"])[:, None]
        )
        return self.head(
            self.encoder(tokens, mask=self.mask).index_select(1, self.indices)
        )


def build(name):
    if name == "Hourly Transformer":
        return HourlyTransformer()
    if name == "Quantile MF-LSTM":
        return GaugedMFLSTM(
            HESSMFLSTMConfig(
                hidden_size=96, output_dropout=0.1, quantiles=DEFAULT_QUANTILES
            )
        )
    frequencies = (("hourly", 1), ("six_hourly", 6), ("daily", 24))
    if name in ("No 6 h", "No 6 h matched width"):
        frequencies = (frequencies[0], frequencies[-1])
    if name == "Hourly-only MFQ-X":
        frequencies = (("hourly", 24),)
    width = 36 if name in ("No 6 h matched width", "Hourly-only MFQ-X") else 32
    model = MFGAPX(
        HydroModelConfig(
            11,
            33,
            d_model=width,
            encoder_layers=1,
            frequency_steps=frequencies,
            use_nwm_prior=False,
        )
    )
    if name == "Hourly-only MFQ-X":
        model.frequency_encoders["hourly"].input_projection = nn.Linear(24 * 11, width)
    if name == "No cross-attention":
        model.cross_attention = MaskedMean(32)
    if name == "No temporal mixing":
        for encoder in model.frequency_encoders.values():
            encoder.encoder = Tokenwise(encoder.encoder)
    if name == "Unordered head":
        model.quantile_head = nn.Linear(32, len(LEVELS))
    return model


def inputs(factory, batch, name):
    if name not in ("Hourly Transformer", "Quantile MF-LSTM", "Hourly-only MFQ-X"):
        return None
    indices = batch["endpoint_index"].numpy()
    ids = tuple(factory.store)
    records = [factory.store[ids[i]] for i in batch["station_index"]]
    hours = 336 if name == "Quantile MF-LSTM" else 8760
    hourly = torch.from_numpy(
        np.stack([r.forcing[e - hours + 1 : e + 1] for r, e in zip(records, indices)])
    )
    if name != "Quantile MF-LSTM":
        return hourly
    daily = torch.from_numpy(
        np.stack(
            [
                r.forcing_24h_mean[e - 8736 : e - 335 : 24]
                for r, e in zip(records, indices)
            ]
        )
    )
    return daily, hourly


def predict(model, name, factory, batch, device):
    extra = inputs(factory, batch, name)
    future = batch["future_forcing"].to(device)
    static = batch["static_attributes"].to(device)
    if name == "Hourly Transformer":
        return model(
            {"future_forcing": future, "static_attributes": static}, extra.to(device)
        )
    if name == "Quantile MF-LSTM":
        daily, hourly = (value.to(device) for value in extra)
        missing = hourly.new_zeros(hourly.shape[:2])
        return model(daily, hourly, static, missing, missing.bool(), future)
    keys = model.frequency_encoders.keys()
    history = {key: batch["history_by_frequency"][key].to(device) for key in keys}
    masks = {key: batch["history_masks"][key].to(device) for key in keys}
    if name == "Hourly-only MFQ-X":
        history["hourly"] = extra.reshape(len(extra), 365, 24 * 11).to(device)
        masks["hourly"] = torch.ones((len(extra), 365), dtype=torch.bool, device=device)
    return model(
        history,
        future,
        static,
        batch["flow_history"].to(device),
        batch["flow_mask"].to(device),
        batch["gauge_available"].to(device),
        history_masks=masks,
        future_mask=batch["future_mask"].to(device),
    )


def evaluate(model, name, factory, device, epoch=0):
    model.eval()
    parts = []
    elapsed = 0.0
    with torch.no_grad():
        for batch in factory(epoch):
            start = time.perf_counter()
            p = predict(model, name, factory, batch, device).cpu().numpy()
            elapsed += time.perf_counter() - start
            parts.append(
                (
                    p,
                    batch["target"].numpy(),
                    batch["station_index"].numpy(),
                    batch["endpoint_time_ns"].numpy(),
                )
            )
    return tuple(np.concatenate(data) for data in zip(*parts)), elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camels", type=Path, default=CAMELSH_ROOT)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(110, 211, 312))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1536)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    _, attributes = _load_tables(RESULTS.parent, args.camels)
    cohort = pd.read_csv(
        RESULTS / "step2_analysis_cohort_503.csv", dtype={"station_id": str}
    )
    # Seeded sampling within ecoregion. Test stations all come from the existing outer fold 0.
    rng = np.random.default_rng(20261129)
    train_ids, test_ids = [], []
    for _, group in cohort.groupby("agg_ecoregion_code", sort=True):
        train_pool = np.sort(group.loc[group.spatial_fold.ne(0), "station_id"])
        test_pool = np.sort(group.loc[group.spatial_fold.eq(0), "station_id"])
        train_ids.extend(rng.choice(train_pool, min(5, len(train_pool)), replace=False))
        test_ids.extend(rng.choice(test_pool, min(2, len(test_pool)), replace=False))
    roles = {
        str(s): role
        for role, ids in (("train", train_ids), ("test", test_ids))
        for s in ids
    }
    cohort.loc[
        cohort.station_id.isin(roles),
        ["station_id", "agg_ecoregion_code", "spatial_fold"],
    ].assign(role=lambda df: df.station_id.map(roles)).to_csv(
        OUTPUT / "benchmark_basins.csv", index=False
    )
    scaler = fit_hess_scaler(
        _training_records(train_ids, camels_root=args.camels, attributes=attributes),
        attributes.loc[train_ids],
    )
    store = HESSStationStore.from_camels_h(
        args.camels, train_ids + test_ids, scaler=scaler, static_attributes=attributes
    )
    print(
        f"{len(train_ids)} training and {len(test_ids)} held-out basins, {platform.machine()}, {device}",
        flush=True,
    )

    def factory(ids, start, end, seed, stride, size=None, shuffle=False):
        return MFGAPBatchFactory(
            store,
            mode="ungauged",
            start=start,
            end=end,
            batch_size=64,
            station_ids=ids,
            seed=seed,
            shuffle=shuffle,
            stride_hours=stride,
            samples_per_epoch=size,
            allow_observed_future_forcing=True,
        )

    early = factory(train_ids, "2006-01-01", "2010-12-31T23", 816, 96, 1024, True)
    late = factory(train_ids, "2011-01-01", "2014-12-31T23", 817, 168, 512, True)
    test = factory(test_ids, "2015-01-01", "2025-12-31T23", 818, 168)
    loss = HydroForecastLoss().to(device)
    for name in args.models:
        for seed in args.seeds:
            tag = f"{MODELS.index(name):02d}_{seed}"
            output = PREDICTIONS / f"benchmark_{tag}.npz"
            if output.exists():
                with np.load(output) as saved:
                    old = json.loads(str(saved["metadata"]))
                if (old["epochs"], old["samples_per_epoch"], old["device"]) != (
                    args.epochs,
                    args.samples,
                    str(device),
                ):
                    raise ValueError(
                        f"{output} was produced under a different run configuration"
                    )
                continue
            torch.manual_seed(seed)
            model = build(name).to(device)
            parameters = count_trainable_parameters(model)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            train = factory(
                train_ids, "1980-01-01", "2005-12-31T23", seed, 24, args.samples, True
            )
            best, selected, best_epoch = float("inf"), None, None
            started = time.perf_counter()
            for epoch in range(args.epochs):
                model.train()
                for batch in train(epoch):
                    optimizer.zero_grad()
                    p = predict(model, name, train, batch, device)
                    value = loss(
                        p,
                        batch["target"].to(device),
                        target_mask=batch["target_mask"].to(device),
                    )
                    value.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                (p, y, _, _), _ = evaluate(model, name, early, device)
                score = float(loss.cpu()(torch.from_numpy(p), torch.from_numpy(y)))
                loss.to(device)
                if score < best:
                    best, selected, best_epoch = (
                        score,
                        copy.deepcopy(model.state_dict()),
                        epoch + 1,
                    )
                print(
                    name,
                    seed,
                    epoch + 1,
                    round(score, 5),
                    round(time.perf_counter() - started, 1),
                    flush=True,
                )
            fit_seconds = time.perf_counter() - started
            model.load_state_dict(selected)
            (valid, validation, _, _), _ = evaluate(model, name, late, device)
            (p, y, index, issue), infer_seconds = evaluate(model, name, test, device)
            # Sort the unordered model only for distributional verification. Track raw crossing first.
            crossing = np.mean((np.diff(p, axis=-1) < 0).any(axis=-1))
            valid, p = np.sort(valid, axis=-1), np.sort(p, axis=-1)
            raw = np.maximum(scaler.inverse_target(p), 0)
            # Common, lead-specific additive median calibration, frozen on 2011-2014 training basins.
            correction = np.nanmedian(validation - valid[..., MED], axis=0)
            adjusted = np.maximum(
                scaler.inverse_target(p + correction[None, :, None]), 0
            )
            # The directly trained quantile LSTM also supplies a median plus empirical residual benchmark.
            residual = np.nanquantile(validation - valid[..., MED], LEVELS, axis=0).T
            wrapped = np.maximum(
                scaler.inverse_target(p[..., MED, None] + residual[None]), 0
            )
            metadata = dict(
                model=name,
                seed=seed,
                epochs=args.epochs,
                samples_per_epoch=args.samples,
                parameters=parameters,
                fit_seconds=fit_seconds,
                seconds_per_1000=1000 * infer_seconds / len(p),
                batch_size=64,
                threads=args.threads,
                device=str(device),
                best_epoch=best_epoch,
                valid_loss=best,
                crossing=float(crossing),
            )
            temporary = output.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary,
                raw=raw,
                adjusted=adjusted,
                wrapped=wrapped,
                y=scaler.inverse_target(y),
                stations=np.asarray(tuple(store))[index],
                issue=issue,
                metadata=json.dumps(metadata),
            )
            temporary.replace(output)


if __name__ == "__main__":
    main()
