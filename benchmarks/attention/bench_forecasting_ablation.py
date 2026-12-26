"""Rolling-origin Corona waveform forecasts. Run with PYTHONPATH=src.

Use --compare-heads for the fixed-depth eager attention comparison.
The default reports per-horizon MAE for the original patching and routing study.
"""

import argparse
import csv
import sys
import time
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from foreblocks.nn.transformer import TransformerEncoder

HEADS = {
    # (KV heads, passes through the same stack)
    "mha": (4, 1),
    "gqa": (2, 1),
    "looped_gqa": (2, 2),
    "linear_plus_looped_gqa": (2, 2),
}


class Forecast(nn.Module):
    def __init__(self, patching, gate, router, *, kv_heads=None, loops=1):
        super().__init__()
        self.encoder = TransformerEncoder(
            input_size=1,
            d_model=32,
            n_heads=4,
            n_kv_heads=kv_heads,
            num_layers=2 // loops,
            loop_steps=loops,
            attention_kernel="auto" if kv_heads is None else "eager",
            ff_dim=64,
            patching=patching,
            dropout=0.0,
            attention_options={
                **({"use_mla": False} if kv_heads is not None else {}),
                "gated_attention": gate is not None,
                "gated_attention_mode": gate or "per_head",
            },
            moe_experts=4 if router else 0,
            moe_top_k=2,
            moe_options={
                "router_type": router,
                "router_aux_num_aux": 4,
                "use_bias": True,
                "moe_router_bias_balance": False,
            }
            if router
            else {},
        )
        self.head = nn.Linear(32, 8)
        self.baseline = None

    def forward(self, x):
        result = self.encoder(x.unsqueeze(-1))
        prediction = self.head(result.last_hidden_state[:, -1])
        if self.baseline is not None:
            prediction = prediction + self.baseline(x)
        return prediction, result.aux_loss


def repeated_kv(left, right):
    return left @ right.repeat_interleave(left.size(1) // right.size(1), dim=1)


def fit_linear(train, lookback):
    """Least squares with an intercept, using only complete training windows."""
    design = nn.functional.pad(train[:, :lookback].double(), (0, 1), value=1)
    weights = torch.linalg.lstsq(design, train[:, lookback:].double()).solution.float()

    def predict(x):
        return x @ weights[:-1] + weights[-1]

    return predict


def fit(train, lookback, name, gate, router, seed):
    torch.manual_seed(seed)
    if name == "persistence":
        return lambda x: x[:, -1:].expand(-1, 8), 0
    linear_params = (lookback + 1) * 8
    if name == "linear":
        return fit_linear(train, lookback), linear_params

    heads, loops = HEADS.get(name, (None, 1))
    with redirect_stdout(sys.stderr):
        model = Forecast(
            "none" if heads else name, gate, router, kv_heads=heads, loops=loops
        ).to(train.device)
    params = sum(p.numel() for p in model.parameters())
    if name == "linear_plus_looped_gqa":
        model.baseline = fit_linear(train, lookback)
        params += linear_params
        # Start from the fitted linear forecast and learn a correction.
        nn.init.zeros_(model.head.weight)
        nn.init.zeros_(model.head.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(seed + 1 if heads else 17)
    for _ in range(100):
        batch = train[torch.randint(len(train), (32,), generator=rng)]
        prediction, aux = model(batch[:, :lookback])
        loss = (prediction - batch[:, lookback:]).square().mean() + aux
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()

    def predict(x):
        return model(x)[0]

    return predict, params


def measure(
    series, cutoff, lookback, name, gate=None, router=None, *, seed=42, detailed=False
):
    samples = (series - series[:cutoff].mean()) / series[:cutoff].std()
    windows = samples.unfold(0, lookback + 8, 1)
    train = windows[: cutoff - lookback - 7]
    test = windows[cutoff : cutoff + 16000 - lookback - 7 : 32]
    predict, params = fit(train, lookback, name, gate, router, seed)

    def forecast_test():
        return torch.cat([predict(b[:, :lookback]) for b in test.split(32)])

    with torch.inference_mode():
        outputs = forecast_test()
        mae = (outputs - test[:, lookback:]).abs().mean(0)
        x = test[:32, :lookback].contiguous()
        for _ in range(5):
            predict(x)
        torch.cuda.synchronize()
        if detailed:
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(50):
            predict(x)
        torch.cuda.synchronize()
        latency = (time.perf_counter() - start) * 1000 / 50
        if detailed:
            peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
            error = None
            if name in HEADS and HEADS[name][0] < 4:
                with patch(
                    "foreblocks.nn.attention.execution.dispatch.grouped_matmul",
                    side_effect=repeated_kv,
                ) as reference:
                    repeated = forecast_test()
                assert reference.called
                torch.testing.assert_close(outputs, repeated, atol=1e-5, rtol=1e-5)
                error = (outputs - repeated).abs().max().item()
            return [
                cutoff,
                seed if name in HEADS else None,
                mae.mean().item(),
                (outputs - test[:, lookback:]).square().mean().item(),
                params,
                latency,
                peak,
                error,
            ]
    return [cutoff, lookback, router or gate or name, *mae.tolist(), latency]


def compare_heads(series, writer):
    """Hold depth, training budget and minibatches fixed across attention variants."""
    writer.writerow(
        [
            "model",
            "cutoff",
            "seed",
            "mae",
            "mse",
            "parameters",
            "batch_ms",
            "temporary_mib",
            "max_repeated_kv_error",
        ]
    )
    for cutoff in (48000, 64000, 80000, 96000):
        for name in ("persistence", "linear", *HEADS):
            seeds = (42, 43, 44) if name in HEADS else (42,)
            for seed in seeds:
                writer.writerow(
                    [name, *measure(series, cutoff, 64, name, seed=seed, detailed=True)]
                )
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-heads", action="store_true")
    args = parser.parse_args()
    raw = np.loadtxt(
        "datasets/Corona 50KV.csv",
        delimiter=",",
        usecols=1,
        max_rows=112000 if args.compare_heads else 100000,
    )
    series = torch.tensor(raw, device="cuda", dtype=torch.float32)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.compare_heads:
        compare_heads(series, writer)
        return
    writer.writerow(["cutoff", "lookback", "model", *range(1, 9), "batch_ms"])
    for cutoff in (48000, 64000, 80000):
        for lookback in (64, 256):
            for name in ("persistence", "linear", "none", "shared"):
                writer.writerow(measure(series, cutoff, lookback, name))
            for gate in ("per_head", "query_head"):
                writer.writerow(measure(series, cutoff, lookback, "shared", gate=gate))
            for router in ("linear", "token_conditioned_auxiliary"):
                row = measure(series, cutoff, lookback, "shared", router=router)
                row[2] = "moe_" + router
                writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
