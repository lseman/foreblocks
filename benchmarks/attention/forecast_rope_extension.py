"""Evaluate frozen ETTh1 Transformer forecasts with longer histories and scaled RoPE.

Run with PYTHONPATH=src python benchmarks/attention/forecast_rope_extension.py ETTh1.csv.
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch
from forecast_etth1 import COLUMNS, HORIZON, LOOKBACK, TEST_END, TRAIN_END, VALID_END
from torch import nn

from foreblocks.nn.transformer.encoder import TransformerEncoder


class ForecastEncoder(nn.Module):
    def __init__(self, method="none", factor=1, attention="standard"):
        super().__init__()
        with redirect_stdout(sys.stderr):
            self.encoder = TransformerEncoder(
                input_size=len(COLUMNS),
                d_model=32,
                n_heads=4,
                ff_dim=64,
                num_layers=1,
                patching="none",
                attention=attention,
                position="rope",
                dropout=0,
                rope_scaling=method,
                rope_scaling_factor=factor,
                rope_original_context_length=LOOKBACK,
            )
        self.head = nn.Linear(32, HORIZON)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        hidden = self.encoder(x).last_hidden_state
        return x[:, -HORIZON:, -1] + self.head(hidden[:, -1])


@torch.inference_mode()
def median_latency_ms(model, x):
    for _ in range(10):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    samples = []
    for _ in range(50):
        start = time.perf_counter()
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--attention", choices=["standard", "gdn2"], default="standard")
    args = parser.parse_args()
    digest = hashlib.sha256(args.csv_path.read_bytes()).hexdigest()
    if digest != "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066":
        raise ValueError("Expected the original hourly ETTh1.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with args.csv_path.open() as stream:
        data = torch.tensor(
            [[float(row[k]) for k in COLUMNS] for row in csv.DictReader(stream)],
            device=device,
        )
    train = data[:TRAIN_END]
    scale = train.std(0, unbiased=False)
    data = (data - train.mean(0)) / scale
    targets = data[:, -1].unfold(0, HORIZON, 1)

    def batch(origins, length):
        history = data.unfold(0, length, 1).transpose(1, 2)
        return history[origins - length], targets[origins]

    @torch.no_grad()
    def evaluate(model, start, end, length):
        errors = []
        for origins in torch.arange(start, end - HORIZON + 1, device=device).split(64):
            x, y = batch(origins, length)
            predicted = x[:, -HORIZON:, -1] if model is None else model(x)
            errors.append(predicted - y)
        errors = torch.cat(errors)
        return dict(
            mse=errors.square().mean().item(),
            mae_original_units=(errors.abs().mean() * scale[-1]).item(),
        )

    results = []
    for seed in [17, 29, 43]:
        torch.manual_seed(seed)
        model = ForecastEncoder(attention=args.attention).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        sampler = torch.Generator(device=device).manual_seed(seed)
        best = float("inf")
        for step in range(1, 301):
            origins = torch.randint(
                LOOKBACK,
                TRAIN_END - HORIZON + 1,
                (32,),
                device=device,
                generator=sampler,
            )
            x, y = batch(origins, LOOKBACK)
            optimizer.zero_grad(set_to_none=True)
            (model(x) - y).square().mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            if step % 100 == 0:
                model.eval()
                valid = evaluate(model, TRAIN_END, VALID_END, LOOKBACK)["mse"]
                if valid < best:
                    best, best_step = valid, step
                    checkpoint = {
                        k: v.detach().clone() for k, v in model.state_dict().items()
                    }
                model.train()
        for length, method in [
            (LOOKBACK, "none"),
            *((LOOKBACK * 2, m) for m in ("none", "linear", "ntk", "yarn")),
        ]:
            frozen = (
                ForecastEncoder(method, length // LOOKBACK, attention=args.attention)
                .to(device)
                .eval()
            )
            frozen.load_state_dict(checkpoint)
            results.append(
                dict(
                    seed=seed,
                    best_step=best_step,
                    validation_mse=best,
                    length=length,
                    method=method,
                    batch32_latency_ms=median_latency_ms(
                        frozen,
                        batch(
                            torch.arange(VALID_END, VALID_END + 32, device=device),
                            length,
                        )[0],
                    ),
                    **evaluate(frozen, VALID_END, TEST_END, length),
                )
            )
    print(
        json.dumps(
            dict(
                dataset_sha256=digest,
                torch=torch.__version__,
                device=torch.cuda.get_device_name() if device == "cuda" else device,
                attention=args.attention,
                parameters=sum(p.numel() for p in model.parameters()),
                train_history=LOOKBACK,
                horizon=HORIZON,
                daily_seasonal_naive=evaluate(None, VALID_END, TEST_END, LOOKBACK),
                runs=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
