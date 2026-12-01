"""Compare GDN and PGDN on the hourly ETTh1 oil-temperature target.

Usage: PYTHONPATH=src python benchmarks/attention/forecast_etth1.py ETTh1.csv
Dataset: https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from foreblocks.nn.attention.algorithms.linear.gated_delta import GatedDeltaNetBackend
from foreblocks.nn.attention.algorithms.linear.pgdn import (
    PreconditionedGatedDeltaNetBackend,
)

LOOKBACK, HORIZON = 96, 24
TRAIN_END, VALID_END, TEST_END = 8640, 11520, 14400
COLUMNS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")


class Forecaster(nn.Module):
    def __init__(self, backend):
        super().__init__()
        self.embed = nn.Linear(7, 32)
        self.head = nn.Linear(32, HORIZON)
        self.norm = nn.LayerNorm(32)
        self.block = backend(32, 4, dropout=0, chunk_size=32)

    def forward(self, x):
        h = self.embed(x)
        y, _ = self.block.forward_standalone(h)
        return x[:, -1, -1:] + self.head(self.norm(h[:, -1] + y[:, -1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.csv_path.read_bytes()).hexdigest()
    if digest != "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066":
        raise ValueError("Expected the original hourly ETTh1.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with args.csv_path.open() as f:
        data = torch.tensor(
            [[float(row[k]) for k in COLUMNS] for row in csv.DictReader(f)],
            device=device,
        )
    training = data[:TRAIN_END]
    scale = training.std(0, unbiased=False)
    z = (data - training.mean(0)) / scale
    x = z.unfold(0, LOOKBACK, 1).transpose(1, 2)
    y = z[LOOKBACK:, -1].unfold(0, HORIZON, 1)

    @torch.no_grad()
    def evaluate(model, start, end):
        errors = []
        for i in torch.arange(
            start - LOOKBACK, end - HORIZON - LOOKBACK + 1, device=device
        ).split(128):
            pred = x[i, -HORIZON:, -1] if model is None else model(x[i])
            errors.append(pred - y[i])
        error = torch.cat(errors)
        return {
            "mse": error.square().mean().item(),
            "mae_original_units": (error.abs().mean() * scale[-1]).item(),
        }

    results = []
    for seed in [17, 29, 43]:
        for backend in (GatedDeltaNetBackend, PreconditionedGatedDeltaNetBackend):
            torch.manual_seed(seed)
            model = Forecaster(backend).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            sampler = torch.Generator(device=device).manual_seed(seed)
            best = float("inf")
            for step in range(1, 301):
                i = torch.randint(
                    TRAIN_END - LOOKBACK - HORIZON + 1,
                    (32,),
                    device=device,
                    generator=sampler,
                )
                opt.zero_grad(set_to_none=True)
                (model(x[i]) - y[i]).square().mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % 100 == 0:
                    model.eval()
                    valid = evaluate(model, TRAIN_END, VALID_END)["mse"]
                    if valid < best:
                        best = valid
                        best_step = step
                        checkpoint = {
                            k: v.detach().clone() for k, v in model.state_dict().items()
                        }
                    model.train()
            model.load_state_dict(checkpoint)
            model.eval()
            results.append(
                {
                    "backend": backend.__name__,
                    "seed": seed,
                    "best_step": best_step,
                    "validation_mse": best,
                    **evaluate(model, VALID_END, TEST_END),
                }
            )
    print(
        json.dumps(
            {
                "dataset_sha256": digest,
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name()
                if device.type == "cuda"
                else "cpu",
                "daily_seasonal_naive": evaluate(None, VALID_END, TEST_END),
                "runs": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
