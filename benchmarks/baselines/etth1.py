"""Small fixed-budget multivariate ETTh1 comparison. See README.md for scope."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

from foreblocks.models.baselines import NBEATS, DLinear, ITransformer, NHiTS, PatchTST

WINDOW = 96
TRAIN_END = 12 * 30 * 24
TEST_START = TRAIN_END + 4 * 30 * 24
TEST_END = TEST_START + 4 * 30 * 24
DIGEST = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


def windows(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original ETTh1.csv from ETDataset")
    values = torch.tensor(
        np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8)),
        dtype=torch.float32,
    )
    train = values[:TRAIN_END]
    scaled = (values - train.mean(0)) / train.std(0, correction=0)

    def split(x):
        return x.unfold(0, 2 * WINDOW, 1).transpose(1, 2).chunk(2, dim=1)

    return split(scaled[:TRAIN_END]), split(scaled[TEST_START - WINDOW : TEST_END])


@torch.no_grad()
def score(predict, x, y):
    pred = torch.cat([predict(batch) for batch in x.split(64)])
    if pred.shape != y.shape or not pred.isfinite().all():
        raise ValueError(f"Invalid forecast {pred.shape}, expected {y.shape}")
    return torch.stack([mse_loss(pred, y), (pred - y).abs().mean()])


class ChannelNBEATS(NBEATS):
    """Share one univariate model across channels, as in Foreblocks NHiTS."""

    def forward(self, x):
        b, _, c = x.shape
        flat = x.transpose(1, 2).reshape(b * c, -1)
        return super().forward(flat).reshape(b, c, -1).transpose(1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    (x, y), test = windows(args.csv)
    attention = dict(
        pred_len=WINDOW,
        in_channels=7,
        out_channels=7,
        d_model=32,
        n_heads=4,
        n_layers=1,
        dim_feedforward=64,
    )
    models = {
        "DLinear": lambda: DLinear(pred_len=WINDOW, in_channels=7, out_channels=7),
        "NHiTS": lambda: NHiTS(pred_len=WINDOW, input_size=WINDOW, mlp_units=[64, 64]),
        "NBEATS": lambda: ChannelNBEATS(
            input_size=WINDOW, horizon=WINDOW, hidden_size=64, n_blocks=3
        ),
        "PatchTST": lambda: PatchTST(**attention),
        "ITransformer": lambda: ITransformer(input_len=WINDOW, **attention),
        "PerVariable": lambda: ITransformer(
            input_len=WINDOW, output_mode="per_variable", **attention
        ),
        "PerVariableNorm": lambda: ITransformer(
            input_len=WINDOW,
            output_mode="per_variable",
            instance_norm_time=True,
            **attention,
        ),
    }
    print("model,seed,mse,mae", flush=True)

    def report(name, seed, fn):
        mse, mae = score(fn, *test)
        print(f"{name},{seed},{mse:.6f},{mae:.6f}", flush=True)

    report("Last", "-", lambda z: z[:, -1:].expand_as(z))
    report("Daily", "-", lambda z: z[:, -24:].repeat(1, 4, 1))
    for name, factory in models.items():
        for seed in range(3):
            torch.manual_seed(seed)
            batches = torch.randint(
                len(x), (300, 32), generator=torch.Generator().manual_seed(seed)
            )
            model = factory()
            model(x[:2])
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            for idx in batches:
                optimizer.zero_grad(set_to_none=True)
                pred = model(x[idx])
                if pred.shape != y[idx].shape:
                    raise ValueError(f"{name} returned {pred.shape}")
                mse_loss(pred, y[idx]).backward()
                optimizer.step()
            report(name, seed, model.eval())


if __name__ == "__main__":
    main()
