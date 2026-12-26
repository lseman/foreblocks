"""Fixed-budget multivariate ETTh1 and ETTh2 comparison. See README.md for scope."""

import argparse
import hashlib
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import mse_loss

from foreblocks.models.baselines import (
    ETS,
    NBEATS,
    SOFTS,
    DLinear,
    ITransformer,
    ModernTCN,
    NHiTS,
    PatchTST,
    SeasonalNaive,
    SegRNN,
    TiDE,
    TimeMixer,
    TimeXer,
    TSMixer,
    paper,
)

WINDOW = 96
TRAIN_END = 12 * 30 * 24
TEST_START = TRAIN_END + 4 * 30 * 24
TEST_END = TEST_START + 4 * 30 * 24
DIGEST = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"


DATASETS = {
    DIGEST: "ETTh1",
    "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b": "ETTh2",
}


def windows(path, horizon=WINDOW):
    dataset = DATASETS.get(hashlib.sha256(path.read_bytes()).hexdigest())
    if dataset is None:
        raise ValueError("Expected the original ETTh1.csv or ETTh2.csv from ETDataset")
    values = torch.tensor(
        np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8)),
        dtype=torch.float32,
    )
    train = values[:TRAIN_END]
    scaled = (values - train.mean(0)) / train.std(0, correction=0)

    def split(x):
        return (
            x.unfold(0, WINDOW + horizon, 1)
            .transpose(1, 2)
            .split([WINDOW, horizon], dim=1)
        )

    return (
        dataset,
        split(scaled[:TRAIN_END]),
        split(scaled[TEST_START - WINDOW : TEST_END]),
    )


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
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include additional models and configuration metadata",
    )
    parser.add_argument(
        "--horizon", type=int, default=96, choices=[24, 96, 192, 336, 720]
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument(
        "--tslib",
        nargs="+",
        help="Run only these upstream model names from a trusted Time-Series-Library on PYTHONPATH",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Compare normalized variants and SegRNN with the extended runs",
    )
    paper_models = {
        cls.__name__: cls
        for cls in (
            paper.Autoformer,
            paper.FEDformer,
            paper.TemporalFusionTransformer,
            paper.NonStationaryTransformer,
            paper.TimeXer,
            paper.CrossFormer,
            paper.Informer,
            paper.ETSformer,
            paper.PatchTST,
            paper.ITransformer,
            paper.TiDE,
            paper.TimeMixer,
            paper.TimesNet,
        )
    }
    parser.add_argument(
        "--paper",
        nargs="+",
        choices=paper_models,
        help="Run built-in paper architectures with THUML dimensions",
    )
    args = parser.parse_args()
    if sum(map(bool, (args.audit, args.tslib, args.paper))) > 1:
        parser.error("Choose one of --paper, --audit and --tslib")
    if args.audit or args.paper or args.tslib:
        args.extended = True
    if min(args.steps, args.seeds) < 1:
        parser.error("steps and seeds must be positive")
    horizon = args.horizon
    torch.set_num_threads(1)
    dataset, (x, y), test = windows(args.csv, horizon)
    if not args.extended and (
        dataset != "ETTh1" or horizon != 96 or args.steps != 300 or args.seeds != 3
    ):
        parser.error("Use --extended to label non-pilot runs")
    attention = dict(
        pred_len=horizon,
        in_channels=7,
        out_channels=7,
        d_model=32,
        n_heads=4,
        n_layers=1,
        dim_feedforward=64,
    )
    models = {
        "DLinear": lambda: DLinear(pred_len=horizon, in_channels=7, out_channels=7),
        "NHiTS": lambda: NHiTS(pred_len=horizon, input_size=WINDOW, mlp_units=[64, 64]),
        "NBEATS": lambda: ChannelNBEATS(
            input_size=WINDOW, horizon=horizon, hidden_size=64, n_blocks=3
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
    if args.extended:
        models["TimeMixer"] = lambda: TimeMixer(
            pred_len=horizon, in_channels=7, out_channels=7, d_model=32
        )
        models["TimeXer"] = lambda: TimeXer(**attention)
        models.update(PatchNorm=lambda: PatchTST(**attention, instance_norm_time=True))
        models["PatchFlat"] = lambda: PatchTST(
            **attention, input_len=WINDOW, output_mode="flatten"
        )
        models["PatchFlatNorm"] = lambda: PatchTST(
            **attention,
            input_len=WINDOW,
            output_mode="flatten",
            instance_norm_time=True,
        )
        for cls in (TSMixer, TiDE, SOFTS, ModernTCN):
            models[cls.__name__] = lambda cls=cls: cls(WINDOW, horizon, 7)
    if args.audit:
        models = {
            "TimeMixerNorm": lambda: TimeMixer(
                pred_len=horizon,
                in_channels=7,
                out_channels=7,
                d_model=32,
                instance_norm_time=True,
            ),
            "TimeXerNorm": lambda: TimeXer(**attention, instance_norm_time=True),
            "SegRNN": lambda: SegRNN(WINDOW, horizon, 7, hidden=32, dropout=0.0),
        }
    if args.paper:
        cfg = paper.ForecastConfig(
            WINDOW,
            horizon,
            7,
            d_model=32,
            d_ff=64,
            e_layers=1,
            d_layers=1,
            dropout=0.0,
            distil=False,
        )
        models = {
            f"Paper-{name}": lambda name=name: paper_models[name](cfg)
            for name in args.paper
        }
    if args.tslib:
        from tslib import Reference

        models = {
            f"THUML-{name}": lambda name=name: Reference(name, horizon)
            for name in args.tslib
        }
    metadata = "dataset,horizon,steps,seconds," if args.extended else ""
    print(metadata + "model,seed,mse,mae", flush=True)

    def report(name, seed, fn, start):
        mse, mae = score(fn, *test)
        steps = 0 if seed == "-" else args.steps
        prefix = (
            f"{dataset},{horizon},{steps},{perf_counter() - start:.3f},"
            if args.extended
            else ""
        )
        print(f"{prefix}{name},{seed},{mse:.6f},{mae:.6f}", flush=True)

    report("Last", "-", SeasonalNaive(horizon), perf_counter())
    report("Daily", "-", SeasonalNaive(horizon, 24), perf_counter())
    if args.extended:
        report("ETS", "-", ETS(horizon), perf_counter())
    for name, factory in models.items():
        for seed in range(args.seeds):
            start = perf_counter()
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            batches = torch.randint(
                len(x), (args.steps, 32), generator=torch.Generator().manual_seed(seed)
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
            report(name, seed, model.eval(), start)


if __name__ == "__main__":
    main()
