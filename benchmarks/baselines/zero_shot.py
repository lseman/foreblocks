"""Evaluate one local pretrained checkpoint on non-overlapping target windows."""

import argparse
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import torch
from etth1 import WINDOW, score, windows

from foreblocks.models.baselines.pretrained import load_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["chronos-2", "timesfm-2.5", "moirai-2"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[24, 96],
        choices=[24, 96, 192, 336, 720],
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    print("dataset,horizon,model,origins,seconds,mse,mae", flush=True)
    for horizon in args.horizons:
        with redirect_stdout(sys.stderr):
            predict = load_pretrained(args.name, args.checkpoint, WINDOW, horizon, 7)
        for path in args.csv:
            dataset, _, (x, y) = windows(path, horizon)
            start = perf_counter()
            mse, mae = score(predict, x[::horizon], y[::horizon])
            print(
                f"{dataset},{horizon},{args.name},{len(x[::horizon])},{perf_counter() - start:.3f},{mse:.6f},{mae:.6f}",
                flush=True,
            )
        del predict


if __name__ == "__main__":
    main()
