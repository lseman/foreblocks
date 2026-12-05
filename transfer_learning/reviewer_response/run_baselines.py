"""Reproducible baseline experiments on saved arrays; no physical-unit claims.

Run: OPENBLAS_NUM_THREADS=1 python3 reviewer_response/run_baselines.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOOKBACK, HORIZON = 50, 5


def split_windows(y):
    """Origin is the first target index; split complete target intervals."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Expected finite 1D saved series")
    train_end, val_end = int(len(y) * .64), int(len(y) * .80)
    windows = np.lib.stride_tricks.sliding_window_view(y, LOOKBACK + HORIZON)
    origins = np.arange(LOOKBACK, len(y) - HORIZON + 1)
    masks = {"train": origins + HORIZON <= train_end,
             "validation": (origins >= train_end) & (origins + HORIZON <= val_end),
             "test": origins >= val_end}
    result = {k: (windows[m, :LOOKBACK].copy(), windows[m, LOOKBACK:].copy(), origins[m]) for k, m in masks.items()}
    if any(not len(v[0]) for v in result.values()):
        raise ValueError("Empty partition")
    assert result["train"][2][-1] + HORIZON <= result["validation"][2][0]
    assert result["validation"][2][-1] + HORIZON <= result["test"][2][0]
    return result, train_end, val_end


def fit_ar(x, y, lag, ridge):
    x = x[:, -lag:]
    mean, scale = x.mean(0), x.std(0)
    scale = np.maximum(scale, 1e-8)
    z = (x - mean) / scale
    center = y.mean(0)
    gram = z.T @ z / len(z) + ridge * np.eye(lag)
    coef = np.linalg.lstsq(gram, z.T @ (y - center) / len(z), rcond=None)[0]
    return mean, scale, center, coef


def predict_ar(state, x):
    mean, scale, center, coef = state
    return ((x[:, -len(mean):] - mean) / scale) @ coef + center


def block_interval(differences, block, replicates, rng):
    """Paired circular moving-block bootstrap over common forecast origins.

    Retains all horizons jointly. Columns contain one loss difference per lead.
    Returns intervals for each lead followed by the equally weighted aggregate.
    """
    n = len(differences)
    block = min(block, n)
    draws = []
    for _ in range(replicates):
        starts = rng.integers(0, n, size=(n + block - 1) // block)
        idx = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        draw = differences[idx].mean(0)
        draws.append(np.r_[draw, draw.mean()])
    return np.quantile(draws, [.025, .975], axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", nargs="*", help="Default: every saved series")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--output", type=Path, default=ROOT / "reviewer_response/baseline_run")
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap replicates")
    args.output.mkdir(parents=True, exist_ok=False)
    path = ROOT / "time_series_dict.pkl"
    data = pickle.loads(path.read_bytes())
    names = args.series or sorted(data)
    metrics, comparisons, splits, tuning = [], [], [], []
    manifest = {"status": "running", "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "series": names, "lookback": LOOKBACK, "horizon": HORIZON,
                "fractions": [.64, .16, .20], "scale": "saved_array_unverified",
                "limitations": ["Unknown upstream preprocessing and graph fitting intervals", "No timestamps or raw metre-scale observations", "Index boundaries do not establish calendar alignment across reservoirs", "Baseline results do not reproduce historical paper runs"],
                "ar_lags": [1, 6, 12, 24, 50], "ridge_grid": [0., .001, .1, 10.],
                "selection": "minimum validation MSE, train-only fit; no refit on validation",
                "bootstrap_replicates": args.bootstrap, "bootstrap_seed": 20261205,
                "block_lengths": [24, 72, 168], "bootstrap_unit": "forecast origin, horizons paired",
                "uncertainty": "Within-series intervals; no multiple-comparison correction; block lengths are sample counts, not verified hours",
                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rng = np.random.default_rng(20261205)
    for number, name in enumerate(names):
        partitions, train_end, val_end = split_windows(data[name])
        for part, (x, y, origins) in partitions.items():
            splits.append(dict(series=name, partition=part, observations=len(data[name]), train_end_exclusive=train_end, validation_end_exclusive=val_end, windows=len(x), first_origin=int(origins[0]), last_target=int(origins[-1]+HORIZON-1)))
        tx, ty, _ = partitions["train"]
        vx, vy, _ = partitions["validation"]
        started = time.perf_counter()
        candidates = []
        for lag in manifest["ar_lags"]:
            for ridge in manifest["ridge_grid"]:
                state = fit_ar(tx, ty, lag, ridge)
                mse = float(np.mean((predict_ar(state, vx) - vy)**2))
                candidates.append((mse, lag, ridge, state))
                tuning.append(dict(series=name, lag=lag, ridge=ridge, validation_mse=mse))
        best, lag, ridge, state = min(candidates, key=lambda c: c[:3])
        fit_seconds = time.perf_counter() - started
        x, y, origins = partitions["test"]
        predictions = {"persistence": np.repeat(x[:, -1:], HORIZON, axis=1), "direct_ridge_ar": predict_ar(state, x)}
        for model, pred in predictions.items():
            error = pred - y
            for h in list(range(HORIZON)) + [None]:
                e = error if h is None else error[:, h]
                metrics.append(dict(series=name, model=model, horizon="all" if h is None else h+1, mse=float(np.mean(e**2)), rmse=float(np.sqrt(np.mean(e**2))), mae=float(np.mean(abs(e))), origins=len(y), selected_lag=lag if model=="direct_ridge_ar" else None, selected_ridge=ridge if model=="direct_ridge_ar" else None, tuning_seconds=fit_seconds if model=="direct_ridge_ar" else 0))
        delta = (predictions["direct_ridge_ar"] - y)**2 - (predictions["persistence"] - y)**2
        point = np.r_[delta.mean(0), delta.mean()]
        for block in manifest["block_lengths"]:
            ci = block_interval(delta, block, args.bootstrap, rng)
            for j, h in enumerate([1, 2, 3, 4, 5, "all"]):
                comparisons.append(dict(series=name, comparison="direct_ridge_ar minus persistence", horizon=h, block_samples=block, delta_mse=point[j], ci_low=ci[0,j], ci_high=ci[1,j]))
        np.savez_compressed(args.output / f"predictions_{number:03d}.npz", series=name, origins=origins, targets=y, persistence=predictions["persistence"], direct_ridge_ar=predictions["direct_ridge_ar"], ar_mean=state[0], ar_scale=state[1], ar_center=state[2], ar_coef=state[3])
        print(f"{number+1}/{len(names)} {name}: persistence={np.mean((predictions['persistence']-y)**2):.6g}, AR={np.mean((predictions['direct_ridge_ar']-y)**2):.6g} lag={lag}", flush=True)
    for filename, rows in [("metrics.csv", metrics), ("paired_intervals.csv", comparisons), ("splits.csv", splits), ("validation_search.csv", tuning)]:
        pd.DataFrame(rows).to_csv(args.output / filename, index=False)
    manifest["status"] = "complete"
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
