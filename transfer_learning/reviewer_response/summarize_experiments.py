"""Summarize completed experiments without selecting winners for new runs."""
from pathlib import Path
import json
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def paired_hierarchical_interval(delta, block, rng, replicates=1000):
    """Resample matched seeds and common time blocks; retain all lead hours."""
    seeds, n, _ = delta.shape
    draws = []
    for _ in range(replicates):
        selected = rng.integers(0, seeds, size=seeds)
        starts = rng.integers(0, n, size=(n+block-1)//block)
        idx = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        means = delta[selected][:, idx].mean((0, 1))
        draws.append(np.r_[means, means.mean()])
    return np.quantile(draws, [.025, .975], axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, default=ROOT/"transfer_pilot")
    parser.add_argument("--report-name", default="experiment_results.txt")
    args = parser.parse_args()
    base = pd.read_csv(ROOT/"baseline_run/metrics.csv")
    overall = base[base.horizon=="all"].pivot(index="series", columns="model", values="mse")
    lines = ["Experiment status — 5 December 2026", "", "All scores below are on saved arrays of unverified preprocessing/units.", "The new 64/16/20 index split has disjoint target timestamps. This does not", "establish that upstream preprocessing was causal or fitted on training data.", "", "COMPLETED BASELINES", f"Persistence and validation-selected direct ridge AR: {len(overall)} series.", f"AR lower test MSE on {int((overall.direct_ridge_ar < overall.persistence).sum())}/{len(overall)} series.", "20 AR configurations per series: lag 1/6/12/24/50 x ridge 0/0.001/0.1/10.", "Models fit only on training; validation selects lag/ridge; no refit on validation.", "Persistence and AR share test origins and horizon-1-through-5 targets.", "Paired circular-block intervals: 500 replicates, blocks 24/72/168 samples.", "Intervals are within-series exploratory estimates, not multiplicity adjusted.", "", overall.loc[["S.DO FACÃO", "A. VERMELHA", "B. BONITA", "CACONDE"]].to_string(), "", "COMPLETED GRAPH RANK SENSITIVITY", "45 saved-artifact configurations: 5 edge caps x 3 correlation thresholds x", "3 score modes. Source identity changes. This does not reconstruct graph fitting", "or resolve Granger multiplicity, stationarity or raw-data leakage.", ""]
    pilot = args.pilot_dir.resolve()
    manifest = json.loads((pilot/"manifest.json").read_text())
    if manifest["status"] != "complete":
        raise RuntimeError("Wait for transfer pilot completion before summarizing")
    m = pd.read_csv(pilot/"metrics.csv")
    agg = m.groupby(["target", "source", "selectors", "horizon"], dropna=False).agg(mse_mean=("mse", "mean"), mse_std=("mse", "std"), mae_mean=("mae", "mean"), seeds=("seed", "nunique"), target_seconds_mean=("training_seconds", "mean")).reset_index()
    agg.to_csv(pilot/"summary.csv", index=False)
    predictions = {}
    for path in sorted(pilot.glob("predictions_*.npz")):
        with np.load(path) as p:
            key = (str(p["target"]), str(p["source"]), int(p["seed"]))
            predictions[key] = {k: p[k].copy() for k in ("origins", "targets", "predictions")}
    rows = []
    rng = np.random.default_rng(20261205)
    for target in manifest["targets"]:
        sources = sorted(set(m.loc[m.target==target, "source"])-{"scratch"})
        for source in sources:
            losses = []
            for seed in manifest["seeds"]:
                a, b = predictions[(target, source, seed)], predictions[(target, "scratch", seed)]
                np.testing.assert_array_equal(a["origins"], b["origins"])
                np.testing.assert_array_equal(a["targets"], b["targets"])
                losses.append((a["predictions"]-a["targets"])**2-(b["predictions"]-b["targets"])**2)
            delta = np.stack(losses)
            means = np.r_[delta.mean((0, 1)), delta.mean()]
            for block in [24, 72, 168]:
                ci = paired_hierarchical_interval(delta, block, rng)
                for j, horizon in enumerate([1, 2, 3, 4, 5, "all"]):
                    rows.append(dict(target=target, source=source, comparison="transfer minus scratch", horizon=horizon, block_samples=block, delta_mse=float(means[j]), ci_low=float(ci[0,j]), ci_high=float(ci[1,j]), seeds=len(manifest["seeds"])))
    pd.DataFrame(rows).to_csv(pilot/"paired_intervals.csv", index=False)
    focus = agg[agg.horizon=="all"].pivot(index="target", columns="source", values="mse_mean")
    lines += ["COMPLETED CUDA SOURCE-COMPARISON PILOT", f"GPU: {manifest['gpu']}", f"Seeds: {manifest['seeds']}; source and target updates: {manifest['source_updates']}/{manifest['target_updates']}.", "Current Foreblocks reconstruction: d_model64, 1 encoder and 1 decoder layer,", "4 heads, ff256, patch5/stride5, RevIN and 4-scale spectral pyramid.", "This explicit pilot architecture is not a verified reproduction of Table 5.", "Fresh source checkpoint copy per target; no cascade; all layers fine-tuned.", "Lazy spectral weights materialized before optimizer construction and snapshots.", "Target updates, sampled minibatches and random seeds matched across sources.", "Source checkpoint: minimum validation MSE at 25-update checks; same rule for targets.", "One random source only: no estimate of expected random-source performance.", "Zero-lag correlation rules use training index range; artifact graph candidates", "have unknown original fitting interval. Calendar alignment is not verified.", "", "Mean test MSE (3 seeds):", focus.to_string(), "", "Per-horizon mean/std and target times: transfer_pilot/summary.csv.", "Paired transfer-minus-scratch intervals: transfer_pilot/paired_intervals.csv.", "Intervals resample matched seeds and common time blocks (1000 replicates).", "Only three seeds; intervals are exploratory, not adjusted for many comparisons.", "Source pretraining time is in learning_curves.csv and is additional to target time.", "Convergence curves include validation MSE and elapsed time every 25 updates.", "Do not claim compute savings without including/amortizing source pretraining.", "", "NEXT REQUIRED EXPERIMENTS", "Recover raw timestamped data and preprocessing producer before physical-unit", "or leakage-free graph claims. Confirm model configuration against the historical", "paper runs before a full-budget proposed/PatchTST comparison. Use validation", "curves to set a common, prespecified convergence budget; do not choose settings", "by pilot test performance. Expand random sources and seed count for definitive", "selection claims. Regenerate train-only graphs with explicit lag/screen/test", "separation and stationarity checks. Run target-history fractions for data efficiency."]
    lines = [line.replace("transfer_pilot/", str(pilot.relative_to(ROOT))+"/") for line in lines]
    (ROOT/args.report_name).write_text("\n".join(lines)+"\n")
    print(focus.to_string())
    print("Wrote experiment_results.txt, summary.csv and paired_intervals.csv")


if __name__ == "__main__":
    main()
