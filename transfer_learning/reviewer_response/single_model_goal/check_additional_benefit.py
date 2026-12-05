"""Diagnose incremental MSConv benefit from frozen paired predictions.

No training, checkpoint changes, model selection, or manuscript edits.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "anchor_run1"
OUT = HERE / "additional_benefit"


def main():
    OUT.mkdir(exist_ok=True)
    paired = pd.read_csv(SOURCE / "combined_paired.csv")
    errors = {key: [] for key in ("anchor_msconv", "anchor_no_msconv")}
    reference_targets = None
    for row in paired.itertuples():
        for key in errors:
            with np.load(SOURCE / f"{row.phase}_{key}_{row.seed}.npz") as saved:
                targets = saved["targets"][4:, :, 0].astype(np.float64)
                prediction = saved["predictions"][4:, :, 0].astype(np.float64)
            if reference_targets is None:
                reference_targets = targets
            np.testing.assert_array_equal(targets, reference_targets)
            error = prediction - targets
            np.testing.assert_allclose(np.mean(error**2), getattr(row, key), rtol=1e-5)
            errors[key].append(error)
    errors = {key: np.stack(value) for key, value in errors.items()}
    full, control = errors["anchor_msconv"], errors["anchor_no_msconv"]
    delta = full**2 - control**2
    paired["delta_mse"] = delta.mean((1, 2))
    paired["msconv_wins"] = paired.delta_mse < 0
    paired.to_csv(OUT / "paired_seeds.csv", index=False)
    horizons = pd.DataFrame({
        "lead_hours": np.arange(1, 6),
        "msconv_mse": (full**2).mean((0, 1)),
        "no_msconv_mse": (control**2).mean((0, 1)),
        "delta_mse": delta.mean((0, 1)),
        "relative_mse_reduction_pct": 100 * (1-(full**2).mean((0, 1))/(control**2).mean((0, 1))),
        "msconv_mae": np.abs(full).mean((0, 1)),
        "no_msconv_mae": np.abs(control).mean((0, 1)),
    })
    intervals = pd.read_csv(SOURCE / "paired_intervals.csv")
    intervals = intervals[intervals.comparison == "anchor_msconv minus anchor_no_msconv"]
    intervals.to_csv(OUT / "paired_block_intervals.csv", index=False)
    ci = intervals[(intervals.block_samples == 72) & (intervals.horizon != "all")].copy()
    ci["lead_hours"] = ci.horizon.astype(int)
    horizons = horizons.merge(ci[["lead_hours", "ci_low", "ci_high"]], on="lead_hours")
    np.testing.assert_allclose(horizons.delta_mse, ci.delta_mse, rtol=1e-5)
    horizons.to_csv(OUT / "per_lead.csv", index=False)
    segments = []
    for i, indices in enumerate(np.array_split(np.arange(full.shape[1]), 4), 1):
        a, b = np.mean(full[:, indices]**2), np.mean(control[:, indices]**2)
        segments.append(dict(quarter=i, origins=len(indices),
                             first_scored_origin=int(indices[0]),
                             last_scored_origin=int(indices[-1]),
                             msconv_mse=float(a), no_msconv_mse=float(b),
                             relative_mse_reduction_pct=float(100*(1-a/b))))
    pd.DataFrame(segments).to_csv(OUT / "chronological_quarters.csv", index=False)
    seed_delta = paired.delta_mse.to_numpy()
    # A seed-level diagnostic conditional on this fixed, adaptively inspected interval.
    signs = np.array(list(itertools.product((-1, 1), repeat=len(seed_delta))))
    permuted = signs @ seed_delta / len(seed_delta)
    p = np.mean(np.abs(permuted) >= abs(seed_delta.mean())-1e-15)
    phase_results = {}
    for phase, rows in paired.groupby("phase"):
        phase_results[phase] = dict(
            msconv_mse=float(rows.anchor_msconv.mean()),
            no_msconv_mse=float(rows.anchor_no_msconv.mean()),
            relative_mse_reduction_pct=float(100*(1-rows.anchor_msconv.mean()/rows.anchor_no_msconv.mean())),
            paired_wins=int(rows.msconv_wins.sum()), runs=len(rows))
    summary = dict(
        msconv_mse=float(np.mean(full**2)), no_msconv_mse=float(np.mean(control**2)),
        delta_mse=float(delta.mean()),
        relative_mse_reduction_pct=float(100*(1-np.mean(full**2)/np.mean(control**2))),
        msconv_mae=float(np.mean(np.abs(full))),
        no_msconv_mae=float(np.mean(np.abs(control))),
        paired_wins=int(paired.msconv_wins.sum()), runs=len(paired),
        phases=phase_results, seed_sign_flip_two_sided_p=float(p),
        all_block_lengths_include_zero=bool(((intervals[intervals.horizon == "all"].ci_low < 0)
                                           & (intervals[intervals.horizon == "all"].ci_high > 0)).all()),
        limitation="Conditional development diagnostics on repeatedly inspected validation-selected checkpoints; no untouched test or adaptive-search correction",
        conclusion="Small observed mean MSE reduction; incremental MSConv benefit is not established as reliable",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    ax = axes[0]
    for phase, color in [("confirmation", "#2468A0"), ("audit", "#B95B19")]:
        rows = paired[paired.phase == phase]
        ax.scatter(rows.index+1, rows.delta_mse*1000, c=color, label=phase.capitalize())
    ax.axhline(0, color="#555555", lw=1)
    ax.axhline(delta.mean()*1000, color="#237C67", ls="--", lw=1, label="Ten-seed mean")
    ax.set(xlabel="Paired seed index", ylabel="MSE difference × 1,000", title="(a) MSConv − no MSConv")
    ax.set_xticks(np.arange(1, 11))
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.errorbar(horizons.lead_hours, horizons.delta_mse*1000,
                yerr=np.array([horizons.delta_mse-horizons.ci_low,
                               horizons.ci_high-horizons.delta_mse])*1000,
                fmt="o", color="#2468A0", capsize=4)
    ax.axhline(0, color="#555555", lw=1)
    ax.set(xlabel="Forecast lead (hours)", title="(b) Paired 95% block-bootstrap intervals")
    ax.set_xticks(np.arange(1, 6))
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(OUT / "incremental_msconv.pdf")
    fig.savefig(OUT / "incremental_msconv.png", dpi=160)
    plt.close(fig)
    (OUT / "README.txt").write_text(
        "Incremental MSConv diagnostic; lower difference favors MSConv.\n"
        "Both arms retain RevIN and last-level centering/restoration.\n"
        "Ten paired seeds, 20 epochs, same 1,388 validation origins, best-validation checkpoints.\n"
        "Scores average losses of separately scored models, never averaged predictions.\n"
        "Intervals reuse the recorded 2,000-replicate paired-seed/circular-origin-block bootstrap.\n"
        "The plotted intervals use 72-origin blocks; lengths 24 and 168 are also retained.\n"
        "Per-lead and chronological-quarter analyses are exploratory; quarters share boundary target timestamps.\n"
        "Seed sign flips are a conditional diagnostic, not a correction for adaptive validation use.\n"
        "Generation source: ../check_additional_benefit.py; input: ../anchor_run1/.\n")
    print(json.dumps(summary, indent=2))
    print(horizons.to_string(index=False))
    print(pd.DataFrame(segments).to_string(index=False))


if __name__ == "__main__":
    main()
