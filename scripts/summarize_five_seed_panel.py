#!/usr/bin/env python3
"""Compare five full searches per setting without selecting by external loss.

Hydro H5/H10 use the focused period and original fixed blend weights. Other
settings use the earlier external period and the original gate applied to
each single network. These per-network combinations are retrospective
sensitivity diagnostics, not the original two-member primary ensemble.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import forecast_metrics
from select_causal_anchor_gate import causal_gate, baseline_paths, load_ensemble


ROOT = Path("estudo_rebeca/reviewer_five_seed_panel")
SEEDS = (11, 23, 37, 53, 71)
CELLS = [(source, horizon) for source in ("hydro", "solar") for horizon in (5, 10, 15)]
BASE = Path("estudo_rebeca")


def prediction_path(source, horizon, seed):
    focused = source == "hydro" and horizon in (5, 10)
    if focused:
        parent = (BASE / "reviewer_focused_hydro_confirmation/dtarts" if seed in (11, 23)
                  else BASE / f"reviewer_hydro_h{horizon}_seed_sensitivity/dtarts")
        rank = 1
    else:
        parent = (BASE / "reviewer_new_period_dtarts" if seed in (11, 23)
                  else ROOT / "dtarts" / f"{source}_h{horizon}")
        rank = 5
    return parent / "runs" / f"{source}_r{rank}_h{horizon}_raw_s{seed}" / "predictions.npz"


def load_single(path, origin_min):
    with np.load(path) as z:
        keep = z["origins"] >= origin_min
        return {name: z[name][keep] for name in ("actual", "predicted", "origins", "target_indices")}


def assert_aligned(reference, member):
    for field in ("actual", "origins", "target_indices"):
        if not np.array_equal(reference[field], member[field]):
            raise ValueError(f"unaligned five-seed predictions: {field}")


def collect():
    protocol = json.loads((BASE / "reviewer_causal_gate_development/frozen_protocol.json").read_text())
    focused_metrics = pd.read_csv(BASE / "reviewer_focused_hydro_confirmation/evaluation/metrics.csv")
    rows = []
    for source, horizon in CELLS:
        focused = source == "hydro" and horizon in (5, 10)
        origin_min = 0 if focused else 8016
        baseline_root = BASE / ("reviewer_focused_hydro_confirmation/baselines" if focused
                                else "reviewer_new_period_baselines")
        members = [load_single(prediction_path(source, horizon, seed), origin_min) for seed in SEEDS]
        reference = members[0]
        for member in members[1:]:
            assert_aligned(reference, member)
        actual, origins, indices = reference["actual"], reference["origins"], reference["target_indices"]
        baselines = {}
        for model in ("persistence", "seasonal_naive", "ridge", "mlp", "tcn"):
            if focused:
                labels = (11, 23) if model in ("mlp", "tcn") else ("det",)
                paths = [baseline_root / "predictions" / f"hydro_r1_h{horizon}_raw_{model}_s{s}.npz" for s in labels]
            else:
                paths = baseline_paths(baseline_root, source, horizon, model)
            b_actual, b_prediction, b_origins, b_indices = load_ensemble(paths)
            keep = b_origins >= origin_min
            b_member = {"actual": b_actual[keep], "origins": b_origins[keep], "target_indices": b_indices[keep]}
            assert_aligned(reference, b_member)
            baselines[model] = b_prediction[keep]
        baseline_maes = {name: forecast_metrics(actual, values)["mae"] for name, values in baselines.items()}
        best_name = min(baseline_maes, key=lambda name: (baseline_maes[name], name))
        best_mae = baseline_maes[best_name]
        if focused:
            f = focused_metrics.loc[focused_metrics.horizon == horizon].iloc[0]
            anchor_name, weight = str(f.anchor_model), float(f.dtarts_weight)
        else:
            anchor_name = protocol["anchors"][f"{source}_h{horizon}_raw"]
        anchor = baselines[anchor_name]
        for seed, member in zip(SEEDS, members):
            run = prediction_path(source, horizon, seed).parent
            result = json.loads((run / "result.json").read_text())
            learned = member["predicted"]
            finite = bool(np.isfinite(learned).all())
            row = {
                "source": source, "horizon": horizon, "seed": seed,
                "period": "focused_later_period" if focused else "initial_external_period",
                "n_origins": len(origins), "best_baseline": best_name,
                "best_baseline_mae": best_mae, "anchor": anchor_name,
                "validation_loss": float(result["metrics"]["final_validation_loss"]),
                "finite_predictions": finite,
                "learned_mae": None, "learned_rmse": None, "learned_skill_pct": None,
                "combined_mae": None, "combined_rmse": None, "combined_skill_pct": None,
                "mean_learned_weight": None,
            }
            if finite:
                if focused:
                    combined = anchor + weight * (learned - anchor)
                    weights = np.full(len(actual), weight)
                else:
                    gate = protocol["gate"]
                    combined, weights = causal_gate(actual, learned, anchor, origins, indices,
                        window=gate["window"], cap=gate["cap"], minimum_feedback=gate["minimum_feedback"])
                lm, cm = forecast_metrics(actual, learned), forecast_metrics(actual, combined)
                row.update({
                    "learned_mae": lm["mae"], "learned_rmse": lm["rmse"],
                    "learned_skill_pct": 100 * (1 - lm["mae"] / best_mae),
                    "combined_mae": cm["mae"], "combined_rmse": cm["rmse"],
                    "combined_skill_pct": 100 * (1 - cm["mae"] / best_mae),
                    "mean_learned_weight": float(weights.mean()),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def plot_panel(frame, destination, *, standalone_only=False):
    colors = ["#3C64A5", "#2A8175", "#B27B35", "#8A6BAD", "#6B7888"]
    metrics = ("learned_skill_pct",) if standalone_only else ("learned_skill_pct", "combined_skill_pct")
    fig, axes = plt.subplots(len(metrics), 2, squeeze=False,
        figsize=(6.8, 3.4 if standalone_only else 6.0),
        gridspec_kw={"hspace": 0.48, "wspace": 0.38})
    for column, source in enumerate(("hydro", "solar")):
        for r, metric in enumerate(metrics):
            ax = axes[r, column]
            groups = [frame[(frame.source == source) & (frame.horizon == h)].set_index("seed").reindex(SEEDS) for h in (5, 10, 15)]
            finite_groups = [g[metric].dropna().to_numpy() for g in groups]
            if any(len(g) == 0 for g in finite_groups):
                raise ValueError("cannot draw a box plot for an entirely failed setting")
            ax.boxplot(finite_groups, positions=(1, 2, 3), widths=0.45, patch_artist=True,
                showfliers=False, medianprops={"color": "#202936", "linewidth": 1.2},
                boxprops={"facecolor": "#EDF2FA", "edgecolor": "#A1ACB9"},
                whiskerprops={"color": "#A1ACB9"}, capprops={"color": "#A1ACB9"})
            for x, group in enumerate(groups, 1):
                for i, seed in enumerate(SEEDS):
                    y = group.loc[seed, metric]
                    if pd.notna(y):
                        ax.scatter(x + (i - 2) * 0.065, y, s=23, color=colors[i], edgecolor="white", linewidth=0.4, zorder=3)
            ax.axhline(0, color="#B27B35", linestyle="--", linewidth=0.85, zorder=0)
            ax.set_xticks((1, 2, 3), [
                f"{h} h\n{len(values)}/5 finite"
                for h, values in zip((5, 10, 15), finite_groups)
            ])
            ax.set_xlim(0.55, 3.45)
            label = "Hydropower" if source == "hydro" else "Solar"
            letter = "abcd"[r * 2 + column]
            ax.set_title(f"({letter}) {label}: " + ("learned networks" if r == 0 else "per-seed combinations"), loc="left", fontsize=9)
            ax.set_ylabel("MAE skill vs best baseline (%)", fontsize=8)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#E4E8ED", linewidth=0.6)
            ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", markersize=5, label=f"Seed {s}") for c, s in zip(colors, SEEDS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(bottom=0.24 if standalone_only else 0.11,
                        top=0.94, left=0.09, right=0.98)
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    frame = collect()
    if len(frame) != 30:
        raise ValueError("expected all 30 declared search results")
    frame.to_csv(ROOT / "all_seed_metrics.csv", index=False)
    summary = frame.groupby(["source", "horizon", "period"])[
        ["learned_mae", "combined_mae", "learned_skill_pct", "combined_skill_pct"]
    ].agg(["count", "mean", "std", "median", "min", "max"])
    summary.to_csv(ROOT / "seed_summary.csv")
    figure = ROOT / "five_seed_skill_boxplots.pdf"
    plot_panel(frame, figure)
    note = {
        "role": "retrospective_seed_sensitivity", "n_searches": len(frame), "seeds": list(SEEDS),
        "period_note": "Hydro H5/H10 use the focused later period; the other four settings use the initial external period. Do not pool raw errors across these periods.",
        "combination_note": "The gate is applied independently to each network. These are single-seed sensitivity forecasts, not replacement primary seed ensembles.",
        "failure_note": "Nonfinite searches are retained as failures in the CSV and omitted from numeric box plots; consult finite_predictions and counts.",
        "plot_note": "Boxes show quartiles and medians, whiskers extend to 1.5 IQR, and every finite seed is drawn. Five seeds do not give a precise distribution estimate.",
        "figure": str(figure),
    }
    (ROOT / "report.json").write_text(json.dumps(note, indent=2) + "\n")
    print(summary.to_string())
    print(f"Saved {figure}")


if __name__ == "__main__":
    main()
