#!/usr/bin/env python3
"""Inspect all five seeds on a common October window, with validation ranking."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import diebold_mariano_test, forecast_metrics
from prepare_common_october_data import ROOT
from select_causal_anchor_gate import causal_gate, load_ensemble
from summarize_five_seed_panel import CELLS, SEEDS, assert_aligned, plot_panel


BASE = Path("estudo_rebeca")
FOCUSED = BASE / "reviewer_focused_hydro_confirmation"
MODELS = ("persistence", "seasonal_naive", "ridge", "mlp", "tcn")


def paths_for(source, horizon, seed):
    focused = source == "hydro" and horizon in (5, 10)
    if focused:
        parent = FOCUSED / "dtarts" if seed in (11, 23) else BASE / f"reviewer_hydro_h{horizon}_seed_sensitivity/dtarts"
    else:
        parent = ROOT / "dtarts" / f"{source}_h{horizon}"
    return parent / "runs" / f"{source}_r1_h{horizon}_raw_s{seed}"


def read_prediction(path):
    with np.load(path) as z:
        return {k: z[k] for k in ("actual", "predicted", "origins", "target_indices")}


def check_october_window(member, horizon):
    if len(member["origins"]) != 601 - horizon:
        raise ValueError("unexpected October forecast-origin count")
    if member["target_indices"].min() != 15312 or member["target_indices"].max() != 15911:
        raise ValueError("target timestamps do not span precisely 1–25 October")


def collect():
    protocol = json.loads((BASE / "reviewer_causal_gate_development/frozen_protocol.json").read_text())
    rows = []
    for source, horizon in CELLS:
        focused = source == "hydro" and horizon in (5, 10)
        baseline_root = FOCUSED / "baselines" if focused else ROOT / "baselines" / source
        reference = read_prediction(paths_for(source, horizon, 11) / "predictions.npz")
        check_october_window(reference, horizon)
        actual = reference["actual"]
        baselines = {}
        for model in MODELS:
            seeds = (11, 23) if model in ("mlp", "tcn") else ("det",)
            paths = [baseline_root / "predictions" / f"{source}_r1_h{horizon}_raw_{model}_s{s}.npz" for s in seeds]
            a, p, o, ix = load_ensemble(paths)
            assert_aligned(reference, {"actual": a, "origins": o, "target_indices": ix})
            baselines[model] = p
        base_metrics = {m: forecast_metrics(actual, p) for m, p in baselines.items()}
        best_name = min(MODELS, key=lambda m: (base_metrics[m]["mae"], m))
        best_mae = base_metrics[best_name]["mae"]
        base_loss = np.abs(actual - baselines[best_name]).mean(axis=1)
        anchor_name = "mlp" if focused else protocol["anchors"][f"{source}_h{horizon}_raw"]
        anchor = baselines[anchor_name]
        for seed in SEEDS:
            run = paths_for(source, horizon, seed)
            metadata = json.loads((run / "result.json").read_text())["metrics"]
            member = read_prediction(run / "predictions.npz")
            assert_aligned(reference, member)
            learned = member["predicted"]
            finite = bool(np.isfinite(learned).all())
            row = {
                "source": source, "horizon": horizon, "seed": seed,
                "period": "2026-10-01_through_2026-10-25",
                "n_origins": len(member["origins"]),
                "validation_loss": float(metadata["final_validation_loss"]),
                "finite_predictions": finite, "anchor": anchor_name,
                "best_baseline": best_name, "best_baseline_mae": best_mae,
                **{m + "_mae": base_metrics[m]["mae"] for m in MODELS},
                "learned_mae": None, "learned_rmse": None, "learned_skill_pct": None,
                "combined_mae": None, "combined_rmse": None, "combined_skill_pct": None,
                "mean_learned_weight": None, "dm_statistic": None,
                "nominal_p": None, "bonferroni_p_five_seeds": None,
            }
            if finite:
                if focused:
                    weight = 0.75 if horizon == 5 else 0.5
                    combined = anchor + weight * (learned - anchor)
                    weights = np.full(len(actual), weight)
                else:
                    g = protocol["gate"]
                    combined, weights = causal_gate(actual, learned, anchor, member["origins"], member["target_indices"],
                        window=g["window"], cap=g["cap"], minimum_feedback=g["minimum_feedback"])
                lm, cm = forecast_metrics(actual, learned), forecast_metrics(actual, combined)
                dm = diebold_mariano_test(np.abs(actual - combined).mean(axis=1), base_loss, horizon=horizon)
                row.update({
                    "learned_mae": lm["mae"], "learned_rmse": lm["rmse"],
                    "learned_skill_pct": 100 * (1 - lm["mae"] / best_mae),
                    "combined_mae": cm["mae"], "combined_rmse": cm["rmse"],
                    "combined_skill_pct": 100 * (1 - cm["mae"] / best_mae),
                    "mean_learned_weight": float(weights.mean()),
                    "dm_statistic": dm["dm_statistic"], "nominal_p": dm["p_value"],
                    "bonferroni_p_five_seeds": min(1.0, 5 * dm["p_value"]),
                })
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["validation_rank"] = frame.groupby(["source", "horizon"])["validation_loss"].rank(method="first")
    return frame


def select_by_validation(frame):
    selected = []
    for _, group in frame.groupby(["source", "horizon"]):
        ranked = group.loc[np.isfinite(group.validation_loss)].sort_values(["validation_loss", "seed"])
        available = ranked.loc[ranked.finite_predictions]
        if available.empty:
            raise ValueError("no numerically available validation-ranked run")
        row = available.iloc[0].to_dict()
        row["lowest_validation_seed"] = int(ranked.iloc[0].seed)
        rejected = []
        for _, candidate in ranked.iterrows():
            if bool(candidate.finite_predictions):
                break
            rejected.append(int(candidate.seed))
        row["rejected_nonfinite_seeds"] = rejected
        selected.append(row)
    return pd.DataFrame(selected)


def main():
    frame = collect()
    if len(frame) != 30:
        raise ValueError("expected all five seeds for all six settings")
    frame.to_csv(ROOT / "all_seed_metrics.csv", index=False)
    selected = select_by_validation(frame)
    selected.to_csv(ROOT / "validation_selected_comparison.csv", index=False)
    plot_panel(frame, ROOT / "october_skill_boxplots.pdf")
    report = {
        "role": "common_period_exploratory_comparison", "test_period": "1–25 October 2026",
        "selection": "minimum pre-October validation loss; finite-prediction availability only",
        "n_searches": len(frame), "finite_searches": int(frame.finite_predictions.sum()),
        "selected": selected.to_dict(orient="records"),
        "multiplicity_note": "five-seed Bonferroni only; does not account for the broader adaptive experiment history",
        "paper_tables_changed": False,
    }
    (ROOT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(selected[["source", "horizon", "seed", "learned_mae", "combined_mae", "best_baseline", "best_baseline_mae", "combined_skill_pct", "nominal_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
