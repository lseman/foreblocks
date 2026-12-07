#!/usr/bin/env python3
"""Evaluate the validation-selected Solar H10 run on inspected external data.

This is a retrospective sensitivity analysis, not a new confirmation of the
redesigned single-run procedure. Original confirmation artifacts are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test,
    forecast_metrics,
)
from prepare_solar_single_run_protocol import rank_validation_results
from select_causal_anchor_gate import MODELS, baseline_paths, load_ensemble


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("estudo_rebeca"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("estudo_rebeca/reviewer_solar_h10_single_run_sensitivity"),
    )
    args = parser.parse_args()
    runs = args.root / "reviewer_new_period_dtarts/runs"
    result_paths = [runs / f"solar_r5_h10_raw_s{s}/result.json" for s in (11, 23)]
    ranking = rank_validation_results(result_paths)
    seed = int(ranking[0]["seed"])
    selected_path = runs / f"solar_r5_h10_raw_s{seed}/predictions.npz"
    actual, prediction, origins, indices = load_ensemble([selected_path])
    keep = origins >= 8016
    actual, prediction, origins, indices = (
        actual[keep], prediction[keep], origins[keep], indices[keep]
    )
    if not np.isfinite(prediction).all():
        raise ValueError("selected network has nonfinite predictions")
    predictions = {}
    paths = [*result_paths, selected_path]
    baseline_root = args.root / "reviewer_new_period_baselines"
    for model in MODELS:
        files = baseline_paths(baseline_root, "solar", 10, model)
        b_actual, b_pred, b_origins, b_indices = load_ensemble(files)
        if not all(np.array_equal(left, right[keep]) for left, right in (
            (actual, b_actual), (origins, b_origins), (indices, b_indices)
        )):
            raise ValueError(f"unaligned baseline: {model}")
        predictions[model] = b_pred[keep]
        paths.extend(files)
    original_path = args.root / "reviewer_new_period_confirmation/predictions/solar_h10_raw.npz"
    with np.load(original_path) as original:
        for name, reference in (("actual", actual), ("origins", origins), ("target_indices", indices)):
            if not np.array_equal(original[name], reference):
                raise ValueError(f"unaligned original forecast: {name}")
        predictions["original_combined"] = original["predicted"]
    paths.append(original_path)
    model_metrics = forecast_metrics(actual, prediction)
    model_loss = np.abs(actual - prediction).mean(axis=1)
    rows = []
    for model, reference in predictions.items():
        metrics = forecast_metrics(actual, reference)
        dm = diebold_mariano_test(
            model_loss, np.abs(actual - reference).mean(axis=1), horizon=10,
        )
        rows.append({
            "comparator": model,
            "selected_seed": seed,
            "single_network_mae": model_metrics["mae"],
            "single_network_rmse": model_metrics["rmse"],
            "comparator_mae": metrics["mae"],
            "comparator_rmse": metrics["rmse"],
            "mae_skill_pct": 100 * (1 - model_metrics["mae"] / metrics["mae"]),
            **dm,
        })
    frame = pd.DataFrame(rows)
    # Holm correction covers every pair reported in this sensitivity analysis;
    # it cannot correct the broader, adaptive history of protocol redesign.
    order = np.argsort(frame["p_value"].to_numpy())
    adjusted = np.maximum.accumulate(
        frame["p_value"].to_numpy()[order] * (len(frame) - np.arange(len(frame)))
    ).clip(0, 1)
    frame["holm_p_within_this_analysis"] = 1.0
    frame.loc[order, "holm_p_within_this_analysis"] = adjusted
    if args.output.exists():
        raise FileExistsError(f"preserve existing analysis: {args.output}")
    args.output.mkdir(parents=True)
    frame.to_csv(args.output / "comparisons.csv", index=False)
    np.savez_compressed(
        args.output / "predictions.npz", actual=actual, predicted=prediction,
        origins=origins, target_indices=indices, per_origin_mae=model_loss,
    )
    report = {
        "evaluation_role": "retrospective_sensitivity_on_previously_inspected_period",
        "new_untouched_confirmation": False,
        "selection_rule": "minimum final validation loss, seed tie-break",
        "validation_ranking": ranking,
        "selected_seed": seed,
        "n_origins": len(origins),
        "target_unit": "MW",
        "single_network_metrics": model_metrics,
        "multiplicity_note": "Holm values cover these six pairs only, not the broader protocol-search history",
        "comparisons": frame.to_dict(orient="records"),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*paths, Path(__file__)]
        },
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(frame.to_string(index=False))
    print(f"Saved retrospective analysis to {args.output}")


if __name__ == "__main__":
    main()
