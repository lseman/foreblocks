#!/usr/bin/env python3
"""Evaluate the frozen validation-selected single-run hydro confirmation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test,
    forecast_metrics,
    skill_score,
)
from select_focused_hydro_single_run import MODELS, SEEDS, STOCHASTIC


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("estudo_rebeca/reviewer_focused_hydro_confirmation")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_focused_hydro_development/frozen_protocol.json"
        ),
    )
    parser.add_argument("--baselines", type=Path, default=root / "baselines")
    parser.add_argument("--dtarts", type=Path, default=root / "dtarts")
    parser.add_argument("--output-dir", type=Path, default=root / "evaluation")
    return parser.parse_args()


def verify_protocol(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.pop("sha256")
    computed = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if computed != recorded:
        raise ValueError(f"frozen protocol hash mismatch: {computed} != {recorded}")
    payload["sha256"] = recorded
    return payload


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        return {name: payload[name] for name in payload.files}


def _aligned_ensemble(paths: list[Path]) -> dict[str, np.ndarray]:
    members = [_load(path) for path in paths]
    reference = members[0]
    for member in members[1:]:
        for key in ("actual", "origins", "target_indices"):
            if not np.array_equal(reference[key], member[key]):
                raise ValueError(f"unaligned confirmation artifact: {paths}")
    return {
        "actual": reference["actual"],
        "origins": reference["origins"],
        "target_indices": reference["target_indices"],
        "predicted": np.mean([member["predicted"] for member in members], axis=0),
    }


def _baseline_paths(root: Path, horizon: int, model: str) -> list[Path]:
    labels: tuple[int | str, ...] = SEEDS if model in STOCHASTIC else ("det",)
    return [
        root / "predictions" / f"hydro_r1_h{horizon}_raw_{model}_s{seed}.npz"
        for seed in labels
    ]


def _select_member(root: Path, horizon: int) -> tuple[dict[str, np.ndarray], int, list[int], list[dict[str, float | int]]]:
    ranked = []
    for seed in SEEDS:
        result_path = root / "runs" / f"hydro_r1_h{horizon}_raw_s{seed}" / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        ranked.append(
            {
                "seed": seed,
                "validation_loss": float(result["metrics"]["final_validation_loss"]),
            }
        )
    ranked.sort(key=lambda row: (row["validation_loss"], row["seed"]))
    rejected = []
    for item in ranked:
        seed = int(item["seed"])
        prediction = _load(
            root / "runs" / f"hydro_r1_h{horizon}_raw_s{seed}" / "predictions.npz"
        )
        if np.isfinite(prediction["predicted"]).all():
            return prediction, seed, rejected, ranked
        rejected.append(seed)
    raise ValueError(f"all frozen hydro H{horizon} members are non-finite")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    protocol = verify_protocol(args.protocol)
    baseline_metrics = pd.read_csv(args.baselines / "metrics.csv")
    rows = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)

    for horizon in protocol["horizons"]:
        key = f"hydro_h{horizon}_raw"
        plan = protocol["cells"][key]
        learned, selected_seed, rejected, ranking = _select_member(args.dtarts, horizon)
        baselines = {
            model: _aligned_ensemble(_baseline_paths(args.baselines, horizon, model))
            for model in MODELS
        }
        for model, baseline in baselines.items():
            for field in ("actual", "origins", "target_indices"):
                if not np.array_equal(learned[field], baseline[field]):
                    raise ValueError(f"unaligned DTARTS/{model} confirmation at H{horizon}")

        actual = learned["actual"]
        learned_prediction = learned["predicted"]
        anchor_model = str(plan["anchor_model"])
        anchor = baselines[anchor_model]["predicted"]
        weight = float(plan["selected_weight"])
        prediction = anchor + weight * (learned_prediction - anchor)
        baseline_mae = {
            model: float(np.abs(actual - payload["predicted"]).mean())
            for model, payload in baselines.items()
        }
        best_baseline_model = min(MODELS, key=lambda model: (baseline_mae[model], model))
        metrics = forecast_metrics(actual, prediction)
        method_loss = np.abs(actual - prediction).mean(axis=1)
        best_loss = np.abs(actual - baselines[best_baseline_model]["predicted"]).mean(axis=1)
        dm = diebold_mariano_test(method_loss, best_loss, horizon=horizon)
        row = {
            "source": "hydro",
            "asset": protocol["asset"]["name"],
            "ons_id": protocol["asset"]["ons_id"],
            "horizon": horizon,
            "selected_seed": selected_seed,
            "validation_ranking": json.dumps(ranking, sort_keys=True),
            "rejected_nonfinite_seeds": json.dumps(rejected),
            "anchor_model": anchor_model,
            "dtarts_weight": weight,
            "best_baseline_model": best_baseline_model,
            "best_baseline_mae": baseline_mae[best_baseline_model],
            "baseline_mae_by_model": json.dumps(baseline_mae, sort_keys=True),
            "learned_mae": float(np.abs(actual - learned_prediction).mean()),
            **metrics,
            "mae_skill_vs_best_baseline": skill_score(
                metrics["mae"], baseline_mae[best_baseline_model]
            ),
            **dm,
        }
        rows.append(row)
        np.savez_compressed(
            prediction_dir / f"hydro_h{horizon}_raw.npz",
            actual=actual,
            predicted=prediction,
            learned_prediction=learned_prediction,
            anchor_prediction=anchor,
            origins=learned["origins"],
            target_indices=learned["target_indices"],
            per_origin_mae=method_loss,
            best_baseline_per_origin_mae=best_loss,
        )

    frame = pd.DataFrame(rows).sort_values("horizon")
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    report = {
        "method": protocol["method"],
        "evaluation_role": "untouched_confirmation",
        "frozen_protocol_sha256": protocol["sha256"],
        "confirmation_period": protocol["confirmation_period"],
        "selection_uses_confirmation_targets": False,
        "passed_both_horizons": bool((frame["mae_skill_vs_best_baseline"] > 0).all()),
        "minimum_skill_vs_best_baseline": float(frame["mae_skill_vs_best_baseline"].min()),
        "cells": frame.to_dict(orient="records"),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    report = evaluate(parse_args())
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
