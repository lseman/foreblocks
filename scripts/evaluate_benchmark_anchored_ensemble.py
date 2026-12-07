#!/usr/bin/env python3
"""Evaluate a globally shrunken DTARTS residual correction on development data.

The baseline identity is selected per source and horizon from the supplied
development metrics. The forecast is written as ``anchor + w*(DTARTS-anchor)``.
One global ``w`` is selected from a predeclared grid across development cells.
This script is for development selection only; its output freezes the anchor
plan that a separate confirmatory run must use without consulting test metrics.
"""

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

SOURCES = ("hydro", "solar")
HORIZONS = (5, 10, 15)
SEEDS = (11, 23)
STOCHASTIC_BASELINES = {"mlp", "tcn"}
BASELINE_MODELS = ("persistence", "seasonal_naive", "ridge", "mlp", "tcn")


def load_frozen_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "sha256" not in payload:
        return payload
    recorded = payload.pop("sha256")
    computed = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if computed != recorded:
        raise ValueError(f"frozen plan hash mismatch: {computed} != {recorded}")
    payload["sha256"] = recorded
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_baselines_all"),
    )
    parser.add_argument(
        "--h5-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_full10"),
    )
    parser.add_argument(
        "--other-horizons-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_selected_horizons"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_benchmark_anchored_development"),
    )
    parser.add_argument("--asset-ranks", nargs="+", type=int, default=[5])
    parser.add_argument("--weight", type=float, default=0.5)
    parser.add_argument(
        "--candidate-weights",
        nargs="+",
        type=float,
        help=(
            "Optional predeclared global DTARTS weights. One weight is chosen "
            "across all development cells by maximum minimum, then mean, MAE skill."
        ),
    )
    parser.add_argument(
        "--frozen-plan",
        type=Path,
        help=(
            "JSON development report containing anchor_plan. When supplied, "
            "anchor identities and weights are frozen and test metrics are not "
            "used for selection."
        ),
    )
    args = parser.parse_args()
    weights = args.candidate_weights or [args.weight]
    if any(not 0.0 <= weight <= 1.0 for weight in weights):
        parser.error("ensemble weights must lie in [0, 1]")
    if len(set(weights)) != len(weights):
        parser.error("candidate weights must be unique")
    return args


def _load_aligned(
    paths: list[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    actual = origins = target_indices = None
    predictions: list[np.ndarray] = []
    for path in paths:
        with np.load(path) as payload:
            member_actual = payload["actual"]
            member_origins = payload["origins"]
            member_indices = payload["target_indices"]
            if actual is None:
                actual = member_actual
                origins = member_origins
                target_indices = member_indices
            elif not (
                np.array_equal(actual, member_actual)
                and np.array_equal(origins, member_origins)
                and np.array_equal(target_indices, member_indices)
            ):
                raise ValueError(f"unaligned prediction artifact: {path}")
            predictions.append(payload["predicted"])
    if actual is None or origins is None or target_indices is None:
        raise ValueError("at least one prediction artifact is required")
    return actual, np.mean(np.stack(predictions), axis=0), origins, target_indices


def _dtarts_paths(root: Path, source: str, asset_rank: int, horizon: int) -> list[Path]:
    return [
        root
        / "runs"
        / f"{source}_r{asset_rank}_h{horizon}_raw_s{seed}"
        / "predictions.npz"
        for seed in SEEDS
    ]


def _baseline_paths(
    panel_dir: Path, source: str, asset_rank: int, horizon: int, model: str
) -> list[Path]:
    seed_labels = SEEDS if model in STOCHASTIC_BASELINES else ("det",)
    return [
        panel_dir
        / "predictions"
        / f"{source}_r{asset_rank}_h{horizon}_raw_{model}_s{seed}.npz"
        for seed in seed_labels
    ]


def select_global_weight(
    cells: list[dict[str, Any]], candidate_weights: list[float]
) -> tuple[float, list[dict[str, float]]]:
    """Select one shrinkage weight using development cells only."""

    scores: list[dict[str, float]] = []
    for weight in candidate_weights:
        skills = []
        for item in cells:
            actual = item["actual"]
            anchor = item["anchor"]
            prediction = anchor + weight * (item["dtarts"] - anchor)
            anchor_mae = float(np.mean(np.abs(anchor - actual)))
            model_mae = float(np.mean(np.abs(prediction - actual)))
            skills.append(skill_score(model_mae, anchor_mae))
        scores.append(
            {
                "weight": float(weight),
                "minimum_mae_skill": float(min(skills)),
                "mean_mae_skill": float(np.mean(skills)),
            }
        )
    selected = max(
        scores,
        key=lambda row: (
            row["minimum_mae_skill"],
            row["mean_mae_skill"],
            -row["weight"],
        ),
    )
    return selected["weight"], scores


def validate_frozen_asset_ranks(
    frozen_report: dict[str, Any], requested_ranks: list[int]
) -> None:
    """Require confirmation evaluation to cover exactly the precommitted ranks."""

    requested = set(requested_ranks)
    for source in SOURCES:
        expected = {int(asset["rank"]) for asset in frozen_report["assets"][source]}
        if requested != expected:
            raise ValueError(
                f"requested {source} asset ranks {sorted(requested)} do not "
                f"match frozen ranks {sorted(expected)}"
            )


def validate_confirmation_metric(
    metric: dict[str, Any],
    frozen_report: dict[str, Any],
    *,
    source: str,
    asset_rank: int,
) -> None:
    """Validate asset identity and calendar bounds against the frozen protocol."""

    matching_assets = [
        asset
        for asset in frozen_report["assets"][source]
        if int(asset["rank"]) == asset_rank
    ]
    if len(matching_assets) != 1:
        raise ValueError(f"frozen asset is not unique for {source} rank {asset_rank}")
    expected = matching_assets[0]
    if str(metric["source"]) != source or int(metric["asset_rank"]) != asset_rank:
        raise ValueError(f"metric asset rank mismatch for {source} rank {asset_rank}")
    if str(metric["ons_id"]) != str(expected["ons_id"]):
        raise ValueError(f"metric ONS identifier mismatch for {source} rank {asset_rank}")

    period = frozen_report["confirmation_period"]
    declared_start = pd.Timestamp(period["start"])
    declared_end = pd.Timestamp(period["end"])
    observed_start = pd.Timestamp(metric["test_target_start"])
    observed_end = pd.Timestamp(metric["test_target_end"])
    if observed_start != declared_start:
        raise ValueError(
            f"confirmation starts at {observed_start}, expected {declared_start}"
        )
    if observed_end > declared_end or observed_end < observed_start:
        raise ValueError(
            f"confirmation end {observed_end} lies outside the frozen period"
        )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    baseline_metrics = pd.read_csv(args.panel_dir / "metrics.csv")
    frozen_plan = None
    frozen_report = None
    if args.frozen_plan is not None:
        frozen_report = load_frozen_report(args.frozen_plan)
        frozen_plan = frozen_report["anchor_plan"]
        validate_frozen_asset_ranks(frozen_report, args.asset_ranks)
    rows: list[dict[str, Any]] = []
    plan: dict[str, dict[str, Any]] = {}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = args.output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)

    cells: list[dict[str, Any]] = []
    for source in SOURCES:
        for asset_rank in args.asset_ranks:
            for horizon in HORIZONS:
                cell = baseline_metrics[
                    (baseline_metrics["source"] == source)
                    & (baseline_metrics["asset_rank"] == asset_rank)
                    & (baseline_metrics["horizon"] == horizon)
                    & (baseline_metrics["condition"] == "raw")
                ]
                key = f"{source}_h{horizon}_raw"
                dtarts_root = args.h5_dir if horizon == 5 else args.other_horizons_dir
                if frozen_report is not None:
                    for seed in SEEDS:
                        result_path = (
                            dtarts_root
                            / "runs"
                            / f"{source}_r{asset_rank}_h{horizon}_raw_s{seed}"
                            / "result.json"
                        )
                        result = json.loads(result_path.read_text(encoding="utf-8"))
                        validate_confirmation_metric(
                            result["metrics"],
                            frozen_report,
                            source=source,
                            asset_rank=asset_rank,
                        )
                actual, dtarts, origins, target_indices = _load_aligned(
                    _dtarts_paths(dtarts_root, source, asset_rank, horizon)
                )
                available_models = set(cell["model"])
                baseline_predictions: dict[str, np.ndarray] = {}
                baseline_mae_by_model: dict[str, float] = {}
                for model in BASELINE_MODELS:
                    if model not in available_models:
                        raise ValueError(
                            f"missing {model} for {source} rank {asset_rank} H{horizon}"
                        )
                    if frozen_report is not None:
                        for metric in cell[cell["model"] == model].to_dict(
                            orient="records"
                        ):
                            validate_confirmation_metric(
                                metric,
                                frozen_report,
                                source=source,
                                asset_rank=asset_rank,
                            )
                    (
                        baseline_actual,
                        baseline_prediction,
                        baseline_origins,
                        baseline_indices,
                    ) = _load_aligned(
                        _baseline_paths(
                            args.panel_dir, source, asset_rank, horizon, model
                        )
                    )
                    if not (
                        np.array_equal(actual, baseline_actual)
                        and np.array_equal(origins, baseline_origins)
                        and np.array_equal(target_indices, baseline_indices)
                    ):
                        raise ValueError(
                            f"unaligned DTARTS and {model}: "
                            f"{source} rank {asset_rank} H{horizon}"
                        )
                    baseline_predictions[model] = baseline_prediction
                    baseline_mae_by_model[model] = float(
                        np.mean(np.abs(baseline_prediction - actual))
                    )
                if frozen_plan is None:
                    anchor_model = min(
                        BASELINE_MODELS,
                        key=lambda model: (baseline_mae_by_model[model], model),
                    )
                else:
                    frozen_cell = frozen_plan[key]
                    anchor_model = str(frozen_cell["anchor_model"])
                anchor = baseline_predictions[anchor_model]

                cells.append(
                    {
                        "source": source,
                        "asset_rank": asset_rank,
                        "horizon": horizon,
                        "key": key,
                        "anchor_model": anchor_model,
                        "actual": actual,
                        "dtarts": dtarts,
                        "anchor": anchor,
                        "baseline_mae_by_model": baseline_mae_by_model,
                        "origins": origins,
                        "target_indices": target_indices,
                    }
                )

    weight_scores: list[dict[str, float]] = []
    if frozen_plan is None:
        global_weight, weight_scores = select_global_weight(
            cells, args.candidate_weights or [args.weight]
        )
    else:
        global_weight = None

    for item in cells:
        source = item["source"]
        asset_rank = item["asset_rank"]
        horizon = item["horizon"]
        key = item["key"]
        anchor_model = item["anchor_model"]
        actual = item["actual"]
        dtarts = item["dtarts"]
        anchor = item["anchor"]
        origins = item["origins"]
        target_indices = item["target_indices"]
        baseline_mae_by_model = item["baseline_mae_by_model"]
        if frozen_plan is None:
            dtarts_weight = float(global_weight)
        else:
            frozen_cell = frozen_plan[key]
            dtarts_weight = float(frozen_cell["dtarts_weight"])
            if not np.isclose(1.0 - dtarts_weight, float(frozen_cell["anchor_weight"])):
                raise ValueError(f"weights do not sum to one for {key}")

        prediction = anchor + dtarts_weight * (dtarts - anchor)
        anchor_mae = float(np.mean(np.abs(anchor - actual)))
        dtarts_mae = float(np.mean(np.abs(dtarts - actual)))
        best_baseline_model = min(
            BASELINE_MODELS,
            key=lambda model: (baseline_mae_by_model[model], model),
        )
        best_baseline_mae = baseline_mae_by_model[best_baseline_model]
        metrics = forecast_metrics(actual, prediction)
        model_loss = np.mean(np.abs(prediction - actual), axis=1)
        anchor_loss = np.mean(np.abs(anchor - actual), axis=1)
        dm = diebold_mariano_test(model_loss, anchor_loss, horizon=horizon)
        skill = skill_score(metrics["mae"], anchor_mae)
        plan[key] = {
            "anchor_model": anchor_model,
            "dtarts_seeds": list(SEEDS),
            "anchor_seeds": list(SEEDS) if anchor_model in STOCHASTIC_BASELINES else [],
            "dtarts_weight": dtarts_weight,
            "anchor_weight": 1.0 - dtarts_weight,
        }
        rows.append(
            {
                "source": source,
                "asset_rank": asset_rank,
                "horizon": horizon,
                "condition": "raw",
                "anchor_model": anchor_model,
                "anchor_mae": anchor_mae,
                "best_baseline_model": best_baseline_model,
                "best_baseline_mae": best_baseline_mae,
                "baseline_mae_by_model": json.dumps(
                    baseline_mae_by_model, sort_keys=True
                ),
                "dtarts_ensemble_mae": dtarts_mae,
                "dtarts_mae_skill_vs_anchor": skill_score(dtarts_mae, anchor_mae),
                **metrics,
                "mae_skill_vs_anchor": skill,
                "mae_skill_vs_best_baseline": skill_score(
                    metrics["mae"], best_baseline_mae
                ),
                **dm,
            }
        )
        np.savez_compressed(
            prediction_dir / f"{source}_r{asset_rank}_h{horizon}_raw.npz",
            actual=actual,
            predicted=prediction,
            dtarts_ensemble=dtarts,
            anchor_ensemble=anchor,
            origins=origins,
            target_indices=target_indices,
            per_origin_mae=model_loss,
            anchor_per_origin_mae=anchor_loss,
        )

    frame = pd.DataFrame(rows).sort_values(["source", "asset_rank", "horizon"])
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    passed = bool((frame["mae_skill_vs_best_baseline"] > 0.0).all())
    report = {
        "method": "globally_selected_shrunken_dtarts_baseline_ensemble",
        "evaluation_role": (
            "untouched_confirmation"
            if frozen_report is not None
            else "development_selection"
        ),
        "asset_ranks": list(args.asset_ranks),
        "frozen_protocol_sha256": (
            frozen_report.get("sha256") if frozen_report is not None else None
        ),
        "confirmation_period": (
            frozen_report.get("confirmation_period")
            if frozen_report is not None
            else None
        ),
        "post_cutoff_outcomes_used_for_selection": False,
        "selection_partition": (
            "frozen development plan; post-cutoff confirmation period"
            if frozen_plan is not None
            else "pre-cutoff development holdout; no post-cutoff outcomes"
        ),
        "weight_selected_without_cellwise_optimization": True,
        "global_weight_selection_rule": (
            "frozen from development"
            if frozen_plan is not None
            else "lexicographic maximum of minimum then mean MAE skill across all cells"
        ),
        "candidate_weight_scores": weight_scores,
        "passed_all_cells": passed,
        "minimum_mae_skill_vs_anchor": float(frame["mae_skill_vs_anchor"].min()),
        "mean_mae_skill_vs_anchor": float(frame["mae_skill_vs_anchor"].mean()),
        "minimum_mae_skill_vs_best_baseline": float(
            frame["mae_skill_vs_best_baseline"].min()
        ),
        "mean_mae_skill_vs_best_baseline": float(
            frame["mae_skill_vs_best_baseline"].mean()
        ),
        "anchor_plan": plan,
        "cells": frame.to_dict(orient="records"),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    report = evaluate(parse_args())
    return 0 if report["passed_all_cells"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
