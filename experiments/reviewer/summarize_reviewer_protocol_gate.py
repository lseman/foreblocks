#!/usr/bin/env python3
"""Apply the predeclared decision rule to the nested search-protocol gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asha-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_asha"),
    )
    parser.add_argument(
        "--full-finalists-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_full_finalists"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_summary.json"),
    )
    parser.add_argument(
        "--fallback-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_full10"),
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_protocol_gate_baselines"),
    )
    return parser.parse_args()


def load_complete(directory: Path) -> pd.DataFrame:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("completed"):
        raise RuntimeError(f"incomplete protocol gate: {directory}")
    metrics = pd.read_csv(directory / "metrics.csv")
    if len(metrics) != 4:
        raise RuntimeError(f"expected four protocol runs in {directory}")
    if set(metrics["evaluation_partition"]) != {"protocol_evaluation"}:
        raise RuntimeError(f"wrong evaluation partition in {directory}")
    return metrics


def main() -> int:
    args = parse_args()
    keys = ["source", "horizon", "condition", "seed"]
    asha = load_complete(args.asha_dir)
    full = load_complete(args.full_finalists_dir)
    baseline_metrics = pd.read_csv(args.baseline_dir / "metrics.csv")
    if set(baseline_metrics["evaluation_partition"]) != {"protocol_evaluation"}:
        raise RuntimeError("fixed baselines use the wrong evaluation partition")
    benchmark_means = (
        baseline_metrics.groupby(["source", "horizon", "condition", "model"])[
            "mae"
        ]
        .mean()
        .reset_index()
    )
    best_benchmarks = benchmark_means.loc[
        benchmark_means.groupby(["source", "horizon", "condition"])["mae"].idxmin()
    ].rename(columns={"model": "best_benchmark", "mae": "best_benchmark_mae"})

    def mean_skill_vs_best(frame: pd.DataFrame) -> float:
        compared = frame.merge(
            best_benchmarks,
            on=["source", "horizon", "condition"],
            validate="many_to_one",
        )
        return float((1.0 - compared["mae"] / compared["best_benchmark_mae"]).mean())

    paired = asha.merge(full, on=keys, suffixes=("_asha", "_full"), validate="one_to_one")
    paired["relative_mae_improvement"] = (
        paired["mae_asha"] - paired["mae_full"]
    ) / paired["mae_asha"]
    mean_improvement = float(paired["relative_mae_improvement"].mean())
    wins = int((paired["relative_mae_improvement"] > 0.0).sum())

    # Predeclared before observing gate outcomes: pay the full-finalist cost
    # only for a practically relevant average gain with majority consistency.
    adopt_full = mean_improvement >= 0.02 and wins >= 3
    mean_skill = {
        "asha": float(asha["mae_skill_vs_persistence"].mean()),
        "full_finalists": float(full["mae_skill_vs_persistence"].mean()),
    }
    mean_skill_best = {
        "asha": mean_skill_vs_best(asha),
        "full_finalists": mean_skill_vs_best(full),
    }
    selected_schedule = "full_finalists" if adopt_full else "asha"
    result = {
        "decision_rule": {
            "minimum_mean_relative_mae_improvement": 0.02,
            "minimum_wins_out_of_four": 3,
        },
        "selected_schedule": selected_schedule,
        "mean_relative_mae_improvement": mean_improvement,
        "full_finalist_wins": wins,
        "mean_mae": {
            "asha": float(paired["mae_asha"].mean()),
            "full_finalists": float(paired["mae_full"].mean()),
        },
        "mean_mae_skill_vs_persistence": mean_skill,
        "best_fixed_benchmarks": best_benchmarks.to_dict(orient="records"),
        "mean_mae_skill_vs_best_fixed_benchmark": mean_skill_best,
        "mean_wall_seconds": {
            "asha": float(paired["wall_seconds_asha"].mean()),
            "full_finalists": float(paired["wall_seconds_full"].mean()),
        },
        "paired_runs": paired[
            [*keys, "mae_asha", "mae_full", "relative_mae_improvement"]
        ].to_dict(orient="records"),
    }
    fallback_required = max(mean_skill_best.values()) <= 0.0
    result["fallback_required"] = fallback_required
    if args.fallback_dir.exists():
        fallback = load_complete(args.fallback_dir)
        reference = asha if asha["mae"].mean() <= full["mae"].mean() else full
        fallback_paired = reference.merge(
            fallback,
            on=keys,
            suffixes=("_reference", "_fallback"),
            validate="one_to_one",
        )
        fallback_paired["relative_mae_improvement"] = (
            fallback_paired["mae_reference"] - fallback_paired["mae_fallback"]
        ) / fallback_paired["mae_reference"]
        fallback_improvement = float(
            fallback_paired["relative_mae_improvement"].mean()
        )
        fallback_wins = int(
            (fallback_paired["relative_mae_improvement"] > 0.0).sum()
        )
        adopt_fallback = (
            fallback_required
            and fallback_improvement >= 0.02
            and fallback_wins >= 3
        )
        result["fallback"] = {
            "evaluated": True,
            "reference_schedule": (
                "asha" if reference is asha else "full_finalists"
            ),
            "mean_relative_mae_improvement": fallback_improvement,
            "wins": fallback_wins,
            "mean_mae": float(fallback["mae"].mean()),
            "mean_mae_skill_vs_persistence": float(
                fallback["mae_skill_vs_persistence"].mean()
            ),
            "mean_mae_skill_vs_best_fixed_benchmark": mean_skill_vs_best(
                fallback
            ),
            "adopted": adopt_fallback,
        }
        if adopt_fallback:
            result["selected_schedule"] = "full10"
    else:
        result["fallback"] = {"evaluated": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
