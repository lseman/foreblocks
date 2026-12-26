#!/usr/bin/env python3
"""Freeze a passed development selection before untouched target evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


REQUIRED_CELLS = {
    f"{source}_h{horizon}_raw"
    for source in ("hydro", "solar")
    for horizon in (5, 10, 15)
}
EXPECTED_CANDIDATE_WEIGHTS = {0.25, 0.5, 0.75, 1.0}
CODE_PATHS = (
    Path("experiments/reviewer/run_reviewer_dtarts.py"),
    Path("experiments/reviewer/run_reviewer_experiments.py"),
    Path("experiments/reviewer/evaluate_benchmark_anchored_ensemble.py"),
    Path("experiments/reviewer/verify_reviewer_determinism.py"),
    Path("src/darts/trainer.py"),
    Path("src/darts/architecture/darts/time_series_darts.py"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--development-report",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_hardnorm_residual_development/report.json"
        ),
    )
    parser.add_argument(
        "--asset-precommit",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_untouched_confirmation/asset_precommit.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_untouched_confirmation/frozen_protocol.json"
        ),
    )
    parser.add_argument(
        "--determinism-report",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_dtarts_hardnorm_determinism_report.json"
        ),
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_embedded_hash(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.pop("sha256")
    computed = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if computed != recorded:
        raise ValueError(f"embedded hash mismatch for {path}: {computed} != {recorded}")
    payload["sha256"] = recorded
    return payload


def freeze(
    development_report_path: Path,
    asset_precommit_path: Path,
    determinism_report_path: Path,
) -> dict[str, Any]:
    development = json.loads(development_report_path.read_text(encoding="utf-8"))
    if development.get("evaluation_role") != "development_selection":
        raise ValueError("report is not a development-selection evaluation")
    if development.get("asset_ranks") != [5]:
        raise ValueError("development selection must use exactly asset rank 5")
    if development.get("post_cutoff_outcomes_used_for_selection") is not False:
        raise ValueError("development report does not exclude post-cutoff outcomes")
    if not development.get("passed_all_cells"):
        raise ValueError("development gate did not pass all cells")
    anchor_plan = development.get("anchor_plan", {})
    if set(anchor_plan) != REQUIRED_CELLS:
        raise ValueError(
            f"development anchor cells differ from required cells: {set(anchor_plan)}"
        )
    weights = {float(cell["dtarts_weight"]) for cell in anchor_plan.values()}
    if len(weights) != 1:
        raise ValueError(f"development did not select one global weight: {weights}")
    selected_weight = weights.pop()
    candidate_weights = {
        float(score["weight"])
        for score in development.get("candidate_weight_scores", [])
    }
    if candidate_weights != EXPECTED_CANDIDATE_WEIGHTS:
        raise ValueError(
            f"development weight grid differs from predeclared grid: {candidate_weights}"
        )
    development_cells = development.get("cells", [])
    if len(development_cells) != len(REQUIRED_CELLS):
        raise ValueError("development report does not contain exactly six cells")
    for cell in development_cells:
        key = f"{cell['source']}_h{int(cell['horizon'])}_raw"
        if key not in REQUIRED_CELLS or int(cell["asset_rank"]) != 5:
            raise ValueError(f"unexpected development cell: {key}")
        if str(cell["anchor_model"]) != str(cell["best_baseline_model"]):
            raise ValueError(f"development anchor is not the best baseline for {key}")
        if float(cell["mae_skill_vs_best_baseline"]) <= 0.0:
            raise ValueError(f"development method does not beat the best baseline for {key}")
    determinism = json.loads(determinism_report_path.read_text(encoding="utf-8"))
    required_determinism_checks = (
        "run_id_equal",
        "architecture_equal",
        "selected_operations_equal",
        "predictions_bitwise_equal",
    )
    if not all(determinism.get(key) is True for key in required_determinism_checks):
        raise ValueError("identical-seed determinism verification did not pass")
    if (
        float(
            determinism.get("maximum_absolute_prediction_difference", float("inf"))
        )
        != 0.0
    ):
        raise ValueError("identical-seed predictions are not bitwise equal")
    precommit = verify_embedded_hash(asset_precommit_path)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "protocol": "untouched_global_residual_correction_v1",
        "development_report": str(development_report_path),
        "development_report_sha256": file_sha256(development_report_path),
        "development_gate": {
            "passed_all_cells": True,
            "minimum_mae_skill_vs_best_baseline": float(
                development["minimum_mae_skill_vs_best_baseline"]
            ),
            "global_weight_selection_rule": development["global_weight_selection_rule"],
            "candidate_weight_scores": development["candidate_weight_scores"],
        },
        "determinism_report": str(determinism_report_path),
        "determinism_report_sha256": file_sha256(determinism_report_path),
        "identical_seed_predictions_bitwise_equal": True,
        "asset_precommit": str(asset_precommit_path),
        "asset_precommit_sha256": precommit["sha256"],
        "assets": precommit["assets"],
        "development_cutoff_exclusive": precommit["selection_cutoff_exclusive"],
        "confirmation_period": precommit["confirmation_period"],
        "lookback": 50,
        "horizons": [5, 10, 15],
        "dtarts_seeds": [11, 23],
        "candidate_global_weights": sorted(EXPECTED_CANDIDATE_WEIGHTS),
        "selected_global_weight": selected_weight,
        "anchor_plan": anchor_plan,
        "search": {
            "num_candidates": 10,
            "top_k": 5,
            "search_epochs": 32,
            "phase3_rung_epochs": [32],
            "final_epochs": 50,
            "final_restarts": 1,
            "include_warm_start": True,
            "warm_start_only": True,
            "phase1_workers": 1,
            "deterministic_algorithms": True,
        },
        "comparators": [
            "persistence",
            "seasonal_naive",
            "ridge",
            "mlp",
            "tcn",
        ],
        "primary_metric": "MAE in MW",
        "git_revision": revision or "unknown",
        "code_sha256": {str(path): file_sha256(path) for path in CODE_PATHS},
        "post_cutoff_selection_prohibited": True,
    }


def write_frozen(payload: dict[str, Any], output: Path) -> None:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    frozen = {**payload, "sha256": hashlib.sha256(canonical).hexdigest()}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    payload = freeze(
        args.development_report,
        args.asset_precommit,
        args.determinism_report,
    )
    write_frozen(payload, args.output)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
