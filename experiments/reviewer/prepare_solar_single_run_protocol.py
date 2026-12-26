#!/usr/bin/env python3
"""Freeze a prospective Solar H10 single-network selection rule.

The redesign is motivated by previously inspected external results. Existing
validation losses rank seeds; the old external period is not a new test of
this redesigned procedure. This script does not load forecast arrays.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def rank_validation_results(paths: list[Path]) -> list[dict[str, int | float]]:
    """Rank compatible complete searches using only final validation loss."""
    ranked = []
    for path in paths:
        result = json.loads(path.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        if result.get("completed") is not True:
            raise ValueError(f"incomplete search: {path}")
        if (
            metrics["source"] != "solar"
            or int(metrics["horizon"]) != 10
            or metrics["ons_id"] != "CJU_PI5FGID"
            or metrics["condition"] != "raw"
        ):
            raise ValueError(f"incompatible search: {path}")
        loss = float(metrics["final_validation_loss"])
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"invalid validation loss: {path}")
        ranked.append({"seed": int(metrics["seed"]), "validation_loss": loss})
    if len({row["seed"] for row in ranked}) != len(ranked) or not ranked:
        raise ValueError("candidate seeds must be nonempty and unique")
    return sorted(ranked, key=lambda row: (row["validation_loss"], row["seed"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path,
        default=Path("estudo_rebeca/reviewer_new_period_dtarts/runs"),
    )
    parser.add_argument("--confirmation-start", type=date.fromisoformat, required=True)
    parser.add_argument("--confirmation-end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path("estudo_rebeca/reviewer_solar_h10_single_run_development/prospective_protocol.json"),
    )
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    if args.confirmation_start <= now.date():
        raise ValueError("prospective confirmation must begin after the freeze date")
    if args.confirmation_end < args.confirmation_start:
        raise ValueError("confirmation end precedes start")
    if args.output.exists():
        raise FileExistsError(f"preserve existing freeze: {args.output}")
    paths = [args.runs / f"solar_r5_h10_raw_s{seed}" / "result.json" for seed in (11, 23)]
    ranking = rank_validation_results(paths)
    payload = {
        "protocol": "prospective_solar_h10_validation_selected_single_network_v1",
        "frozen_at_utc": now.isoformat(),
        "status": "awaiting_new_data_and_execution",
        "evaluation_role": "prospective_redesign_not_previously_confirmed",
        "redesign_motivation": "previously inspected external ensemble sensitivity",
        "previous_external_results_inspected": True,
        "previous_external_period_role": "development evidence for redesign",
        "source": "solar",
        "asset": {"ons_id": "CJU_PI5FGID", "name": "Gilbues II", "original_rank": 5},
        "horizon": 10,
        "lookback": 50,
        "input_condition": "raw",
        "target": "raw generation in MW",
        "seed_selection_rule": "minimum finite final validation loss, ascending seed tie-break",
        "candidate_seeds": [11, 23],
        "validation_ranking": ranking,
        "selected_seed": ranking[0]["seed"],
        "prediction_rule": "single learned network; no seed ensemble or anchor mixture",
        "learned_weight": 1.0,
        "nonfinite_policy": "fail evaluation; no target-dependent replacement",
        "execution": {
            "gpu": 0,
            "deterministic": True,
            "training_cutoff_exclusive": args.confirmation_start.isoformat(),
            "refit_rule": "repeat complete search with the selected seed; chronological validation selects architecture and epoch count; fixed-epoch train-plus-validation refit",
            "search_runner": "experiments/reviewer/run_reviewer_dtarts.py",
            "search_settings": {
                "num_candidates": 10, "top_k": 5, "phase1_workers": 1,
                "search_epochs": 32, "phase3_rung_epochs": [32],
                "final_epochs": 50, "final_restarts": 1,
                "include_warm_start": True, "warm_start_only": True,
            },
        },
        "confirmation_period": {
            "start_inclusive": args.confirmation_start.isoformat() + "T00:00:00",
            "end_inclusive": args.confirmation_end.isoformat() + "T23:00:00",
            "timestamp_convention": "same ONS hourly timestamp convention as the existing experiment",
        },
        "comparison": {
            "primary_metric": "MAE pooled over all forecast-origin--lead pairs",
            "baselines": ["persistence", "seasonal_naive", "ridge", "mlp", "tcn"],
            "baseline_stochastic_seeds": [11, 23],
            "baseline_aggregation": "mean prediction over the declared seeds",
            "paired_test": "two-sided Diebold-Mariano on per-origin absolute losses; Newey-West lag 9",
            "reporting_rule": "report every comparison regardless of direction or significance",
            "purge": "exclude windows whose complete targets are not inside the assigned partition",
        },
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*paths, Path(__file__), Path("experiments/reviewer/run_reviewer_dtarts.py")]
        },
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "selected_seed": payload["selected_seed"], "validation_ranking": ranking, "sha256": payload["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
