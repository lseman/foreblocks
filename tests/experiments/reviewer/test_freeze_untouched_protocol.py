from __future__ import annotations

import json
from pathlib import Path

from freeze_untouched_confirmation_protocol import freeze, write_frozen


def test_freeze_uses_passed_development_and_precommitted_assets(
    tmp_path: Path,
) -> None:
    report = tmp_path / "report.json"
    anchor_plan = {
        f"{source}_h{horizon}_raw": {
            "anchor_model": "persistence",
            "dtarts_weight": 0.5,
            "anchor_weight": 0.5,
            "dtarts_seeds": [11, 23],
            "anchor_seeds": [],
        }
        for source in ("hydro", "solar")
        for horizon in (5, 10, 15)
    }
    report.write_text(
        json.dumps(
            {
                "evaluation_role": "development_selection",
                "asset_ranks": [5],
                "post_cutoff_outcomes_used_for_selection": False,
                "passed_all_cells": True,
                "minimum_mae_skill_vs_best_baseline": 0.01,
                "global_weight_selection_rule": "development only",
                "candidate_weight_scores": [
                    {"weight": weight} for weight in (0.25, 0.5, 0.75, 1.0)
                ],
                "anchor_plan": anchor_plan,
                "cells": [
                    {
                        "source": source,
                        "asset_rank": 5,
                        "horizon": horizon,
                        "anchor_model": "persistence",
                        "best_baseline_model": "persistence",
                        "mae_skill_vs_best_baseline": 0.01,
                    }
                    for source in ("hydro", "solar")
                    for horizon in (5, 10, 15)
                ],
            }
        ),
        encoding="utf-8",
    )
    determinism_report = tmp_path / "determinism.json"
    determinism_report.write_text(
        json.dumps(
            {
                "run_id_equal": True,
                "architecture_equal": True,
                "selected_operations_equal": True,
                "predictions_bitwise_equal": True,
                "maximum_absolute_prediction_difference": 0.0,
            }
        ),
        encoding="utf-8",
    )
    precommit = tmp_path / "asset_precommit.json"
    write_frozen(
        {
            "assets": {"hydro": [{"ons_id": "PRIT60"}]},
            "selection_cutoff_exclusive": "2025-01-01",
            "confirmation_period": ["2025-01-01", "2025-01-31"],
        },
        precommit,
    )
    payload = freeze(report, precommit, determinism_report)
    assert payload["asset_precommit"] == str(precommit)
    assert payload["development_cutoff_exclusive"] == "2025-01-01"
    assert payload["development_gate"]["passed_all_cells"] is True
    assert payload["selected_global_weight"] == 0.5
    assert payload["assets"]["hydro"][0]["ons_id"] == "PRIT60"
    assert payload["post_cutoff_selection_prohibited"] is True
    assert payload["identical_seed_predictions_bitwise_equal"] is True
