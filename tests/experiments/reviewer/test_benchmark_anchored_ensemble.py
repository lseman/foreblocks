from __future__ import annotations

import numpy as np
import pytest

from evaluate_benchmark_anchored_ensemble import (
    select_global_weight,
    validate_confirmation_metric,
    validate_frozen_asset_ranks,
)


def test_global_weight_maximizes_worst_cell_before_mean() -> None:
    cells = [
        {
            "actual": np.array([[1.0, 1.0]]),
            "anchor": np.array([[0.0, 0.0]]),
            "dtarts": np.array([[1.0, 1.0]]),
        },
        {
            "actual": np.array([[2.0, 2.0]]),
            "anchor": np.array([[0.0, 0.0]]),
            "dtarts": np.array([[2.0, 2.0]]),
        },
    ]

    selected, scores = select_global_weight(cells, [0.25, 0.5, 0.75])

    assert selected == 0.75
    assert [row["weight"] for row in scores] == [0.25, 0.5, 0.75]


def test_global_weight_tie_break_is_deterministic_and_conservative() -> None:
    values = np.array([[0.0, 0.0]])
    cells = [{"actual": np.ones((1, 2)), "anchor": values, "dtarts": values}]

    selected, _ = select_global_weight(cells, [0.75, 0.25, 0.5])

    assert selected == 0.25


def test_frozen_evaluation_requires_exact_precommitted_asset_ranks() -> None:
    frozen = {
        "assets": {
            "hydro": [{"rank": 1}, {"rank": 3}],
            "solar": [{"rank": 1}, {"rank": 3}],
        }
    }

    validate_frozen_asset_ranks(frozen, [1, 3])
    with pytest.raises(ValueError, match="frozen ranks"):
        validate_frozen_asset_ranks(frozen, [1])


def test_confirmation_metric_must_match_frozen_asset_and_period() -> None:
    frozen = {
        "assets": {
            "hydro": [{"rank": 1, "ons_id": "H1"}],
            "solar": [{"rank": 1, "ons_id": "S1"}],
        },
        "confirmation_period": {
            "start": "2025-12-01T00:00:00",
            "end": "2026-09-30T23:59:59",
        },
    }
    metric = {
        "source": "hydro",
        "asset_rank": 1,
        "ons_id": "H1",
        "test_target_start": "2025-12-01T00:00:00",
        "test_target_end": "2026-09-30T23:00:00",
    }

    validate_confirmation_metric(metric, frozen, source="hydro", asset_rank=1)
    with pytest.raises(ValueError, match="confirmation starts"):
        validate_confirmation_metric(
            {**metric, "test_target_start": "2025-11-30T23:00:00"},
            frozen,
            source="hydro",
            asset_rank=1,
        )
