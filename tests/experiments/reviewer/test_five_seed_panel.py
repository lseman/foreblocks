"""Checks for alignment and publication-plot generation without GPU training."""

import numpy as np
import pandas as pd
import pytest

from summarize_five_seed_panel import SEEDS, assert_aligned, plot_panel


def test_shifted_target_timestamps_are_rejected():
    reference = {
        "actual": np.zeros((3, 5)),
        "origins": np.arange(3) + 50,
        "target_indices": np.arange(3)[:, None] + np.arange(5) + 50,
    }
    member = {name: array.copy() for name, array in reference.items()}
    member["target_indices"] += 1
    with pytest.raises(ValueError, match="target_indices"):
        assert_aligned(reference, member)


def test_plot_retains_extreme_seed_and_handles_failed_prediction(tmp_path):
    rows = []
    for source in ("hydro", "solar"):
        for horizon in (5, 10, 15):
            for i, seed in enumerate(SEEDS):
                rows.append({
                    "source": source, "horizon": horizon, "seed": seed,
                    "learned_skill_pct": -160 if source == "solar" and seed == 23 else i + 1,
                    "combined_skill_pct": np.nan if source == "hydro" and horizon == 5 and seed == 71 else i / 2,
                })
    path = tmp_path / "panel.pdf"
    plot_panel(pd.DataFrame(rows), path)
    assert path.read_bytes().startswith(b"%PDF")
    assert path.stat().st_size > 1000
