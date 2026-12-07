"""Check horizon-specific weighting and validation-only ranking."""

import json

import numpy as np
import pandas as pd
import pytest

import run_hydro_h10_seed_sensitivity as runner


@pytest.mark.parametrize("horizon,weight,comparator", [(5, 0.75, "ridge"), (10, 0.5, "seasonal_naive")])
def test_summary_uses_original_weight_and_validation_ranking(
    tmp_path, monkeypatch, horizon, weight, comparator,
):
    original, output = tmp_path / "original", tmp_path / "output"
    evaluation = original / "evaluation"
    (evaluation / "predictions").mkdir(parents=True)
    baseline = original / "baselines/predictions"
    baseline.mkdir(parents=True)
    output.mkdir()
    monkeypatch.setattr(runner, "ORIGINAL", original)
    monkeypatch.setattr(runner, "output_root", lambda _: output)
    pd.DataFrame([{
        "horizon": horizon, "dtarts_weight": weight,
        "best_baseline_model": comparator,
    }]).to_csv(evaluation / "metrics.csv", index=False)
    actual = np.zeros((40, horizon))
    origins = np.arange(40) + 50
    indices = origins[:, None] + np.arange(horizon)
    aligned = {"actual": actual, "origins": origins, "target_indices": indices}
    anchor = np.full_like(actual, 4.0)
    np.savez(evaluation / f"predictions/hydro_h{horizon}_raw.npz", **aligned, anchor_prediction=anchor)
    np.savez(baseline / f"hydro_r1_h{horizon}_raw_{comparator}_sdet.npz", **aligned, predicted=anchor + 1)
    for rank, seed in enumerate(runner.ALL_SEEDS):
        parent = original / "dtarts" if seed in (11, 23) else output / "dtarts"
        run = parent / f"runs/hydro_r1_h{horizon}_raw_s{seed}"
        run.mkdir(parents=True)
        # Worse external error accompanies better validation in this fixture.
        validation = (5 - rank) / 100
        (run / "result.json").write_text(json.dumps({
            "metrics": {"final_validation_loss": validation},
        }))
        np.savez(run / "predictions.npz", **aligned, predicted=np.full_like(actual, rank + 1))
    frame = runner.summarize(horizon)
    assert int(frame.iloc[0]["seed"]) == 71
    first = frame.set_index("seed").loc[11]
    assert first["combined_mae"] == pytest.approx(4 + weight * (1 - 4))
    saved = json.loads((output / "analysis.json").read_text())
    assert saved["learned_weight"] == weight
    assert saved["comparator"] == comparator
    assert len(saved["results"]) == 5
