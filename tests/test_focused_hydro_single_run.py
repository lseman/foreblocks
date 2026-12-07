from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from select_focused_hydro_single_run import select_finite_member, validation_ranking


def _write_run(root: Path, *, horizon: int, seed: int, loss: float, values: np.ndarray) -> None:
    run = root / "runs" / f"hydro_r5_h{horizon}_raw_s{seed}"
    run.mkdir(parents=True)
    (run / "result.json").write_text(
        json.dumps({"metrics": {"final_validation_loss": loss}}), encoding="utf-8"
    )
    np.savez_compressed(
        run / "predictions.npz",
        actual=np.zeros_like(values),
        predicted=values,
        origins=np.arange(len(values)),
        target_indices=np.arange(len(values))[:, None],
    )


def test_validation_ranking_does_not_use_evaluation_error(tmp_path: Path) -> None:
    _write_run(tmp_path, horizon=5, seed=11, loss=0.2, values=np.full((2, 1), 99.0))
    _write_run(tmp_path, horizon=5, seed=23, loss=0.3, values=np.zeros((2, 1)))

    ranking = validation_ranking(tmp_path, 5)

    assert [row["seed"] for row in ranking] == [11, 23]


def test_nonfinite_primary_uses_next_validation_ranked_member(tmp_path: Path) -> None:
    _write_run(tmp_path, horizon=10, seed=11, loss=0.1, values=np.full((2, 1), np.nan))
    _write_run(tmp_path, horizon=10, seed=23, loss=0.2, values=np.ones((2, 1)))

    selected, seed, rejected = select_finite_member(
        tmp_path, 10, validation_ranking(tmp_path, 10)
    )

    assert seed == 23
    assert rejected == [11]
    assert np.array_equal(selected["predicted"], np.ones((2, 1)))
