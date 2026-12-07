from pathlib import Path

import numpy as np
import pytest

from scripts.summarize_reviewer_experiments import load_prediction_ensemble


def _write_prediction(path: Path, predicted: np.ndarray, *, offset: int = 0) -> None:
    actual = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.savez_compressed(
        path,
        origins=np.array([10, 20]) + offset,
        target_indices=np.array([[11, 12], [21, 22]]) + offset,
        actual=actual,
        predicted=predicted,
        per_origin_mae=np.mean(np.abs(predicted - actual), axis=1),
    )


def test_prediction_ensemble_averages_predictions(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _write_prediction(first, np.array([[0.0, 1.0], [2.0, 3.0]]))
    _write_prediction(second, np.array([[2.0, 3.0], [4.0, 5.0]]))

    actual, predicted = load_prediction_ensemble([first, second])

    np.testing.assert_array_equal(actual, predicted)


def test_prediction_ensemble_rejects_unaligned_origins(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    prediction = np.array([[1.0, 2.0], [3.0, 4.0]])
    _write_prediction(first, prediction)
    _write_prediction(second, prediction, offset=1)

    with pytest.raises(ValueError, match="unaligned ensemble member"):
        load_prediction_ensemble([first, second])
