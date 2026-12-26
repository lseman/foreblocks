from __future__ import annotations

import numpy as np

from foreblocks.core.evaluation.causal_forecasting import (
    identity_window,
    make_purged_forecast_splits,
)
from run_reviewer_dtarts import anchor_predictions, residualize_splits


def _splits(values: np.ndarray, horizon: int = 5):
    return make_purged_forecast_splits(
        values,
        lookback=50,
        horizon=horizon,
        transform=identity_window,
        train_fraction=0.6,
        validation_fraction=0.2,
    )


def test_residual_targets_reconstruct_raw_targets_exactly() -> None:
    raw = _splits(np.arange(300, dtype=np.float64))
    residual = residualize_splits(
        raw, raw, horizon=5, anchor="seasonal_naive"
    )

    for raw_partition, residual_partition in (
        (raw.train, residual.train),
        (raw.validation, residual.validation),
        (raw.test, residual.test),
    ):
        anchor = anchor_predictions(
            raw_partition.inputs, horizon=5, name="seasonal_naive"
        )
        np.testing.assert_allclose(anchor + residual_partition.targets, raw_partition.targets)


def test_seasonal_anchor_uses_only_observed_input_history() -> None:
    inputs = np.arange(2 * 50, dtype=np.float64).reshape(2, 50)

    prediction = anchor_predictions(inputs, horizon=5, name="seasonal_naive")

    np.testing.assert_array_equal(prediction, inputs[:, 26:31])
