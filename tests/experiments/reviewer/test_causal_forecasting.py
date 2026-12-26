from __future__ import annotations

import numpy as np
import pytest

from foreblocks.core.evaluation.causal_forecasting import (
    assert_disjoint_targets,
    diebold_mariano_test,
    forecast_metrics,
    gaussian_window,
    make_purged_forecast_splits,
    ramp_metrics,
    skill_score,
    whittaker_window,
)


@pytest.mark.parametrize("horizon", [1, 5, 15])
def test_purged_splits_have_disjoint_target_timestamps(horizon: int) -> None:
    values = np.arange(400, dtype=float)
    splits = make_purged_forecast_splits(
        values,
        lookback=24,
        horizon=horizon,
    )

    assert_disjoint_targets(splits)
    train_targets = set(splits.train.target_indices.reshape(-1))
    validation_targets = set(splits.validation.target_indices.reshape(-1))
    test_targets = set(splits.test.target_indices.reshape(-1))
    assert train_targets.isdisjoint(validation_targets)
    assert train_targets.isdisjoint(test_targets)
    assert validation_targets.isdisjoint(test_targets)


def test_transform_never_receives_future_observations() -> None:
    values = np.arange(120, dtype=float)
    largest_seen: list[float] = []

    def audit_transform(window: np.ndarray) -> np.ndarray:
        largest_seen.append(float(window.max()))
        return window

    splits = make_purged_forecast_splits(
        values,
        lookback=12,
        horizon=5,
        transform=audit_transform,
    )
    all_origins = np.concatenate(
        [splits.train.origins, splits.validation.origins, splits.test.origins]
    )

    np.testing.assert_array_equal(largest_seen, all_origins - 1)


@pytest.mark.parametrize(
    "transform",
    [gaussian_window(1.2), whittaker_window(10.0, order=1)],
)
def test_window_filters_preserve_shape_and_finite_values(transform) -> None:
    window = np.sin(np.linspace(0.0, 3.0, 50))
    filtered = transform(window)

    assert filtered.shape == window.shape
    assert np.isfinite(filtered).all()


def test_native_metrics_and_skill_score() -> None:
    actual = np.array([[1.0, 3.0], [5.0, 7.0]])
    predicted = actual + 1.0

    metrics = forecast_metrics(actual, predicted)

    assert metrics == {"mse": 1.0, "rmse": 1.0, "mae": 1.0}
    assert skill_score(metrics["mae"], 2.0) == pytest.approx(0.5)


def test_ramp_metrics_detect_direction() -> None:
    actual = np.array([[0.0, 1.0, 4.0], [4.0, 2.0, 1.0]])
    predicted = np.array([[0.0, 2.0, 5.0], [4.0, 3.0, 2.0]])

    metrics = ramp_metrics(actual, predicted, quantile=0.5)

    assert metrics["ramp_count"] >= 2
    assert 0.0 <= metrics["ramp_direction_accuracy"] <= 1.0


def test_dm_test_favors_lower_model_loss() -> None:
    reference = np.linspace(1.0, 2.0, 100)
    model = reference - 0.2 + 0.03 * np.sin(np.arange(100))

    result = diebold_mariano_test(model, reference, horizon=5)

    assert result["mean_loss_advantage"] > 0.0
    assert result["dm_statistic"] > 0.0
    assert result["p_value"] < 0.05
