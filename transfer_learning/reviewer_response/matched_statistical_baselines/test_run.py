"""Checks for causal origin alignment and the random-walk baseline identity."""
import numpy as np

from run import arima_predictions, partitions, persistence, windows


def test_persistence_uses_last_input_not_first_target():
    values = np.arange(100, dtype=float)
    x, y = windows(values)
    predicted = persistence(x)
    np.testing.assert_array_equal(predicted[0], np.full(5, 49.))
    np.testing.assert_array_equal(y[0], np.arange(50., 55.))
    np.testing.assert_array_equal(predicted[-1], np.full(5, 94.))


def test_random_walk_without_drift_equals_persistence_after_scale_restoration():
    rng = np.random.default_rng(8)
    x = rng.normal(7, 2, size=(8, 50))
    predicted = arima_predictions(x, [1.], (0, 1, 0, 'n'), mean=123., scale=3.)
    np.testing.assert_allclose(predicted, persistence(x), rtol=0, atol=1e-12)


def test_random_walk_drift_uses_only_supplied_lookback_and_frozen_parameters():
    x = np.tile(np.arange(50, dtype=float), (2, 1))
    x[1] += 100
    predicted = arima_predictions(x, [.5, 1.], (0, 1, 0, 't'), mean=10., scale=4.)
    expected = x[:, -1:] + 2 * np.arange(1, 6)
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-12)


def test_rolling_roles_have_disjoint_target_timestamps_and_original_is_validation():
    for name, train, dev, score in partitions(6960):
        assert train[-1] + 54 < dev[0] + 50
        if name == 'original':
            np.testing.assert_array_equal(dev, score)
            assert len(score) == 1388
        else:
            assert dev[-1] + 54 < score[0] + 50
            assert len(dev) == len(score) == 692
