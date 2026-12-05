"""Scientific protocol checks runnable with system Python and pytest."""
import numpy as np

from run_baselines import block_interval, fit_ar, predict_ar, split_windows


def test_target_sets_are_disjoint_and_inputs_precede_origin():
    y = np.arange(1000, dtype=float)
    parts, train_end, val_end = split_windows(y)
    target_sets = []
    for x, target, origins in parts.values():
        np.testing.assert_array_equal(x[:, -1], origins - 1)
        np.testing.assert_array_equal(target, origins[:, None]+np.arange(5))
        target_sets.append(set(target.ravel()))
    assert not target_sets[0] & target_sets[1]
    assert not target_sets[0] & target_sets[2]
    assert not target_sets[1] & target_sets[2]
    assert max(target_sets[0]) < train_end
    assert min(target_sets[2]) >= val_end


def test_future_perturbation_cannot_change_training_or_validation():
    y = np.random.default_rng(8).normal(size=1000)
    before, _, end = split_windows(y)
    y[end:] += 1e6
    after, _, _ = split_windows(y)
    for part in ("train", "validation"):
        for a, b in zip(before[part], after[part]):
            np.testing.assert_array_equal(a, b)


def test_direct_ar_recovers_exact_linear_forecasts():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(1000, 50))
    weights = rng.normal(size=(6, 5))
    y = x[:, -6:] @ weights + np.arange(5)
    state = fit_ar(x[:800], y[:800], 6, 0.)
    np.testing.assert_allclose(predict_ar(state, x[800:]), y[800:], atol=1e-10)


def test_paired_bootstrap_identical_models_have_zero_interval():
    ci = block_interval(np.zeros((100, 5)), 24, 100, np.random.default_rng(2))
    np.testing.assert_array_equal(ci, np.zeros((2, 6)))
