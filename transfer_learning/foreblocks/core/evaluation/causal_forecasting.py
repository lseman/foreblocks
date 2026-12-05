"""Leakage-safe utilities for chronological forecasting experiments.

The helpers in this module keep three invariants explicit:

* preprocessing is fitted on the training period only;
* an input-window transform sees no sample after its forecast origin; and
* train, validation, and test partitions have disjoint target timestamps.

They are intentionally model-agnostic so paper-specific experiment scripts and
library trainers can use the same split and evaluation definitions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse, stats
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import factorized

Array = np.ndarray
WindowTransform = Callable[[Array], Array]


@dataclass(frozen=True)
class ForecastPartition:
    """One chronological partition of sliding forecast windows."""

    inputs: Array
    targets: Array
    origins: Array
    target_indices: Array

    def __post_init__(self) -> None:
        n_samples = self.inputs.shape[0]
        if self.targets.shape[0] != n_samples:
            raise ValueError("inputs and targets must have the same sample count")
        if self.origins.shape != (n_samples,):
            raise ValueError("origins must contain one index per sample")
        if self.target_indices.shape[0] != n_samples:
            raise ValueError("target_indices must contain one row per sample")


@dataclass(frozen=True)
class PurgedForecastSplits:
    """Chronological train/validation/test windows with purged targets."""

    train: ForecastPartition
    validation: ForecastPartition
    test: ForecastPartition
    train_target_end: int
    validation_target_end: int


def _validate_series(values: Sequence[float] | Array) -> Array:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("values must be a one-dimensional series")
    if not np.isfinite(array).all():
        raise ValueError("values must contain only finite numbers")
    return array


def identity_window(window: Array) -> Array:
    """Return a defensive copy of an unfiltered forecast context."""

    return np.asarray(window, dtype=np.float64).copy()


def gaussian_window(sigma: float) -> WindowTransform:
    """Build a Gaussian transform applied independently at each origin.

    Although the Gaussian kernel is symmetric inside the historical context,
    the transform never receives observations after the forecast origin.
    """

    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("sigma must be positive and finite")

    def transform(window: Array) -> Array:
        values = _validate_series(window)
        return gaussian_filter1d(values, sigma=float(sigma), mode="nearest")

    return transform


def whittaker_window(lam: float, order: int = 1) -> WindowTransform:
    """Build a Whittaker-Eilers transform applied to each historical window."""

    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be non-negative and finite")
    if order < 1:
        raise ValueError("order must be at least one")

    solvers: dict[int, Callable[[Array], Array]] = {}

    def transform(window: Array) -> Array:
        values = _validate_series(window)
        if values.size <= order + 1:
            return values.copy()
        solver = solvers.get(values.size)
        if solver is None:
            difference = sparse.eye(values.size, format="csc")
            for _ in range(order):
                difference = difference[1:] - difference[:-1]
            system = sparse.eye(values.size, format="csc") + float(lam) * (
                difference.T @ difference
            )
            solver = factorized(system.tocsc())
            solvers[values.size] = solver
        return np.asarray(solver(values), dtype=np.float64)

    return transform


def make_purged_forecast_splits(
    values: Sequence[float] | Array,
    *,
    lookback: int,
    horizon: int,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    transform: WindowTransform = identity_window,
) -> PurgedForecastSplits:
    """Create chronological windows with disjoint target timestamps.

    Boundaries are defined in observation time. A window is retained only when
    its complete target interval lies inside one partition. Consequently,
    ``horizon - 1`` boundary-crossing windows are purged at each split.
    Historical input overlap is allowed because those values are available at
    the later forecast origin; target overlap is not.
    """

    series = _validate_series(values)
    if lookback < 1:
        raise ValueError("lookback must be positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if train_fraction <= 0.0 or validation_fraction <= 0.0:
        raise ValueError("train and validation fractions must be positive")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train and validation fractions must sum to less than one")
    if series.size < lookback + horizon + 2:
        raise ValueError("series is too short for the requested lookback and horizon")

    train_target_end = int(np.floor(series.size * train_fraction))
    validation_target_end = int(
        np.floor(series.size * (train_fraction + validation_fraction))
    )

    buckets: dict[str, dict[str, list[Array] | list[int]]] = {
        name: {"inputs": [], "targets": [], "origins": [], "indices": []}
        for name in ("train", "validation", "test")
    }
    for origin in range(lookback, series.size - horizon + 1):
        target_end = origin + horizon
        if target_end <= train_target_end:
            name = "train"
        elif origin >= train_target_end and target_end <= validation_target_end:
            name = "validation"
        elif origin >= validation_target_end:
            name = "test"
        else:
            continue

        raw_window = series[origin - lookback : origin]
        transformed = np.asarray(transform(raw_window.copy()), dtype=np.float64)
        if transformed.shape != (lookback,):
            raise ValueError("window transform must preserve the input shape")
        if not np.isfinite(transformed).all():
            raise ValueError("window transform returned non-finite values")

        bucket = buckets[name]
        bucket["inputs"].append(transformed)
        bucket["targets"].append(series[origin:target_end].copy())
        bucket["origins"].append(origin)
        bucket["indices"].append(np.arange(origin, target_end, dtype=np.int64))

    def build(name: str) -> ForecastPartition:
        bucket = buckets[name]
        if not bucket["inputs"]:
            raise ValueError(f"no windows remain in the {name} partition")
        return ForecastPartition(
            inputs=np.stack(bucket["inputs"]),
            targets=np.stack(bucket["targets"]),
            origins=np.asarray(bucket["origins"], dtype=np.int64),
            target_indices=np.stack(bucket["indices"]),
        )

    result = PurgedForecastSplits(
        train=build("train"),
        validation=build("validation"),
        test=build("test"),
        train_target_end=train_target_end,
        validation_target_end=validation_target_end,
    )
    assert_disjoint_targets(result)
    return result


def assert_disjoint_targets(splits: PurgedForecastSplits) -> None:
    """Raise when any target timestamp occurs in more than one partition."""

    target_sets = [
        set(partition.target_indices.reshape(-1).tolist())
        for partition in (splits.train, splits.validation, splits.test)
    ]
    if target_sets[0] & target_sets[1]:
        raise ValueError("train and validation target timestamps overlap")
    if target_sets[0] & target_sets[2]:
        raise ValueError("train and test target timestamps overlap")
    if target_sets[1] & target_sets[2]:
        raise ValueError("validation and test target timestamps overlap")


def forecast_metrics(actual: Array, predicted: Array) -> dict[str, float]:
    """Return native-scale aggregate MAE, RMSE, and MSE."""

    actual_array = np.asarray(actual, dtype=np.float64)
    predicted_array = np.asarray(predicted, dtype=np.float64)
    if actual_array.shape != predicted_array.shape:
        raise ValueError("actual and predicted arrays must have identical shapes")
    if actual_array.size == 0:
        raise ValueError("metric arrays must not be empty")
    if not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all():
        raise ValueError("metric arrays must contain only finite values")
    errors = predicted_array - actual_array
    mse = float(np.mean(np.square(errors)))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(errors))),
    }


def skill_score(model_loss: float, reference_loss: float) -> float:
    """Return the conventional loss skill score ``1 - model/reference``."""

    if not np.isfinite(model_loss) or model_loss < 0.0:
        raise ValueError("model_loss must be finite and non-negative")
    if not np.isfinite(reference_loss) or reference_loss <= 0.0:
        raise ValueError("reference_loss must be finite and positive")
    return 1.0 - float(model_loss) / float(reference_loss)


def ramp_metrics(
    actual: Array,
    predicted: Array,
    *,
    quantile: float = 0.90,
) -> dict[str, float]:
    """Evaluate forecast changes on large observed ramps.

    Arrays are interpreted as ``(forecast_origin, horizon)``. Ramps are the
    within-horizon first differences whose observed magnitude is at or above
    the requested global quantile.
    """

    actual_array = np.asarray(actual, dtype=np.float64)
    predicted_array = np.asarray(predicted, dtype=np.float64)
    if actual_array.shape != predicted_array.shape or actual_array.ndim != 2:
        raise ValueError("actual and predicted must be equal two-dimensional arrays")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie strictly between zero and one")
    if actual_array.shape[1] < 2:
        return {
            "ramp_threshold": float("nan"),
            "ramp_count": 0.0,
            "ramp_mae": float("nan"),
            "ramp_direction_accuracy": float("nan"),
        }
    actual_delta = np.diff(actual_array, axis=1)
    predicted_delta = np.diff(predicted_array, axis=1)
    threshold = float(np.quantile(np.abs(actual_delta), quantile))
    mask = np.abs(actual_delta) >= threshold
    if not np.any(mask):
        return {
            "ramp_threshold": threshold,
            "ramp_count": 0.0,
            "ramp_mae": float("nan"),
            "ramp_direction_accuracy": float("nan"),
        }
    return {
        "ramp_threshold": threshold,
        "ramp_count": float(mask.sum()),
        "ramp_mae": float(np.mean(np.abs(predicted_delta[mask] - actual_delta[mask]))),
        "ramp_direction_accuracy": float(
            np.mean(np.sign(predicted_delta[mask]) == np.sign(actual_delta[mask]))
        ),
    }


def diebold_mariano_test(
    loss_model: Sequence[float] | Array,
    loss_reference: Sequence[float] | Array,
    *,
    horizon: int,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with a Newey-West variance estimate.

    Positive mean loss differential favors ``loss_model`` because the
    differential is defined as ``reference - model``. The truncation lag is
    ``horizon - 1``, the standard overlap correction for multi-step forecasts.
    """

    model = _validate_series(loss_model)
    reference = _validate_series(loss_reference)
    if model.shape != reference.shape:
        raise ValueError("loss arrays must have identical shapes")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    differential = reference - model
    n_obs = differential.size
    if n_obs < 3:
        raise ValueError("at least three paired losses are required")
    centered = differential - differential.mean()
    max_lag = min(horizon - 1, n_obs - 1)
    long_run_variance = float(np.dot(centered, centered) / n_obs)
    for lag in range(1, max_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n_obs)
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run_variance += 2.0 * weight * covariance
    long_run_variance = max(long_run_variance, np.finfo(np.float64).eps)
    statistic = float(differential.mean() / np.sqrt(long_run_variance / n_obs))
    p_value = float(2.0 * stats.norm.sf(abs(statistic)))
    return {
        "mean_loss_advantage": float(differential.mean()),
        "dm_statistic": statistic,
        "p_value": p_value,
        "n_pairs": float(n_obs),
        "newey_west_lag": float(max_lag),
    }
