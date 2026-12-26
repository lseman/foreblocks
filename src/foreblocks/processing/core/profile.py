"""Derive channel diagnostics and select preprocessing methods before fitting."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import jarque_bera

from foreblocks.processing.tools.diagnostics import (
    analyze_signal_quality,
    detect_seasonality,
    score_ljung_box,
    score_pacf,
)
from foreblocks.processing.transforms.transforms import _should_log_transform
from foreblocks.processing.utils import (
    _longest_nan_run,
    _select_diagnostic_features,
    compute_basic_stats,
)

if TYPE_CHECKING:
    from .preprocessing import TimeSeriesHandler


def profile_series(
    x: np.ndarray, centered: Callable
) -> tuple[dict[str, Any], bool, list[bool]]:
    """Compute evidence and per-channel log choices without modifying the handler."""
    T, D = x.shape
    coverage, means, stds, skews, kurts = compute_basic_stats(x)
    missing_rate = 1.0 - float(np.mean(coverage))
    diag_idx = _select_diagnostic_features(
        D, max_features=min(32, max(8, int(np.sqrt(max(D, 1))) * 4))
    )
    x_diag = x[:, diag_idx]
    D_diag = x_diag.shape[1]

    flatness_scores, snr_scores = analyze_signal_quality(x_diag, D_diag)
    ljung_box_pvals = score_ljung_box(x_diag, D_diag)
    pacf_scores = score_pacf(x_diag, D_diag)
    seasonal_flags, periods = detect_seasonality(x_diag, D_diag)

    def _nanmedian(a: Any) -> float:
        return float(np.nanmedian(np.asarray(a, dtype=float)))

    def _frac(mask: Any) -> float:
        mask = np.asarray(mask, dtype=bool)
        return float(np.mean(mask)) if mask.size > 0 else 0.0

    med_flat = _nanmedian(flatness_scores)
    med_snr = _nanmedian(snr_scores)
    med_pacf = _nanmedian(pacf_scores)

    # Determine formal AR structure via Ljung-Box p-values
    is_autoregressive = _frac(np.array(ljung_box_pvals) < 0.05) > 0.25

    # Jarque-Bera Test for formal Non-Normality / Heavy Tails
    jb_pvals: list[float] = []

    for i in range(D):
        clean = x[:, i][~np.isnan(x[:, i])]
        if len(clean) > 8:
            try:
                res = jarque_bera(clean)
                jb_pvals.append(float(res.pvalue))
            except Exception:
                jb_pvals.append(1.0)
        else:
            jb_pvals.append(1.0)

    is_heavy_tailed = _frac(np.array(jb_pvals) < 0.01) > 0.25

    skew_abs = np.abs(np.asarray(skews, dtype=float))
    kurt = np.asarray(kurts, dtype=float)
    std = np.asarray(stds, dtype=float)

    high_skew_fraction = _frac(skew_abs > 2.0)
    heavy_tails_fraction = _frac(kurt > 6.0)

    # longest NaN run proxy
    max_nan_run = _longest_nan_run(x)
    nan_run_ratio = float(max_nan_run / max(1, T))

    med_std = _nanmedian(std)
    max_std = float(np.nanmax(std)) if np.isfinite(np.nanmax(std)) else 0.0
    scale_heterogeneity = float(max_std / (med_std + 1e-8)) if max_std > 0 else 1.0

    # Log decision
    log_recommend_per_channel: list[bool] = []
    for i in range(D):
        sk = float(skews[i])
        ku = float(kurts[i])
        sd = float(stds[i])
        mu = float(np.nanmean(x[:, i]))
        mn = float(np.nanmin(x[:, i])) if np.any(~np.isnan(x[:, i])) else 0.0
        mostly_positive = mn > -1e-6

        recommend = _should_log_transform(sk, ku)
        recommend = recommend or (sd > 0 and mostly_positive and (mu > 10.0 * sd))
        recommend = recommend or (scale_heterogeneity > 8.0 and mostly_positive)
        log_recommend_per_channel.append(bool(recommend))

    log_fraction = float(np.mean(log_recommend_per_channel)) if D > 0 else 0.0
    log_score = (
        1.2 * log_fraction
        + 0.6 * high_skew_fraction
        + 0.6 * heavy_tails_fraction
        + 0.2 * float(scale_heterogeneity > 6.0)
        - 0.4 * float(missing_rate > 0.45)
    )
    use_log = log_score > 0.75
    flags = log_recommend_per_channel if use_log else [False] * D

    extreme_ratio = float(
        np.nanmean(np.any(np.abs(centered(x, means)) > 6.0 * stds, axis=0))
    )
    strong_periods = len({int(p) for p in periods if (p is not None and p > 1)})

    stats: dict[str, Any] = {
        "T": T,
        "D": D,
        "missing_rate": float(missing_rate),
        "nan_run_ratio": float(nan_run_ratio),
        "med_flatness": float(med_flat),
        "med_snr": float(med_snr),
        "med_pacf": float(med_pacf),
        "is_autoregressive": bool(is_autoregressive),
        "seasonal_fraction": (
            float(np.mean(seasonal_flags)) if len(seasonal_flags) else 0.0
        ),
        "strong_periods": int(strong_periods),
        "extreme_ratio": float(extreme_ratio),
        "is_heavy_tailed": bool(is_heavy_tailed),
        "heavy_tails_fraction": float(heavy_tails_fraction),
        "high_skew_fraction": float(high_skew_fraction),
        "scale_heterogeneity": float(scale_heterogeneity),
        "log_fraction_recommended": float(log_fraction),
        "log_score": float(log_score),
        "dominant_period": (
            int(round(np.nanmedian([p for p in periods if p is not None and p > 1])))
            if any(p is not None and p > 1 for p in periods)
            else 7
        ),
    }

    return stats, use_log, flags


def select_methods(handler: TimeSeriesHandler, stats: dict[str, Any]) -> str:
    """Apply initial method choices and return the signal category for reporting."""
    archetype = "heuristic_robust"

    if (
        stats["missing_rate"] < 0.02
        and stats["med_flatness"] > 0.80
        and stats["med_snr"] > 3.0
        and not stats["is_heavy_tailed"]
    ):
        archetype = "clean_high_quality"
        handler.filter_method, handler.apply_filter = "none", False
        handler.impute_method = "none" if stats["missing_rate"] == 0 else "interpolate"
        handler.outlier_method, handler.outlier_threshold = "zscore", 3.5

    elif (
        (stats["med_pacf"] > 0.7 or stats["is_autoregressive"])
        and stats["med_snr"] < 2.2
        and stats["seasonal_fraction"] < 0.4
    ):
        archetype = "noisy_autoregressive"
        handler.filter_method, handler.apply_filter = "savgol", True
        handler.impute_method = (
            "interpolate"
            if (stats["missing_rate"] < 0.12 and stats["nan_run_ratio"] < 0.05)
            else "saits"
        )
        handler.outlier_method = "mad"
        handler.outlier_threshold = float(
            3.3
            + 1.0 * stats["high_skew_fraction"]
            + 0.6 * stats["heavy_tails_fraction"]
        )

    elif stats["missing_rate"] > 0.30 and (
        (stats["med_pacf"] < 0.35 and not stats["is_autoregressive"])
        or stats["nan_run_ratio"] > 0.08
    ):
        archetype = "sparse_irregular"
        handler.filter_method, handler.apply_filter = "none", False
        handler.impute_method = "saits" if stats["missing_rate"] < 0.70 else "ffill"
        handler.outlier_method, handler.outlier_threshold = "mad", 4.5

    elif (
        stats["extreme_ratio"] > 0.10
        or stats["heavy_tails_fraction"] > 0.45
        or stats["is_heavy_tailed"]
    ):
        archetype = "heavy_tailed_outliers"
        handler.filter_method, handler.apply_filter = (
            ("ssa", True) if stats["D"] <= 64 else ("savgol", True)
        )
        handler.impute_method = "iterative" if stats["missing_rate"] < 0.15 else "saits"
        handler.outlier_method = "mad"
        handler.outlier_threshold = float(
            4.6
            + 1.5 * stats["heavy_tails_fraction"]
            + 0.5 * stats["high_skew_fraction"]
        )
        handler.scaling_method = "box_cox"

    else:
        # Filtering
        if stats["T"] < 200:
            handler.filter_method, handler.apply_filter = "none", False
        else:
            if stats["strong_periods"] >= 1 and stats["missing_rate"] < 0.2:
                handler.filter_method, handler.apply_filter = "stl", True
            elif stats["heavy_tails_fraction"] > 0.3 or stats["med_snr"] < 1.0:
                handler.filter_method, handler.apply_filter = "ssa", True
            elif stats["missing_rate"] > 0.25 and stats["T"] > 400:
                handler.filter_method, handler.apply_filter = "kalman", True
            elif stats["med_flatness"] < 0.45 and stats["T"] > 800:
                handler.filter_method, handler.apply_filter = "savgol", True
            elif stats["med_snr"] < 1.6:
                handler.filter_method, handler.apply_filter = "wiener", True
            else:
                handler.filter_method, handler.apply_filter = "none", False

        # Imputation
        if stats["missing_rate"] == 0:
            handler.impute_method = "none"
        elif stats["missing_rate"] < 0.08 and stats["nan_run_ratio"] < 0.03:
            handler.impute_method = "interpolate" if stats["med_pacf"] > 0.55 else "knn"
        elif stats["missing_rate"] < 0.25:
            handler.impute_method = (
                "saits"
                if (stats["nan_run_ratio"] > 0.06 or stats["D"] >= 5)
                else "iterative"
            )
        else:
            handler.impute_method = "saits"

        # Outlier method
        if (
            stats["heavy_tails_fraction"] > 0.35
            or stats["high_skew_fraction"] > 0.4
            or stats["is_heavy_tailed"]
        ):
            handler.outlier_method = "mad"
        elif (
            handler.available_methods.get("tranad", False)
            and stats["T"] > 2000
            and stats["D"] <= 64
        ):
            handler.outlier_method = "tranad"
        elif handler.available_methods.get("ecod", False) and stats["D"] > 8:
            handler.outlier_method = "ecod"
        elif stats["T"] > 4000 and stats["missing_rate"] < 0.12:
            handler.outlier_method = "isolation_forest"
        else:
            handler.outlier_method = "lof" if stats["D"] > 6 else "zscore"

        base = 3.6
        base += 1.0 * stats["high_skew_fraction"]
        base += 1.0 * stats["heavy_tails_fraction"]
        base += 1.2 if stats["extreme_ratio"] > 0.07 else 0.0
        base += 0.3 if handler.impute_method == "saits" else 0.0
        handler.outlier_threshold = float(base)

    return archetype
