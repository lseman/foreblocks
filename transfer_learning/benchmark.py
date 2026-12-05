# -*- coding: utf-8 -*-
"""
Reusable NumPy → NeuralForecast Benchmark

- Input: np.ndarray [T, N] (rows=time, cols=series)
- Handles: NaN forward-fill, train-only detrend/normalize, long-format building
- Uses: NeuralForecast cross_validation
- Reports: metrics on normalized space AND original scale (with proper inverse transform)
- Extras: model factory for n_series-aware models, nice summaries + LaTeX table,
  critical difference diagram from per-window RMSE
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from lightning.pytorch.callbacks import Callback as _LightningCallback
except ImportError:
    from pytorch_lightning.callbacks import Callback as _LightningCallback


class _BenchmarkTimingCallback(_LightningCallback):
    """Accumulate trainer fit and prediction wall time across CV windows."""

    def __init__(self) -> None:
        super().__init__()
        self.training_seconds = 0.0
        self.inference_seconds = 0.0
        self._training_started_at: Optional[float] = None
        self._inference_started_at: Optional[float] = None

    def __deepcopy__(self, memo):
        # NeuralForecast may clone models between CV windows. All clones must
        # report into the same accumulator used by the benchmark.
        return self

    def on_train_start(self, trainer, pl_module) -> None:
        self._training_started_at = time.perf_counter()

    def on_train_end(self, trainer, pl_module) -> None:
        if self._training_started_at is not None:
            self.training_seconds += time.perf_counter() - self._training_started_at
            self._training_started_at = None

    def on_predict_start(self, trainer, pl_module) -> None:
        self._inference_started_at = time.perf_counter()

    def on_predict_end(self, trainer, pl_module) -> None:
        if self._inference_started_at is not None:
            self.inference_seconds += (
                time.perf_counter() - self._inference_started_at
            )
            self._inference_started_at = None

# Statistical model backends (optional)
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX
    from statsmodels.tsa.vector_ar.var_model import VAR as _VAR

    _HAS_STATSMODELS = True
except ImportError:
    _HAS_STATSMODELS = False

try:
    from pmdarima import auto_arima as _auto_arima

    _HAS_PMDARIMA = True
except ImportError:
    _HAS_PMDARIMA = False

# Custom optimized ARIMA (foretools) — preferred over statsmodels for ARIMA/SARIMA
_FORETOOLS_ARIMA = None
try:
    import pathlib as _pathlib
    import sys as _sys

    _foretools_src = str(_pathlib.Path(__file__).parent.parent.parent / "src")
    if _foretools_src not in _sys.path:
        _sys.path.insert(0, _foretools_src)
    import foretools.arima.arima as _FORETOOLS_ARIMA
    from foretools.arima.arima import (
        AutoConfig as _AutoConfig,
    )
    from foretools.arima.arima import (
        SarimaxScratch as _SarimaxScratch,
    )
    from foretools.arima.arima import (
        SarimaxSpec as _SarimaxSpec,
    )
    from foretools.arima.arima import (
        auto_sarimax_stepwise as _auto_sarimax_stepwise,
    )

    _HAS_FORETOOLS_ARIMA = True
except Exception:
    _HAS_FORETOOLS_ARIMA = False

# NeuralForecast
from neuralforecast import NeuralForecast
from neuralforecast.models import (
    GRU,
    LSTM,
    NBEATS,
    NHITS,
    TCN,
    TFT,
    BiTCN,
    DeepAR,
    FEDformer,
    Informer,
    NBEATSx,
    PatchTST,
    TiDE,
    TimesNet,
)

# Metric helpers
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

# CD diagram deps (optional)
try:
    import scikit_posthocs as sp
    from scipy.stats import friedmanchisquare, studentized_range

    _HAS_POSTHOCS = True
except Exception:
    _HAS_POSTHOCS = False

# Try newer models if available in your install
try:
    from neuralforecast.models import (
        Autoformer,
        StemGNN,
        TimeMixer,
        TimeXer,
        VanillaTransformer,
        iTransformer,
    )

    _NEW_MODELS = [
        Autoformer,
        VanillaTransformer,
        iTransformer,
        TimeMixer,
        TimeXer,
        StemGNN,
    ]
except Exception:
    _NEW_MODELS = []

warnings.filterwarnings("ignore")

BENCHMARK_BUILD = "custom-arima-require-jax-2026-07-07"


def _ffill_numpy_colwise(arr: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(arr)
    df_ffill = df.ffill(axis=0)
    return df_ffill.to_numpy()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0 or len(y_pred) == 0:
        return {"RMSE": np.nan, "MSE": np.nan, "MAE": np.nan, "MAPE": np.nan}
    mse_v = mean_squared_error(y_true, y_pred)
    rmse_v = float(np.sqrt(mse_v))
    mae_v = mean_absolute_error(y_true, y_pred)
    try:
        mape_v = mean_absolute_percentage_error(y_true, y_pred) * 100.0
    except Exception:
        mape_v = np.nan
    return {
        "RMSE": rmse_v,
        "MSE": float(mse_v),
        "MAE": float(mae_v),
        "MAPE": float(mape_v),
    }


def _find_cliques(
    avg_ranks: pd.Series,
    nemenyi_pvalues: pd.DataFrame,
    alpha: float,
) -> List[Tuple[float, float]]:
    models = avg_ranks.sort_values().index.tolist()
    ranks = avg_ranks.loc[models].values.astype(float)
    K = len(models)

    not_sig = np.ones((K, K), dtype=bool)
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            mi, mj = models[i], models[j]
            not_sig[i, j] = bool(nemenyi_pvalues.loc[mi, mj] > alpha)

    segments: List[Tuple[int, int]] = []
    for i in range(K):
        for j in range(i + 1, K):
            ok = True
            for a in range(i, j + 1):
                for b in range(a + 1, j + 1):
                    if not not_sig[a, b]:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                segments.append((i, j))

    maximal: List[Tuple[int, int]] = []
    for i, j in segments:
        is_subset = False
        for i2, j2 in segments:
            if (i2 <= i and j <= j2) and (i2 < i or j < j2):
                is_subset = True
                break
        if not is_subset:
            maximal.append((i, j))

    out: List[Tuple[float, float]] = [
        (float(ranks[i]), float(ranks[j])) for i, j in maximal
    ]
    out.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    return out


def _plot_cd_diagram(
    ranks_df: pd.DataFrame,
    alpha: float = 0.05,
    title: str = "Critical Difference Diagram",
    figsize: Tuple[float, float] = (10, 4),
    save_path: Optional[str] = None,
) -> plt.Figure:
    if not _HAS_POSTHOCS:
        raise ImportError(
            "scikit-posthocs + scipy required. Install: pip install scikit-posthocs scipy"
        )

    N, K = ranks_df.shape
    model_names = list(ranks_df.columns)

    ranks = ranks_df.rank(axis=1, method="average", ascending=True)
    avg_ranks = ranks.mean(axis=0).sort_values(ascending=True)

    stat, p_value = friedmanchisquare(*[ranks_df[c].values for c in model_names])

    nemenyi = sp.posthoc_nemenyi_friedman(ranks_df.values)
    nemenyi.index = model_names
    nemenyi.columns = model_names

    df = max(1, (K - 1) * (N - 1))
    q_alpha = float(studentized_range.ppf(1 - alpha, K, df))
    cd = q_alpha * np.sqrt(K * (K + 1) / (6.0 * N))

    fig, ax = plt.subplots(figsize=figsize)
    lowv, highv = 1.0, float(K)
    ax.set_xlim(lowv - 0.5, highv + 0.5)
    ax.set_ylim(0.0, 1.0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.get_yaxis().set_visible(False)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", direction="out", pad=5)
    ax.set_xticks(range(1, K + 1))
    ax.set_xlabel("Average Rank (lower is better)", fontsize=11)

    axis_y = 0.70
    ax.hlines(axis_y, lowv, highv, color="black", linewidth=1.4)
    for i in range(1, K + 1):
        ax.vlines(i, axis_y - 0.02, axis_y + 0.02, color="black", linewidth=1.2)

    cd_y = 0.86
    cd_start = lowv
    cd_end = min(highv, lowv + cd)
    ax.hlines(cd_y, cd_start, cd_end, color="black", linewidth=2)
    ax.vlines(cd_start, cd_y - 0.02, cd_y + 0.02, color="black", linewidth=2)
    ax.vlines(cd_end, cd_y - 0.02, cd_y + 0.02, color="black", linewidth=2)
    ax.text(
        (cd_start + cd_end) / 2,
        cd_y + 0.04,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

    sorted_models = avg_ranks.index.tolist()
    sorted_vals = avg_ranks.values.astype(float)
    half = (K + 1) // 2
    left_models, left_vals = sorted_models[:half], sorted_vals[:half]
    right_models, right_vals = sorted_models[half:], sorted_vals[half:]

    text_y_left = np.linspace(0.56, 0.12, len(left_models)) if left_models else []
    text_y_right = np.linspace(0.56, 0.12, len(right_models)) if right_models else []

    for y, m, r in zip(text_y_left, left_models, left_vals):
        ax.plot([r, r], [axis_y, y], "k-", linewidth=0.8)
        ax.plot([r, lowv - 0.30], [y, y], "k-", linewidth=0.8)
        ax.text(lowv - 0.35, y, f"{m} ({r:.2f})", ha="right", va="center", fontsize=9)
        ax.plot(r, axis_y, "ko", markersize=5)

    for y, m, r in zip(text_y_right, right_models, right_vals):
        ax.plot([r, r], [axis_y, y], "k-", linewidth=0.8)
        ax.plot([r, highv + 0.30], [y, y], "k-", linewidth=0.8)
        ax.text(highv + 0.35, y, f"({r:.2f}) {m}", ha="left", va="center", fontsize=9)
        ax.plot(r, axis_y, "ko", markersize=5)

    clique_y = axis_y - 0.09
    cliques = _find_cliques(avg_ranks, nemenyi, alpha)
    for start_r, end_r in cliques:
        ax.hlines(clique_y, start_r, end_r, color="red", linewidth=3, alpha=0.7)
        clique_y -= 0.06

    ax.set_title(f"{title}\n(Friedman p={p_value:.4g})", fontsize=12, pad=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


@dataclass
class NPTimeseriesNFBenchmark:
    # Core data
    time_series_original: np.ndarray  # [T, N]
    series_names: Optional[List[str]] = None  # len N (optional)
    start_date: str = "2018-01-01"
    freq: str = "D"

    # Split & modeling
    data_split: float = 0.2  # fraction for test
    input_size: int = 50  # lookback
    horizon: int = 5  # forecast horizon
    max_steps: int = 100  # epochs per model
    early_stop_patience_steps: int = 0
    val_size: Optional[int] = None  # None -> auto (horizon if early-stop enabled)

    # Transforms
    normalize: bool = False
    detrend: bool = False

    # Internals (filled during build)
    _T: int = field(init=False, default=0)
    _N: int = field(init=False, default=0)
    _split_point: int = field(init=False, default=0)
    _date_index: Optional[pd.DatetimeIndex] = field(init=False, default=None)
    _ds_to_tidx: Optional[pd.Series] = field(init=False, default=None)
    _norm_params: Dict[str, Dict[str, object]] = field(init=False, default_factory=dict)
    _params_df: Optional[pd.DataFrame] = field(init=False, default=None)

    # DataFrames on both spaces
    _df_norm_full: Optional[pd.DataFrame] = field(
        init=False, default=None
    )  # long: [unique_id, ds, y] (normalized)
    _df_orig_full: Optional[pd.DataFrame] = field(
        init=False, default=None
    )  # long: [unique_id, ds, y] (original)

    # Splits (long)
    _train_df: Optional[pd.DataFrame] = field(init=False, default=None)
    _test_df: Optional[pd.DataFrame] = field(init=False, default=None)

    # Results
    metrics_normalized: Optional[pd.DataFrame] = field(init=False, default=None)
    metrics_original: Optional[pd.DataFrame] = field(init=False, default=None)
    _per_window_rmse_norm: Optional[pd.DataFrame] = field(init=False, default=None)
    _per_window_rmse_orig: Optional[pd.DataFrame] = field(init=False, default=None)

    # Models that require n_series arg
    MODELS_REQUIRE_NSERIES: Tuple[str, ...] = (
        "iTransformer",
        "TimeMixer",
        "TimeXer",
        "StemGNN",
    )

    def __post_init__(self):
        self._prepare_data()

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────
    def run(
        self,
        models: Optional[Sequence[Tuple[type, str]]] = None,
        step_size: Optional[int] = None,
        refit: bool | int = False,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Trains/evaluates all models with NeuralForecast cross_validation.
        Returns (metrics_normalized_df, metrics_original_df)
        """
        if models is None:
            models = self.default_models()

        step_size = int(step_size or self.horizon)
        if step_size <= 0:
            raise ValueError("step_size must be > 0")

        # Dicts for row-wise assembly
        m_norm: Dict[str, Dict[str, float]] = {}
        m_orig: Dict[str, Dict[str, float]] = {}
        per_win_rmse_norm: Dict[str, Dict[str, float]] = {}
        per_win_rmse_orig: Dict[str, Dict[str, float]] = {}
        ml_diagnostics: Dict[str, Dict[str, object]] = {}

        # Full DF (train + test) on normalized space
        full_df = pd.concat([self._train_df, self._test_df], ignore_index=True)
        # Test length per series
        test_len = len(
            self._test_df[self._test_df["unique_id"] == self.series_names[0]]
        )
        # Align window count with requested step_size.
        n_windows = max(1, (test_len - self.horizon) // step_size + 1)

        for ModelClass, model_name in models:
            if verbose:
                print(f"▶ {model_name} ... ", end="", flush=True)

            try:
                start = time.time()
                timing = _BenchmarkTimingCallback()
                model = self._make_model(
                    ModelClass, model_name, timing_callback=timing
                )
                nf = NeuralForecast(models=[model], freq=self.freq)

                cv_kwargs = dict(
                    df=full_df,
                    n_windows=n_windows,
                    step_size=step_size,
                    refit=refit,
                )
                val_size_eff = self._resolve_val_size()
                if val_size_eff > 0:
                    cv_kwargs["val_size"] = val_size_eff
                try:
                    cv_df = nf.cross_validation(**cv_kwargs)
                except TypeError:
                    cv_kwargs.pop("val_size", None)
                    cv_df = nf.cross_validation(**cv_kwargs)
                elapsed = time.time() - start
                ml_diagnostics[model_name] = {
                    "windows": int(n_windows),
                    "horizon": int(self.horizon),
                    "step_size": int(step_size),
                    "refit": refit,
                    "context_size": int(self.input_size),
                    "first_pred_ds": str(cv_df["ds"].min()) if "ds" in cv_df else "",
                    "last_pred_ds": str(cv_df["ds"].max()) if "ds" in cv_df else "",
                    "first_cutoff": str(cv_df["cutoff"].min())
                    if "cutoff" in cv_df
                    else "",
                    "last_cutoff": str(cv_df["cutoff"].max())
                    if "cutoff" in cv_df
                    else "",
                    "n_points": int(len(cv_df)),
                }

                # Predictions on normalized space
                y_true_norm = cv_df["y"].to_numpy(dtype=np.float32)
                y_pred_norm = cv_df[model_name].to_numpy(dtype=np.float32)
                m_norm_row = _metrics(y_true_norm, y_pred_norm)
                m_norm_row.update({
                    "Time": elapsed,
                    "Training_Time": timing.training_seconds,
                    "Inference_Time": timing.inference_seconds,
                    "N_Points": len(y_true_norm),
                })
                m_norm[model_name] = m_norm_row
                if "cutoff" in cv_df.columns:
                    g_norm = (
                        cv_df
                        .assign(
                            y_true=cv_df["y"].astype(np.float64),
                            y_pred=cv_df[model_name].astype(np.float64),
                        )
                        .groupby("cutoff", sort=True)
                        .apply(
                            lambda d: float(
                                np.sqrt(mean_squared_error(d["y_true"], d["y_pred"]))
                            )
                        )
                    )
                    per_win_rmse_norm[model_name] = {
                        str(k): float(v) for k, v in g_norm.items()
                    }
                else:
                    per_win_rmse_norm[model_name] = {}

                # Compute original-scale metrics:
                # 1) denormalize predictions per (unique_id, ds)
                # 2) fetch original y_true via merge with _df_orig_full
                cv_core = cv_df[["unique_id", "ds"]].copy()
                if "cutoff" in cv_df.columns:
                    cv_core["cutoff"] = cv_df["cutoff"].to_numpy()
                cv_core["y_pred_norm"] = y_pred_norm

                # Denormalize vectorized (faster and less notebook overhead)
                cv_core["y_pred_orig"] = self._denorm_vectorized(
                    unique_id=cv_core["unique_id"],
                    ds=cv_core["ds"],
                    y_pred_norm=cv_core["y_pred_norm"],
                )

                # Now attach original y_true using ds+uid
                orig_map = self._df_orig_full[["unique_id", "ds", "y"]].rename(
                    columns={"y": "y_true_orig"}
                )
                join_df = cv_core.merge(orig_map, on=["unique_id", "ds"], how="left")

                y_true_orig = join_df["y_true_orig"].to_numpy(dtype=np.float32)
                y_pred_orig = join_df["y_pred_orig"].to_numpy(dtype=np.float32)

                # Keep only finite
                ok = np.isfinite(y_true_orig) & np.isfinite(y_pred_orig)
                m_orig_row = _metrics(y_true_orig[ok], y_pred_orig[ok])
                m_orig_row.update({
                    "Time": elapsed,
                    "Training_Time": timing.training_seconds,
                    "Inference_Time": timing.inference_seconds,
                    "N_Points": int(ok.sum()),
                })
                m_orig[model_name] = m_orig_row
                if "cutoff" in join_df.columns:
                    d_ok = join_df.loc[ok].copy()
                    if not d_ok.empty:
                        g_orig = (
                            d_ok
                            .assign(
                                y_true=d_ok["y_true_orig"].astype(np.float64),
                                y_pred=d_ok["y_pred_orig"].astype(np.float64),
                            )
                            .groupby("cutoff", sort=True)
                            .apply(
                                lambda d: float(
                                    np.sqrt(
                                        mean_squared_error(d["y_true"], d["y_pred"])
                                    )
                                )
                            )
                        )
                        per_win_rmse_orig[model_name] = {
                            str(k): float(v) for k, v in g_orig.items()
                        }
                    else:
                        per_win_rmse_orig[model_name] = {}
                else:
                    per_win_rmse_orig[model_name] = {}

                if verbose:
                    print(f"ok ({elapsed:.1f}s, {int(ok.sum())} pts)")

            except Exception as e:
                if verbose:
                    print(f"error: {str(e)[:180]}")
                # Mark NaNs to keep the table shape stable
                m_norm[model_name] = {
                    "RMSE": np.nan,
                    "MSE": np.nan,
                    "MAE": np.nan,
                    "MAPE": np.nan,
                    "Time": np.nan,
                    "Training_Time": np.nan,
                    "Inference_Time": np.nan,
                    "N_Points": 0,
                }
                m_orig[model_name] = {
                    "RMSE": np.nan,
                    "MSE": np.nan,
                    "MAE": np.nan,
                    "MAPE": np.nan,
                    "Time": np.nan,
                    "Training_Time": np.nan,
                    "Inference_Time": np.nan,
                    "N_Points": 0,
                }
                per_win_rmse_norm[model_name] = {}
                per_win_rmse_orig[model_name] = {}
                ml_diagnostics[model_name] = {
                    "windows": int(n_windows),
                    "horizon": int(self.horizon),
                    "step_size": int(step_size),
                    "refit": refit,
                    "context_size": int(self.input_size),
                    "first_pred_ds": "",
                    "last_pred_ds": "",
                    "first_cutoff": "",
                    "last_cutoff": "",
                    "n_points": 0,
                }

        self.metrics_normalized = pd.DataFrame(m_norm).T
        self.metrics_original = pd.DataFrame(m_orig).T
        self._per_window_rmse_norm = pd.DataFrame(per_win_rmse_norm).sort_index()
        self._per_window_rmse_orig = pd.DataFrame(per_win_rmse_orig).sort_index()

        # Nice ordering
        self.metrics_normalized = self.metrics_normalized.sort_values("MSE")
        self.metrics_original = self.metrics_original.sort_values("MSE")
        self.ml_diagnostics = pd.DataFrame(ml_diagnostics).T
        return self.metrics_normalized, self.metrics_original

    def run_statistical_baselines(
        self,
        models: Optional[List[str]] = None,
        arima_order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 0, 1, 7),
        use_auto_arima: bool = False,
        step_size: Optional[int] = None,
        refit: bool | int = False,
        context_size: Optional[int] = None,
        require_custom_arima: bool = True,
        require_jax_arima: bool = True,
        allow_statsmodels_fallback: bool = False,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Evaluate statistical baselines (ARIMA / ARIMAX / SARIMA / VAR) using rolling-window CV.

        Window structure matches the NeuralForecast cross_validation exactly:
        - Expanding window (train grows by ``step_size`` each fold)
        - Same ``n_windows`` and ``step_size`` as the NF run

        Models
        ------
        ARIMA  — univariate SARIMAX(p,d,q) fit independently per series.
        ARIMAX — ARIMA plus peer series as exogenous variables. Future exog is
                 persistence-filled from the latest observed context value, not
                 read from the test horizon.
        SARIMA — univariate SARIMAX(p,d,q)(P,D,Q,s) with seasonal component.
        VAR    — Vector Autoregression fit jointly on all series.

        Parameters
        ----------
        models:
            Subset of ``["ARIMA", "ARIMAX", "SARIMA", "VAR"]``. Defaults to
            ``["ARIMA", "SARIMA", "VAR"]``.
        arima_order:
            ``(p, d, q)`` for ARIMA/SARIMA.  ``p`` is also used as the VAR
            lag order.
        seasonal_order:
            ``(P, D, Q, s)`` seasonal component for SARIMA.
        use_auto_arima:
            If True and pmdarima is installed, use ``auto_arima`` to select the
            best ``(p,d,q)`` per series on the first training window; that order
            is reused for all subsequent windows (for speed).
        require_custom_arima:
            If True, ARIMA/SARIMA must use the custom foretools backend.
        require_jax_arima:
            If True, custom ARIMA/SARIMA must complete with JAX autodiff.
        allow_statsmodels_fallback:
            If True, failed custom ARIMA/SARIMA windows may fall back to
            statsmodels. Defaults to False so backend problems are visible.
        step_size:
            Window advance step.  Defaults to ``self.horizon``.
        refit:
            Match NeuralForecast cross_validation semantics. If False, fit
            ARIMA/SARIMA once at the first cutoff and reuse parameters for all
            windows. If True, refit every window. If a positive integer, refit
            every ``refit`` windows.
        context_size:
            Number of latest observations visible when forecasting each block.
            Defaults to ``self.input_size`` so statistical baselines match the
            seq2seq ``input_size -> horizon`` setup.
        verbose:
            Print per-model progress.
        """
        if models is None:
            models = ["ARIMA", "SARIMA", "VAR"]
        arima_like = any(m in {"ARIMA", "ARIMAX", "SARIMA"} for m in models)
        if require_custom_arima and arima_like and not _HAS_FORETOOLS_ARIMA:
            raise ImportError(
                "Custom foretools ARIMA/SARIMA is required but could not be imported."
            )
        if require_jax_arima and arima_like:
            has_jax = bool(
                _HAS_FORETOOLS_ARIMA and getattr(_FORETOOLS_ARIMA, "_HAS_JAX", False)
            )
            if not has_jax:
                err = getattr(_FORETOOLS_ARIMA, "_JAX_IMPORT_ERROR", None)
                raise ImportError(
                    "JAX is required for ARIMA/SARIMA benchmarking but foretools "
                    f"did not import it. Import error: {err!r}"
                )
        needs_statsmodels = (
            "VAR" in models
            or allow_statsmodels_fallback
            or (arima_like and not require_custom_arima and not _HAS_FORETOOLS_ARIMA)
        )
        if needs_statsmodels and not _HAS_STATSMODELS:
            raise ImportError(
                "statsmodels is required for VAR or statsmodels ARIMA fallback. "
                "Install with: pip install statsmodels"
            )

        step_size = int(step_size or self.horizon)
        if step_size <= 0:
            raise ValueError("step_size must be > 0")
        context_size = int(context_size or self.input_size)
        if context_size <= 0:
            raise ValueError("context_size must be > 0")

        # -- build per-series numpy arrays in normalized space ------------------
        norm_arr: Dict[str, np.ndarray] = {}
        orig_arr: Dict[str, np.ndarray] = {}
        dates_arr: np.ndarray = self._date_index.to_numpy()  # type: ignore[union-attr]

        for name in self.series_names:
            n_row = self._df_norm_full[
                self._df_norm_full["unique_id"] == name
            ].sort_values("ds")
            o_row = self._df_orig_full[
                self._df_orig_full["unique_id"] == name
            ].sort_values("ds")
            norm_arr[name] = n_row["y"].to_numpy(dtype=np.float64)
            orig_arr[name] = o_row["y"].to_numpy(dtype=np.float64)

        T = self._T
        sp = self._split_point
        h = self.horizon

        test_len = T - sp
        n_windows = max(1, (test_len - h) // step_size + 1)
        first_cutoff = T - h - step_size * (n_windows - 1)
        cutoffs = [first_cutoff + i * step_size for i in range(n_windows)]
        first_pred_ds = str(dates_arr[cutoffs[0]]) if cutoffs else ""
        last_pred_ds = (
            str(dates_arr[min(cutoffs[-1] + h, T) - 1]) if cutoffs else ""
        )

        m_norm: Dict[str, Dict[str, float]] = {}
        m_orig: Dict[str, Dict[str, float]] = {}
        per_win_rmse_norm: Dict[str, Dict[str, float]] = {}
        per_win_rmse_orig: Dict[str, Dict[str, float]] = {}
        stat_diagnostics: Dict[str, Dict[str, object]] = {}

        for model_name in models:
            if verbose:
                print(f"▶ {model_name} ... ", end="", flush=True)

            is_var = model_name == "VAR"
            use_exog = model_name == "ARIMAX"
            use_seasonal = model_name == "SARIMA"

            try:
                t0 = time.time()
                training_seconds = 0.0
                inference_seconds = 0.0
                self._stat_exc_logged = False  # reset per-model error log flag
                all_y_true_norm: List[np.ndarray] = []
                all_y_pred_norm: List[np.ndarray] = []
                all_y_true_orig: List[np.ndarray] = []
                all_y_pred_orig: List[np.ndarray] = []
                win_rmse_norm: Dict[str, float] = {}
                win_rmse_orig: Dict[str, float] = {}
                foretools_init_params: Dict[str, np.ndarray] = {}
                foretools_models: Dict[str, object] = {}
                diag: Dict[str, object] = {
                    "windows": int(len(cutoffs)),
                    "horizon": int(h),
                    "step_size": int(step_size),
                    "forecast_mode": "direct_horizon_blocks",
                    "refit": refit,
                    "context_size": int(context_size),
                    "first_cut_idx": int(cutoffs[0]) if cutoffs else None,
                    "last_cut_idx": int(cutoffs[-1]) if cutoffs else None,
                    "first_pred_ds": first_pred_ds,
                    "last_pred_ds": last_pred_ds,
                    "exog_policy": "peer_series_persistence" if use_exog else "",
                    "exog_cols": max(0, len(self.series_names) - 1) if use_exog else 0,
                    "foretools_fits": 0,
                    "statsmodels_fits": 0,
                    "statsmodels_fallbacks": 0,
                    "jax_fits": 0,
                    "jax_failures": 0,
                    "last_jax_error": "",
                    "warm_started_fits": 0,
                    "failed_windows": 0,
                    "backend": "VAR" if is_var else "foretools",
                }

                # auto_arima order selection on first train window (ARIMA/SARIMA only)
                fitted_orders: Dict[str, Tuple[int, int, int]] = {}
                if not is_var:
                    if use_auto_arima and (_HAS_FORETOOLS_ARIMA or _HAS_PMDARIMA):
                        for name in self.series_names:
                            y_trn = norm_arr[name][:sp]
                            fit_started = time.perf_counter()
                            try:
                                if _HAS_FORETOOLS_ARIMA:
                                    s_period = (
                                        int(seasonal_order[3]) if use_seasonal else 1
                                    )
                                    cfg = _AutoConfig(
                                        p_max=3,
                                        q_max=3,
                                        P_max=int(seasonal_order[0])
                                        if use_seasonal
                                        else 0,
                                        Q_max=int(seasonal_order[2])
                                        if use_seasonal
                                        else 0,
                                        D_max=int(seasonal_order[1])
                                        if use_seasonal
                                        else 0,
                                        d_max=2,
                                        seasonal_period=s_period,
                                    )
                                    fit_auto = _auto_sarimax_stepwise(
                                        y_trn, seasonal_period=s_period, cfg=cfg
                                    )
                                    fitted_orders[name] = fit_auto.spec.order
                                else:
                                    m_kws: Dict = dict(
                                        information_criterion="aicc",
                                        stepwise=True,
                                        suppress_warnings=True,
                                        error_action="ignore",
                                    )
                                    if use_seasonal:
                                        m_kws.update(
                                            seasonal=True,
                                            m=int(seasonal_order[3]),
                                            max_P=int(seasonal_order[0]),
                                            max_Q=int(seasonal_order[2]),
                                            D=int(seasonal_order[1]),
                                        )
                                    else:
                                        m_kws["seasonal"] = False
                                    fit_auto = _auto_arima(y_trn, **m_kws)
                                    fitted_orders[name] = fit_auto.order
                            except Exception:
                                fitted_orders[name] = arima_order
                            finally:
                                training_seconds += (
                                    time.perf_counter() - fit_started
                                )
                    else:
                        for name in self.series_names:
                            fitted_orders[name] = arima_order

                def _should_refit(window_idx: int, name: str) -> bool:
                    if name not in foretools_models:
                        return True
                    if refit is True:
                        return True
                    if isinstance(refit, int) and not isinstance(refit, bool) and refit > 0:
                        return window_idx % int(refit) == 0
                    return False

                for window_idx, cut_idx in enumerate(cutoffs):
                    cut_date = str(dates_arr[cut_idx - 1])
                    end_idx = min(cut_idx + h, T)
                    actual_h = end_idx - cut_idx

                    win_y_true_norm: List[np.ndarray] = []
                    win_y_pred_norm: List[np.ndarray] = []
                    win_y_true_orig: List[np.ndarray] = []
                    win_y_pred_orig: List[np.ndarray] = []

                    pred_ds = pd.DatetimeIndex(dates_arr[cut_idx:end_idx])

                    if is_var:
                        # ── VAR: joint multivariate model, no oracle leakage ──
                        var_data_trn = np.column_stack([
                            norm_arr[n][:cut_idx] for n in self.series_names
                        ])
                        try:
                            fit_started = time.perf_counter()
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                var_fit = _VAR(var_data_trn).fit(
                                    maxlags=arima_order[0], ic=None, trend="c"
                                )
                            training_seconds += time.perf_counter() - fit_started
                            diag["statsmodels_fits"] = int(diag["statsmodels_fits"]) + 1
                            lag_k = var_fit.k_ar
                            inference_started = time.perf_counter()
                            fc_matrix = var_fit.forecast(
                                var_data_trn[-lag_k:], steps=actual_h
                            )  # [actual_h, N]
                            inference_seconds += (
                                time.perf_counter() - inference_started
                            )
                            for i, name in enumerate(self.series_names):
                                y_pred_norm_i = fc_matrix[:, i]
                                y_pred_orig_i = self._denorm_vectorized(
                                    unique_id=pd.Series([name] * actual_h),
                                    ds=pd.Series(pred_ds),
                                    y_pred_norm=pd.Series(y_pred_norm_i),
                                ).astype(np.float64)
                                win_y_pred_norm.append(y_pred_norm_i)
                                win_y_pred_orig.append(y_pred_orig_i)
                                win_y_true_norm.append(norm_arr[name][cut_idx:end_idx])
                                win_y_true_orig.append(orig_arr[name][cut_idx:end_idx])
                        except Exception:
                            diag["failed_windows"] = int(diag["failed_windows"]) + 1
                            for name in self.series_names:
                                win_y_pred_norm.append(np.full(actual_h, np.nan))
                                win_y_pred_orig.append(np.full(actual_h, np.nan))
                                win_y_true_norm.append(norm_arr[name][cut_idx:end_idx])
                                win_y_true_orig.append(orig_arr[name][cut_idx:end_idx])

                    else:
                        # ── ARIMA / ARIMAX / SARIMA: univariate, one fit per series ──
                        for name in self.series_names:
                            context_start = max(0, cut_idx - context_size)
                            y_context = norm_arr[name][context_start:cut_idx]
                            y_fit = norm_arr[name][:cut_idx]
                            exog_names = [n for n in self.series_names if n != name]
                            X_fit = None
                            X_context = None
                            X_future = None
                            if use_exog and exog_names:
                                X_fit = np.column_stack([
                                    norm_arr[n][:cut_idx] for n in exog_names
                                ])
                                X_context = np.column_stack([
                                    norm_arr[n][context_start:cut_idx]
                                    for n in exog_names
                                ])
                                last_exog = X_context[-1:, :]
                                X_future = np.repeat(last_exog, actual_h, axis=0)
                            order = fitted_orders[name]
                            # foretools requires s >= 1; statsmodels accepts s=0.
                            foretools_s_order = (
                                seasonal_order if use_seasonal else (0, 0, 0, 1)
                            )
                            statsmodels_s_order = (
                                seasonal_order if use_seasonal else (0, 0, 0, 0)
                            )

                            try:
                                with warnings.catch_warnings():
                                    warnings.simplefilter("ignore")
                                    if _HAS_FORETOOLS_ARIMA:
                                        try:
                                            spec = _SarimaxSpec(
                                                order=order,
                                                seasonal_order=foretools_s_order,
                                                include_intercept=True,
                                                include_exog=bool(X_fit is not None),
                                            )
                                            init_params = foretools_init_params.get(name)
                                            if _should_refit(window_idx, name):
                                                if init_params is not None:
                                                    diag["warm_started_fits"] = (
                                                        int(diag["warm_started_fits"]) + 1
                                                    )
                                                last_custom_exc = None
                                                jax_modes = (
                                                    (True,)
                                                    if require_jax_arima
                                                    else (True, False)
                                                )
                                                for use_jax in jax_modes:
                                                    mdl = _SarimaxScratch(spec)
                                                    try:
                                                        fit_started = time.perf_counter()
                                                        try:
                                                            mdl.fit(
                                                                y_fit,
                                                                exog=X_fit,
                                                                compute_smoother=False,
                                                                maxiter=30,
                                                                init_params=init_params,
                                                                use_jax_autodiff=use_jax,
                                                                jax_jit=True,
                                                                optax_optimizer=False,
                                                            )
                                                        finally:
                                                            training_seconds += (
                                                                time.perf_counter()
                                                                - fit_started
                                                            )
                                                        break
                                                    except Exception as exc:
                                                        if use_jax:
                                                            diag["jax_failures"] = (
                                                                int(diag["jax_failures"]) + 1
                                                            )
                                                            diag["last_jax_error"] = (
                                                                f"{type(exc).__name__}: {str(exc)[:240]}"
                                                            )
                                                        last_custom_exc = exc
                                                else:
                                                    raise last_custom_exc or RuntimeError(
                                                        "foretools fit failed"
                                                    )
                                                foretools_models[name] = mdl
                                                if mdl.fit_ is not None:
                                                    diag["foretools_fits"] = (
                                                        int(diag["foretools_fits"]) + 1
                                                    )
                                                    if bool(
                                                        mdl.fit_.info.get(
                                                            "jax_autodiff_used", False
                                                        )
                                                    ):
                                                        diag["jax_fits"] = (
                                                            int(diag["jax_fits"]) + 1
                                                        )
                                                    theta = mdl.fit_.info.get("theta_u_opt")
                                                    if theta is not None:
                                                        foretools_init_params[name] = (
                                                            np.asarray(theta, dtype=np.float64)
                                                        )
                                            else:
                                                mdl = foretools_models[name]
                                            inference_started = time.perf_counter()
                                            try:
                                                fc = mdl.forecast(
                                                    y_context,
                                                    exog=X_context,
                                                    exog_future=X_future,
                                                    steps=actual_h,
                                                    return_intervals=False,
                                                )
                                            finally:
                                                inference_seconds += (
                                                    time.perf_counter()
                                                    - inference_started
                                                )
                                            y_pred_norm_i = np.asarray(
                                                fc["mean"], dtype=np.float64
                                            )
                                            if (
                                                y_pred_norm_i.shape[0] != actual_h
                                                or not np.all(
                                                    np.isfinite(y_pred_norm_i)
                                                )
                                            ):
                                                raise ValueError(
                                                    "foretools forecast returned non-finite values"
                                                )
                                        except Exception:
                                            if not allow_statsmodels_fallback:
                                                raise
                                            diag["statsmodels_fallbacks"] = (
                                                int(diag["statsmodels_fallbacks"]) + 1
                                            )
                                            fit_started = time.perf_counter()
                                            try:
                                                fit = _SARIMAX(
                                                    y_fit,
                                                    exog=X_fit,
                                                    order=order,
                                                    seasonal_order=statsmodels_s_order,
                                                    enforce_stationarity=False,
                                                    enforce_invertibility=False,
                                                ).fit(disp=False)
                                            finally:
                                                training_seconds += (
                                                    time.perf_counter() - fit_started
                                                )
                                            inference_started = time.perf_counter()
                                            try:
                                                y_pred_norm_i = np.asarray(
                                                    fit.forecast(
                                                        steps=actual_h,
                                                        exog=X_future,
                                                    ),
                                                    dtype=np.float64,
                                                )
                                            finally:
                                                inference_seconds += (
                                                    time.perf_counter()
                                                    - inference_started
                                                )
                                            diag["statsmodels_fits"] = (
                                                int(diag["statsmodels_fits"]) + 1
                                            )
                                    else:
                                        if require_custom_arima:
                                            raise RuntimeError(
                                                "Custom foretools ARIMA/SARIMA backend is unavailable."
                                            )
                                        fit_started = time.perf_counter()
                                        try:
                                            fit = _SARIMAX(
                                                y_fit,
                                                exog=X_fit,
                                                order=order,
                                                seasonal_order=statsmodels_s_order,
                                                enforce_stationarity=False,
                                                enforce_invertibility=False,
                                            ).fit(disp=False)
                                        finally:
                                            training_seconds += (
                                                time.perf_counter() - fit_started
                                            )
                                        inference_started = time.perf_counter()
                                        try:
                                            y_pred_norm_i = np.asarray(
                                                fit.forecast(
                                                    steps=actual_h,
                                                    exog=X_future,
                                                ),
                                                dtype=np.float64,
                                            )
                                        finally:
                                            inference_seconds += (
                                                time.perf_counter()
                                                - inference_started
                                            )
                                        diag["statsmodels_fits"] = (
                                            int(diag["statsmodels_fits"]) + 1
                                        )
                                y_pred_orig_i = self._denorm_vectorized(
                                    unique_id=pd.Series([name] * actual_h),
                                    ds=pd.Series(pred_ds),
                                    y_pred_norm=pd.Series(y_pred_norm_i),
                                ).astype(np.float64)
                            except Exception as _win_exc:
                                diag["failed_windows"] = int(diag["failed_windows"]) + 1
                                # Print only the first per-window failure for diagnostics
                                if verbose and not getattr(self, "_stat_exc_logged", False):
                                    print(
                                        f"\n  [window debug {name} cut={cut_idx}] "
                                        f"{type(_win_exc).__name__}: {str(_win_exc)[:120]}"
                                    )
                                    self._stat_exc_logged = True
                                y_pred_norm_i = np.full(actual_h, np.nan)
                                y_pred_orig_i = np.full(actual_h, np.nan)

                            win_y_true_norm.append(norm_arr[name][cut_idx:end_idx])
                            win_y_pred_norm.append(y_pred_norm_i)
                            win_y_true_orig.append(orig_arr[name][cut_idx:end_idx])
                            win_y_pred_orig.append(y_pred_orig_i)

                    # per-window RMSE across all series
                    wtn = np.concatenate(win_y_true_norm)
                    wpn = np.concatenate(win_y_pred_norm)
                    wto = np.concatenate(win_y_true_orig)
                    wpo = np.concatenate(win_y_pred_orig)

                    ok_n = np.isfinite(wtn) & np.isfinite(wpn)
                    ok_o = np.isfinite(wto) & np.isfinite(wpo)

                    if ok_n.any():
                        win_rmse_norm[cut_date] = float(
                            np.sqrt(mean_squared_error(wtn[ok_n], wpn[ok_n]))
                        )
                    if ok_o.any():
                        win_rmse_orig[cut_date] = float(
                            np.sqrt(mean_squared_error(wto[ok_o], wpo[ok_o]))
                        )

                    all_y_true_norm.extend(win_y_true_norm)
                    all_y_pred_norm.extend(win_y_pred_norm)
                    all_y_true_orig.extend(win_y_true_orig)
                    all_y_pred_orig.extend(win_y_pred_orig)

                elapsed = time.time() - t0

                atn = np.concatenate(all_y_true_norm)
                apn = np.concatenate(all_y_pred_norm)
                ato = np.concatenate(all_y_true_orig)
                apo = np.concatenate(all_y_pred_orig)

                ok_n = np.isfinite(atn) & np.isfinite(apn)
                ok_o = np.isfinite(ato) & np.isfinite(apo)

                m_norm_row = _metrics(atn[ok_n], apn[ok_n])
                m_norm_row.update({
                    "Time": elapsed,
                    "Training_Time": training_seconds,
                    "Inference_Time": inference_seconds,
                    "N_Points": int(ok_n.sum()),
                })
                m_norm[model_name] = m_norm_row

                m_orig_row = _metrics(ato[ok_o], apo[ok_o])
                m_orig_row.update({
                    "Time": elapsed,
                    "Training_Time": training_seconds,
                    "Inference_Time": inference_seconds,
                    "N_Points": int(ok_o.sum()),
                })
                m_orig[model_name] = m_orig_row

                per_win_rmse_norm[model_name] = win_rmse_norm
                per_win_rmse_orig[model_name] = win_rmse_orig
                stat_diagnostics[model_name] = diag

                if verbose:
                    print(f"ok ({elapsed:.1f}s, {int(ok_o.sum())} pts)")
                    if model_name in {"ARIMA", "ARIMAX", "SARIMA", "VAR"}:
                        print(
                            "  diagnostics: "
                            f"mode={diag['forecast_mode']} "
                            f"windows={diag['windows']} horizon={diag['horizon']} "
                            f"refit={diag['refit']} "
                            f"context={diag['context_size']} "
                            f"first_cut={diag['first_cut_idx']} "
                            f"last_cut={diag['last_cut_idx']} "
                            f"foretools={diag['foretools_fits']} "
                            f"jax={diag['jax_fits']} "
                            f"jax_failures={diag['jax_failures']} "
                            f"statsmodels={diag['statsmodels_fits']} "
                            f"fallbacks={diag['statsmodels_fallbacks']} "
                            f"failed={diag['failed_windows']}"
                        )
                        if diag.get("last_jax_error"):
                            print(f"  last_jax_error: {diag['last_jax_error']}")

            except Exception as exc:
                if verbose:
                    print(f"error: {str(exc)[:180]}")
                nan_row: Dict[str, float] = {
                    "RMSE": np.nan,
                    "MSE": np.nan,
                    "MAE": np.nan,
                    "MAPE": np.nan,
                    "Time": np.nan,
                    "Training_Time": np.nan,
                    "Inference_Time": np.nan,
                    "N_Points": 0,
                }
                m_norm[model_name] = nan_row.copy()
                m_orig[model_name] = nan_row.copy()
                per_win_rmse_norm[model_name] = {}
                per_win_rmse_orig[model_name] = {}
                stat_diagnostics[model_name] = {
                    "windows": int(len(cutoffs)),
                    "horizon": int(h),
                    "step_size": int(step_size),
                    "forecast_mode": "direct_horizon_blocks",
                    "refit": refit,
                    "context_size": int(context_size),
                    "first_cut_idx": int(cutoffs[0]) if cutoffs else None,
                    "last_cut_idx": int(cutoffs[-1]) if cutoffs else None,
                    "first_pred_ds": first_pred_ds,
                    "last_pred_ds": last_pred_ds,
                    "exog_policy": "peer_series_persistence"
                    if model_name == "ARIMAX"
                    else "",
                    "exog_cols": max(0, len(self.series_names) - 1)
                    if model_name == "ARIMAX"
                    else 0,
                    "backend": "error",
                    "foretools_fits": 0,
                    "statsmodels_fits": 0,
                    "statsmodels_fallbacks": 0,
                    "jax_fits": 0,
                    "jax_failures": 0,
                    "last_jax_error": "",
                    "warm_started_fits": 0,
                    "failed_windows": int(len(cutoffs)),
                }

        # -- merge into existing metrics tables --------------------------------
        new_norm = pd.DataFrame(m_norm).T
        new_orig = pd.DataFrame(m_orig).T

        def _merge(existing: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
            if existing is None or existing.empty:
                return new
            keep = existing.index.difference(new.index)
            return pd.concat([existing.loc[keep], new]).sort_values("MSE")

        self.metrics_normalized = _merge(self.metrics_normalized, new_norm)
        self.metrics_original = _merge(self.metrics_original, new_orig)

        def _merge_win(
            existing: Optional[pd.DataFrame], new: Dict[str, Dict[str, float]]
        ) -> pd.DataFrame:
            new_df = pd.DataFrame(new).sort_index()
            if existing is None or existing.empty:
                return new_df
            keep_cols = existing.columns.difference(list(new.keys()))
            return pd.concat([existing[keep_cols], new_df], axis=1).sort_index()

        self._per_window_rmse_norm = _merge_win(
            self._per_window_rmse_norm, per_win_rmse_norm
        )
        self._per_window_rmse_orig = _merge_win(
            self._per_window_rmse_orig, per_win_rmse_orig
        )
        self.statistical_diagnostics = pd.DataFrame(stat_diagnostics).T

        return self.metrics_normalized, self.metrics_original

        # merge per-window RMSE for CD diagram
        def _merge_win(
            existing: Optional[pd.DataFrame], new: Dict[str, Dict[str, float]]
        ) -> pd.DataFrame:
            new_df = pd.DataFrame(new).sort_index()
            if existing is None or existing.empty:
                return new_df
            keep_cols = existing.columns.difference(list(new.keys()))
            return pd.concat([existing[keep_cols], new_df], axis=1).sort_index()

        self._per_window_rmse_norm = _merge_win(
            self._per_window_rmse_norm, per_win_rmse_norm
        )
        self._per_window_rmse_orig = _merge_win(
            self._per_window_rmse_orig, per_win_rmse_orig
        )

        return self.metrics_normalized, self.metrics_original

    def plot_critical_difference(
        self,
        space: str = "original",
        alpha: float = 0.05,
        title: Optional[str] = None,
        figsize: Tuple[float, float] = (12, 5),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        if not _HAS_POSTHOCS:
            raise ImportError(
                "scikit-posthocs + scipy are required. Install: pip install scikit-posthocs scipy"
            )

        if str(space).lower() == "original":
            df = self._per_window_rmse_orig
            space_label = "Original Scale"
        else:
            df = self._per_window_rmse_norm
            space_label = "Normalized Space"

        if df is None:
            raise ValueError("Run the benchmark first with .run()")

        df = df.dropna(axis=1, how="all")
        df = df.dropna(axis=0, how="any")

        if df.shape[0] < 3:
            raise ValueError(
                f"Need at least 3 windows for CD diagram, got {df.shape[0]}"
            )
        if df.shape[1] < 2:
            raise ValueError(f"Need at least 2 models, got {df.shape[1]}")

        if title is None:
            title = (
                f"Critical Difference Diagram ({space_label}, {df.shape[0]} windows)"
            )

        return _plot_cd_diagram(
            ranks_df=df,
            alpha=alpha,
            title=title,
            figsize=figsize,
            save_path=save_path,
        )

    def summarize(self) -> None:
        """Pretty-print both tables + brief best-model summary."""
        if self.metrics_normalized is None or self.metrics_original is None:
            print("Run the benchmark first with .run().")
            return

        print("\n" + "=" * 80)
        print("RESULTS (Normalized Space)")
        print("=" * 80)
        print(self.metrics_normalized.to_string(float_format=lambda x: f"{x:,.4f}"))

        print("\n" + "=" * 80)
        print("RESULTS (Original Scale)")
        print("=" * 80)
        print(self.metrics_original.to_string(float_format=lambda x: f"{x:,.4f}"))

        try:
            best_norm = self.metrics_normalized.index[0]
            best_orig = self.metrics_original.index[0]
            print("\n" + "=" * 80)
            print("BEST MODELS")
            print("=" * 80)
            print(
                f"Normalized: {best_norm}  "
                f"(RMSE={self.metrics_normalized.loc[best_norm, 'RMSE']:.4f})"
            )
            print(
                f"Original:   {best_orig}  "
                f"(RMSE={self.metrics_original.loc[best_orig, 'RMSE']:.4f})"
            )
        except Exception:
            pass

    def run_seeds(
        self,
        seeds: Optional[List[int]] = None,
        models: Optional[Sequence[Tuple[type, str]]] = None,
        step_size: Optional[int] = None,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run the benchmark on multiple random seeds and aggregate mean ± std.

        Each seed is passed as ``random_seed`` to every NeuralForecast model.
        After all runs, ``metrics_normalized_agg`` and ``metrics_original_agg``
        are set as DataFrames with ``<METRIC>_mean`` and ``<METRIC>_std`` columns.
        They also include ``Training_Time_mean`` and ``Inference_Time_mean``
        (seconds per seed), plus the corresponding standard deviations.
        ``metrics_normalized`` / ``metrics_original`` are also updated to the
        mean-only view for compatibility with :meth:`summarize` and
        :meth:`latex_table_original`.

        Returns:
            (metrics_normalized_agg, metrics_original_agg)
        """
        if seeds is None:
            seeds = [0, 1, 2]
        self._last_seeds = len(seeds)

        all_norm: List[pd.DataFrame] = []
        all_orig: List[pd.DataFrame] = []

        for seed in seeds:
            if verbose:
                print(f"\n{'=' * 60}")
                print(f"Seed {seed}  ({seeds.index(seed) + 1}/{len(seeds)})")
                print(f"{'=' * 60}")
            self._current_seed = seed
            self.run(models=models, step_size=step_size, verbose=verbose)
            assert self.metrics_normalized is not None
            assert self.metrics_original is not None
            all_norm.append(self.metrics_normalized.copy())
            all_orig.append(self.metrics_original.copy())

        self._current_seed = None

        metric_cols = ["RMSE", "MSE", "MAE", "MAPE"]

        def _aggregate(dfs: List[pd.DataFrame]) -> pd.DataFrame:
            # Use index from first run; align others to it
            idx = dfs[0].index
            agg: Dict[str, pd.Series] = {}
            for col in metric_cols:
                cols_available = [df[col] for df in dfs if col in df.columns]
                if not cols_available:
                    continue
                stacked = pd.concat(
                    cols_available, axis=1, keys=range(len(cols_available))
                )
                stacked = stacked.reindex(idx)
                agg[f"{col}_mean"] = stacked.mean(axis=1)
                agg[f"{col}_std"] = stacked.std(axis=1, ddof=1).fillna(0.0)
            for time_col in ("Time", "Training_Time", "Inference_Time"):
                cols_available = [
                    df[time_col] for df in dfs if time_col in df.columns
                ]
                if not cols_available:
                    continue
                t_stack = pd.concat(
                    cols_available, axis=1, keys=range(len(cols_available))
                ).reindex(idx)
                agg[f"{time_col}_mean"] = t_stack.mean(axis=1)
                agg[f"{time_col}_std"] = (
                    t_stack.std(axis=1, ddof=1).fillna(0.0)
                )
            result = pd.DataFrame(agg, index=idx)
            if "MSE_mean" in result.columns:
                result = result.sort_values("MSE_mean")
            return result

        self.metrics_normalized_agg = _aggregate(all_norm)
        self.metrics_original_agg = _aggregate(all_orig)

        # Back-fill single-value views for backward-compat methods
        def _mean_only(agg_df: pd.DataFrame) -> pd.DataFrame:
            rename = {
                f"{c}_mean": c for c in metric_cols if f"{c}_mean" in agg_df.columns
            }
            out = agg_df[[k for k in rename]].rename(columns=rename)
            for time_col in ("Time", "Training_Time", "Inference_Time"):
                mean_col = f"{time_col}_mean"
                if mean_col in agg_df.columns:
                    out[time_col] = agg_df[mean_col]
            return out

        self.metrics_normalized = _mean_only(self.metrics_normalized_agg)
        self.metrics_original = _mean_only(self.metrics_original_agg)

        return self.metrics_normalized_agg, self.metrics_original_agg

    def summarize_seeds(self) -> None:
        """Pretty-print mean ± std tables after :meth:`run_seeds`."""
        for space, agg in [
            ("Normalized Space", getattr(self, "metrics_normalized_agg", None)),
            ("Original Scale", getattr(self, "metrics_original_agg", None)),
        ]:
            if agg is None:
                print(f"Run run_seeds() first (missing {space} results).")
                continue
            print("\n" + "=" * 80)
            print(
                f"RESULTS ({space})  — mean ± std over {getattr(self, '_last_seeds', '?')} seeds"
            )
            print("=" * 80)
            metric_cols = ["RMSE", "MSE", "MAE", "MAPE"]
            time_cols = {
                "Training Time (s)": "Training_Time",
                "Inference Time (s)": "Inference_Time",
                "Total Time (s)": "Time",
            }
            rows = []
            for model in agg.index:
                row = {"Model": model}
                for col in metric_cols:
                    m_key, s_key = f"{col}_mean", f"{col}_std"
                    if m_key in agg.columns and s_key in agg.columns:
                        row[col] = (
                            f"{agg.loc[model, m_key]:.4f} ± {agg.loc[model, s_key]:.4f}"
                        )
                for label, col in time_cols.items():
                    m_key, s_key = f"{col}_mean", f"{col}_std"
                    if m_key in agg.columns and s_key in agg.columns:
                        row[label] = (
                            f"{agg.loc[model, m_key]:.3f} ± "
                            f"{agg.loc[model, s_key]:.3f}"
                        )
                rows.append(row)
            print(pd.DataFrame(rows).set_index("Model").to_string())

    _STATISTICAL_MODELS: Tuple[str, ...] = ("ARIMA", "ARIMAX", "SARIMA", "VAR")

    def summarize_statistical(self) -> None:
        """Pretty-print results for statistical baselines only."""
        stat_names = list(self._STATISTICAL_MODELS)

        for space, df in [
            ("Normalized Space", self.metrics_normalized),
            ("Original Scale", self.metrics_original),
        ]:
            if df is None or df.empty:
                print(
                    f"No results yet for {space}. Run run_statistical_baselines() first."
                )
                continue
            subset = df.loc[df.index.intersection(stat_names)]
            if subset.empty:
                print(f"No statistical model results in {space}.")
                continue
            print("\n" + "=" * 80)
            print(f"STATISTICAL BASELINES ({space})")
            print("=" * 80)
            print(subset.to_string(float_format=lambda x: f"{x:,.4f}"))

        diag = getattr(self, "statistical_diagnostics", None)
        if diag is not None and not diag.empty:
            print("\n" + "=" * 80)
            print("STATISTICAL BACKEND DIAGNOSTICS")
            print("=" * 80)
            cols = [
                "backend",
                "forecast_mode",
                "windows",
                "horizon",
                "step_size",
                "refit",
                "context_size",
                "first_cut_idx",
                "last_cut_idx",
                "first_pred_ds",
                "last_pred_ds",
                "exog_policy",
                "exog_cols",
                "foretools_fits",
                "jax_fits",
                "jax_failures",
                "last_jax_error",
                "warm_started_fits",
                "statsmodels_fits",
                "statsmodels_fallbacks",
                "failed_windows",
            ]
            have = [c for c in cols if c in diag.columns]
            print(diag.loc[diag.index.intersection(stat_names), have].to_string())

    def latex_table_original(self) -> str:
        """Return a LaTeX table string for original-scale results."""
        if self.metrics_original is None or self.metrics_original.empty:
            return "% Run the benchmark first."
        df = self.metrics_original.copy()
        lines = []
        lines.append(
            "Model        & RMSE      & MSE       & MAE       & MAPE      & Time      \\\\"
        )
        lines.append("\\hline")
        for model in df.index:
            row = df.loc[model]
            lines.append(
                f"{model:16} & {row['RMSE']:.2E} & {row['MSE']:.2E} "
                f"& {row['MAE']:.2E} & {row['MAPE']:.2E} & {row['Time']:.2E} \\\\"
            )
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────────────────
    # Configuration helpers
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def default_models() -> List[Tuple[type, str]]:
        """Safe default list: include what’s available in this environment."""
        base = [
            (TiDE, "TiDE"),
            (NHITS, "NHITS"),
            (NBEATS, "NBEATS"),
            (NBEATSx, "NBEATSx"),
            (LSTM, "LSTM"),
            (GRU, "GRU"),
            (DeepAR, "DeepAR"),
            (TFT, "TFT"),
            (Informer, "Informer"),
            (PatchTST, "PatchTST"),
            (FEDformer, "FEDformer"),
            (TCN, "TCN"),
            (BiTCN, "BiTCN"),
            (TimesNet, "TimesNet"),
        ]
        # Add newer models if import was successful
        for cls in _NEW_MODELS:
            base.append((cls, cls.__name__))
        return base

    # ──────────────────────────────────────────────────────────────────────────
    # Internals: data prep & transforms
    # ──────────────────────────────────────────────────────────────────────────
    def _prepare_data(self) -> None:
        arr = np.asarray(self.time_series_original, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("`time_series_original` must be 2D [T, N].")
        self._T, self._N = arr.shape

        # Names
        if self.series_names is None:
            self.series_names = [f"S{i + 1}" for i in range(self._N)]
        elif len(self.series_names) != self._N:
            raise ValueError("`series_names` length must match N.")

        # Basic NaN handling
        arr = _ffill_numpy_colwise(arr)

        # Calendar
        self._date_index = pd.date_range(
            start=self.start_date, periods=self._T, freq=str(self.freq)
        )
        self._ds_to_tidx = pd.Series(
            np.arange(self._T, dtype=np.int32), index=self._date_index
        )

        # Split
        self._split_point = int(self._T * (1 - self.data_split))
        if not (0 < self._split_point < self._T):
            raise ValueError("Invalid `data_split`—results in empty train or test.")

        # Fit transforms on TRAIN only, apply to ALL
        self._norm_params = {
            name: {"mean": 0.0, "std": 1.0, "trend": None} for name in self.series_names
        }
        x_all = np.arange(self._T)
        x_trn = np.arange(self._split_point)

        norm_space = arr.copy()
        for j, name in enumerate(self.series_names):
            y = arr[:, j]

            # Detrend
            if self.detrend:
                c = np.polyfit(
                    x_trn, y[: self._split_point], deg=1
                )  # (slope, intercept)
                trend_all = np.polyval(c, x_all)
                y_detr = y - trend_all
                self._norm_params[name]["trend"] = (float(c[0]), float(c[1]))
            else:
                y_detr = y

            # Normalize
            if self.normalize:
                mu = float(y_detr[: self._split_point].mean())
                sd = float(y_detr[: self._split_point].std(ddof=0))
                if not np.isfinite(sd) or sd <= 0:
                    sd = 1.0
                y_norm = (y_detr - mu) / sd
                self._norm_params[name]["mean"] = mu
                self._norm_params[name]["std"] = sd
            else:
                y_norm = y_detr

            norm_space[:, j] = y_norm

        self._params_df = pd.DataFrame([
            dict(
                unique_id=name,
                mean=float(self._norm_params[name]["mean"]),
                std=float(self._norm_params[name]["std"]),
                slope=(
                    float(self._norm_params[name]["trend"][0])
                    if self._norm_params[name]["trend"] is not None
                    else 0.0
                ),
                intercept=(
                    float(self._norm_params[name]["trend"][1])
                    if self._norm_params[name]["trend"] is not None
                    else 0.0
                ),
            )
            for name in self.series_names
        ])

        # Long DFs
        df_norm = pd.DataFrame(
            norm_space.astype(np.float32),
            index=self._date_index,
            columns=self.series_names,
        )
        df_orig = pd.DataFrame(
            arr.astype(np.float32), index=self._date_index, columns=self.series_names
        )

        self._df_norm_full = self._wide_to_long(df_norm)
        self._df_orig_full = self._wide_to_long(df_orig)

        # Split long (same cut for all series)
        self._train_df, self._test_df = self._split_long(
            self._df_norm_full, self._split_point
        )

    @staticmethod
    def _wide_to_long(df_wide: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for name in df_wide.columns:
            parts.append(
                pd.DataFrame({
                    "unique_id": name,
                    "ds": df_wide.index,
                    "y": df_wide[name].to_numpy(),
                })
            )
        return (
            pd
            .concat(parts, ignore_index=True)
            .sort_values(["unique_id", "ds"])
            .reset_index(drop=True)
        )

    def _split_long(
        self, df_long_norm: pd.DataFrame, split_point: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_list, test_list = [], []
        for name in self.series_names:
            d = df_long_norm[df_long_norm["unique_id"] == name].reset_index(drop=True)
            train_list.append(d.iloc[:split_point])
            test_list.append(d.iloc[split_point:])
        return pd.concat(train_list, ignore_index=True), pd.concat(
            test_list, ignore_index=True
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Internals: model construction & denorm
    # ──────────────────────────────────────────────────────────────────────────
    def _make_model(
        self,
        ModelClass: type,
        model_name: str,
        timing_callback: Optional[_BenchmarkTimingCallback] = None,
    ):
        kwargs = dict(
            h=self.horizon,
            input_size=self.input_size,
            max_steps=self.max_steps,
            early_stop_patience_steps=int(self.early_stop_patience_steps),
        )
        if timing_callback is not None:
            kwargs["callbacks"] = [timing_callback]
        if model_name in self.MODELS_REQUIRE_NSERIES:
            kwargs["n_series"] = self._N
        seed = getattr(self, "_current_seed", None)
        if seed is not None:
            kwargs["random_seed"] = int(seed)
        try:
            return ModelClass(**kwargs)
        except TypeError:
            kwargs.pop("early_stop_patience_steps", None)
            try:
                return ModelClass(**kwargs)
            except TypeError:
                kwargs.pop("random_seed", None)
                return ModelClass(**kwargs)

    def _resolve_val_size(self) -> int:
        """Resolve validation length used by NF cross_validation fit calls."""
        if self.val_size is not None:
            v = int(self.val_size)
        elif int(self.early_stop_patience_steps) > 0:
            v = int(self.horizon)
        else:
            v = 0
        v = max(0, v)

        # Guard for short history in first window.
        min_len = len(
            self._train_df[self._train_df["unique_id"] == self.series_names[0]]
        )
        needed = int(self.input_size) + v + 1
        if min_len < needed:
            return 0
        return v

    def _denorm_row_pred(self, uid: str, ds: pd.Timestamp, y_pred_norm: float) -> float:
        """Inverse transform a single prediction using stored params and its time index."""
        p = self._norm_params[uid]
        val = float(y_pred_norm)

        # de-normalize
        if self.normalize:
            val = val * float(p["std"]) + float(p["mean"])

        # add back trend evaluated at absolute time index
        if self.detrend and p["trend"] is not None:
            # absolute index for this timestamp
            t_idx = int(
                (ds - self._date_index[0]) / pd.tseries.frequencies.to_offset(self.freq)
            )
            slope, intercept = p["trend"]
            trend = slope * t_idx + intercept
            val = val + trend

        return float(val)

    def _denorm_vectorized(
        self, unique_id: pd.Series, ds: pd.Series, y_pred_norm: pd.Series
    ) -> np.ndarray:
        """Vectorized inverse transform in original scale."""
        if self._params_df is None or self._ds_to_tidx is None:
            raise RuntimeError("Normalization parameters not prepared.")

        p = pd.DataFrame({"unique_id": unique_id.to_numpy()}).merge(
            self._params_df, on="unique_id", how="left"
        )
        y = y_pred_norm.to_numpy(dtype=np.float64)

        if self.normalize:
            y = y * p["std"].to_numpy(dtype=np.float64) + p["mean"].to_numpy(
                dtype=np.float64
            )

        if self.detrend:
            t_idx = ds.map(self._ds_to_tidx).to_numpy(dtype=np.float64)
            y = (
                y
                + p["slope"].to_numpy(dtype=np.float64) * t_idx
                + p["intercept"].to_numpy(dtype=np.float64)
            )
        return y.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Example usage
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Demo generator (disable if you pass your own array)
    USE_DEMO = False

    if USE_DEMO:
        T, N = 800, 4
        t = np.arange(T)
        A = np.array([1.0, 0.7, 1.4, 0.9])
        f = np.array([2 * np.pi / 30, 2 * np.pi / 50, 2 * np.pi / 80, 2 * np.pi / 120])
        base = np.stack([A[i] * np.sin(f[i] * t) for i in range(N)], axis=1)
        noise = 0.2 * np.random.randn(T, N)
        trends = np.array([0.001, -0.0005, 0.0008, 0.0])[None, :] * t[:, None]
        arr = (base + noise + trends).astype(np.float32)
        names = ["SANTA CLARA-PR", "G B MUNHOZ", "GOV JAYME CANET JR", "G P SOUZA"]
    else:
        # Replace with your own array and names
        # e.g., arr = processed_data  # shape [T, N]
        raise SystemExit("Provide your array in your notebook: see class usage below.")

    bench = NPTimeseriesNFBenchmark(
        time_series_original=arr,
        series_names=names,
        start_date="2018-01-01",
        freq="D",
        data_split=0.2,
        input_size=50,
        horizon=5,
        max_steps=100,
        normalize=False,
        detrend=False,
    )
    bench.run()
    bench.summarize()
    print("\nLaTeX (Original):")
    print(bench.latex_table_original())
