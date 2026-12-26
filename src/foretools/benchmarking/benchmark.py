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

import pickle
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import results
from .comparison import _plot_cd_diagram

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


def _window_rmse(frame, truth, prediction):
    if "cutoff" not in frame or frame.empty:
        return {}
    error = frame[truth].astype(float) - frame[prediction].astype(float)
    rmse = np.sqrt(error.pow(2).groupby(frame["cutoff"]).mean())
    return {str(key): float(value) for key, value in rmse.items()}


def _ffill_numpy_colwise(arr: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(arr)
    df_ffill = df.ffill(axis=0)
    return df_ffill.to_numpy()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
    )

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


@dataclass
class NPTimeseriesNFBenchmark:
    # Core data
    time_series_original: np.ndarray | None = None  # [T, N]
    series_names: list[str] | None = None  # len N (optional)
    start_date: str = "2018-01-01"
    freq: str = "D"

    # Split & modeling
    data_split: float = 0.2  # fraction for test
    input_size: int = 50  # lookback
    horizon: int = 5  # forecast horizon
    max_steps: int = 100  # epochs per model
    early_stop_patience_steps: int = 0
    val_size: int | None = None  # None -> auto (horizon if early-stop enabled)

    # Transforms
    normalize: bool = False
    detrend: bool = False

    # Internals (filled during build)
    _T: int = field(init=False, default=0)
    _N: int = field(init=False, default=0)
    _split_point: int = field(init=False, default=0)
    _date_index: pd.DatetimeIndex | None = field(init=False, default=None)
    _ds_to_tidx: pd.Series | None = field(init=False, default=None)
    _norm_params: dict[str, dict[str, object]] = field(init=False, default_factory=dict)
    _params_df: pd.DataFrame | None = field(init=False, default=None)

    # DataFrames on both spaces
    _df_norm_full: pd.DataFrame | None = field(
        init=False, default=None
    )  # long: [unique_id, ds, y] (normalized)
    _df_orig_full: pd.DataFrame | None = field(
        init=False, default=None
    )  # long: [unique_id, ds, y] (original)

    # Splits (long)
    _train_df: pd.DataFrame | None = field(init=False, default=None)
    _test_df: pd.DataFrame | None = field(init=False, default=None)

    # Results
    metrics_normalized: pd.DataFrame | None = field(init=False, default=None)
    metrics_original: pd.DataFrame | None = field(init=False, default=None)
    _per_window_rmse_norm: pd.DataFrame | None = field(init=False, default=None)
    _per_window_rmse_orig: pd.DataFrame | None = field(init=False, default=None)

    # Models that require n_series arg
    MODELS_REQUIRE_NSERIES: tuple[str, ...] = (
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
        models: Sequence[tuple[type, str]] | None = None,
        step_size: int | None = None,
        verbose: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Trains/evaluates all models with NeuralForecast cross_validation.
        Returns (metrics_normalized_df, metrics_original_df)
        """
        step_size = self.horizon if step_size is None else int(step_size)
        if step_size < 1:
            raise ValueError("step_size must be positive")
        if self._T - self._split_point < self.horizon:
            raise ValueError("The test split must cover at least one full horizon")
        from neuralforecast import NeuralForecast

        if models is None:
            models = self.default_models()
        if not models:
            raise ValueError("No forecast models available")

        # Dicts for row-wise assembly
        m_norm: dict[str, dict[str, float]] = {}
        m_orig: dict[str, dict[str, float]] = {}
        per_win_rmse_norm: dict[str, dict[str, float]] = {}
        per_win_rmse_orig: dict[str, dict[str, float]] = {}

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
                model = self._make_model(ModelClass, model_name)
                nf = NeuralForecast(models=[model], freq=self.freq)

                cv_kwargs = dict(
                    df=full_df,
                    n_windows=n_windows,
                    step_size=step_size,
                )
                val_size_eff = self._resolve_val_size()
                if val_size_eff > 0:
                    cv_kwargs["val_size"] = val_size_eff
                try:
                    cv_df = nf.cross_validation(**cv_kwargs)
                except TypeError as exc:
                    if "val_size" not in cv_kwargs or "val_size" not in str(exc):
                        raise
                    cv_kwargs.pop("val_size", None)
                    cv_df = nf.cross_validation(**cv_kwargs)
                elapsed = time.time() - start

                # Predictions on normalized space
                y_true_norm = cv_df["y"].to_numpy(dtype=np.float32)
                y_pred_norm = cv_df[model_name].to_numpy(dtype=np.float32)
                m_norm_row = _metrics(y_true_norm, y_pred_norm)
                m_norm_row.update({"Time": elapsed, "N_Points": len(y_true_norm)})
                m_norm[model_name] = m_norm_row
                per_win_rmse_norm[model_name] = _window_rmse(cv_df, "y", model_name)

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
                m_orig_row.update({"Time": elapsed, "N_Points": int(ok.sum())})
                m_orig[model_name] = m_orig_row
                per_win_rmse_orig[model_name] = _window_rmse(
                    join_df.loc[ok], "y_true_orig", "y_pred_orig"
                )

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
                    "N_Points": 0,
                }
                m_orig[model_name] = m_norm[model_name].copy()
                per_win_rmse_norm[model_name] = {}
                per_win_rmse_orig[model_name] = {}

        self.metrics_normalized = pd.DataFrame(m_norm).T
        self.metrics_original = pd.DataFrame(m_orig).T
        self._per_window_rmse_norm = pd.DataFrame(per_win_rmse_norm).sort_index()
        self._per_window_rmse_orig = pd.DataFrame(per_win_rmse_orig).sort_index()

        # Nice ordering
        self.metrics_normalized = self.metrics_normalized.sort_values("MSE")
        self.metrics_original = self.metrics_original.sort_values("MSE")
        return self.metrics_normalized, self.metrics_original

    # ──────────────────────────────────────────────────────────────────────────
    # Results persistence
    # ──────────────────────────────────────────────────────────────────────────
    def save_results(self, path: str) -> None:
        """Save benchmark results and config to a pickle file.

        Restored via :meth:`load_results`.  Enough state is preserved
        to plot CD diagrams, generate LaTeX tables, and inspect per-window
        metrics.
        """
        snapshot = {
            "metrics_normalized": self.metrics_normalized,
            "metrics_original": self.metrics_original,
            "_per_window_rmse_norm": self._per_window_rmse_norm,
            "_per_window_rmse_orig": self._per_window_rmse_orig,
            "series_names": self.series_names,
            "normalize": self.normalize,
            "detrend": self.detrend,
            "_norm_params": self._norm_params,
            "_params_df": self._params_df,
            "_date_index": self._date_index,
            "_ds_to_tidx": self._ds_to_tidx,
            "freq": self.freq,
            "input_size": self.input_size,
            "horizon": self.horizon,
            "max_steps": self.max_steps,
            "data_split": self.data_split,
        }
        with open(path, "wb") as f:
            pickle.dump(snapshot, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_results(cls, path: str) -> NPTimeseriesNFBenchmark:
        """Reconstruct a benchmark instance from a pickled results file.

        Returns an instance with result fields populated so you can call
        :meth:`summarize`, :meth:`plot_critical_difference`, and
        :meth:`latex_table_original` without re-running.
        """
        with open(path, "rb") as f:
            snapshot: dict = pickle.load(f)

        instance = cls.__new__(cls)
        instance.time_series_original = None  # not stored to save space
        instance.series_names = snapshot["series_names"]
        instance.freq = snapshot["freq"]
        instance.input_size = snapshot["input_size"]
        instance.horizon = snapshot["horizon"]
        instance.max_steps = snapshot["max_steps"]
        instance.data_split = snapshot["data_split"]
        instance.normalize = snapshot["normalize"]
        instance.detrend = snapshot["detrend"]
        instance.start_date = "2018-01-01"  # placeholder; not used by result ops
        instance.val_size = None
        instance.early_stop_patience_steps = 0

        instance.metrics_normalized = snapshot["metrics_normalized"]
        instance.metrics_original = snapshot["metrics_original"]
        instance._per_window_rmse_norm = snapshot["_per_window_rmse_norm"]
        instance._per_window_rmse_orig = snapshot["_per_window_rmse_orig"]
        instance._norm_params = snapshot["_norm_params"]
        instance._params_df = snapshot["_params_df"]
        instance._date_index = snapshot["_date_index"]
        instance._ds_to_tidx = snapshot["_ds_to_tidx"]

        instance._T = 0
        instance._N = len(instance.series_names) if instance.series_names else 0
        instance._split_point = 0
        instance._df_norm_full = None
        instance._df_orig_full = None
        instance._train_df = None
        instance._test_df = None

        return instance

    def to_csv(
        self,
        metrics_type: str = "original",
        path: str | None = None,
    ) -> str:
        """Export metrics table to CSV string.

        Args:
            metrics_type: ``"original"`` or ``"normalized"``.
            path: If given, write directly to file.  Returns CSV string either way.

        Returns:
            CSV string.
        """
        if metrics_type.lower() == "original":
            df = self.metrics_original
        else:
            df = self.metrics_normalized

        if df is None or df.empty:
            raise ValueError("Run the benchmark first with .run().")

        csv_str = df.round(6).to_csv()
        if path:
            df.round(6).to_csv(path)
        return csv_str

    def save_and_export(
        self,
        pickle_path: str,
        csv_dir: str = ".",
    ) -> dict[str, str]:
        """Save pickle + export CSVs in one call.

        Returns dict of {"results": <pickle_path>, "metrics": <csv_path>,
        "window_metrics": <csv_path>}.
        """
        self.save_results(pickle_path)
        metrics_csv = f"{csv_dir}/benchmark_metrics.csv"
        window_csv = f"{csv_dir}/benchmark_window_metrics.csv"
        self.to_csv("original", metrics_csv)
        self.to_window_csv("original", window_csv)
        return {
            "results": pickle_path,
            "metrics": metrics_csv,
            "window_metrics": window_csv,
        }

    def to_window_csv(
        self,
        space: str = "original",
        path: str | None = None,
    ) -> str:
        """Export per-window RMSE matrix to CSV string.

        Rows = cutoff windows, columns = models.
        """
        if space.lower() == "original":
            df = self._per_window_rmse_orig
        else:
            df = self._per_window_rmse_norm

        if df is None or df.empty:
            raise ValueError("Run the benchmark first with .run().")

        csv_str = df.round(6).to_csv()
        if path:
            df.round(6).to_csv(path)
        return csv_str

    def plot_critical_difference(
        self,
        space: str = "original",
        alpha: float = 0.05,
        title: str | None = None,
        figsize: tuple[float, float] = (12, 5),
        save_path: str | None = None,
    ) -> plt.Figure:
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
        if df.shape[1] < 3:
            raise ValueError(f"Need at least 3 models, got {df.shape[1]}")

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
        results.summarize(self.metrics_normalized, self.metrics_original)

    def latex_table_original(self) -> str:
        return results.latex_table_original(self.metrics_original)

    # ──────────────────────────────────────────────────────────────────────────
    # Configuration helpers
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def default_models() -> list[tuple[type, str]]:
        """Safe default list: include what’s available in this environment."""
        from neuralforecast import models

        names = (
            "TiDE",
            "NHITS",
            "NBEATS",
            "NBEATSx",
            "LSTM",
            "GRU",
            "DeepAR",
            "TFT",
            "Informer",
            "PatchTST",
            "FEDformer",
            "TCN",
            "BiTCN",
            "TimesNet",
            "Autoformer",
            "VanillaTransformer",
            "iTransformer",
            "TimeMixer",
            "TimeXer",
            "StemGNN",
        )
        return [
            (getattr(models, name), name) for name in names if hasattr(models, name)
        ]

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

        if not self._N or len(set(self.series_names)) != self._N:
            raise ValueError("Expected at least one series and unique series_names")
        if self.horizon < 1 or self.input_size < 1:
            raise ValueError("Expected positive horizon and input_size")
        # Basic NaN handling
        arr = _ffill_numpy_colwise(arr)
        if not np.isfinite(arr).all():
            raise ValueError(
                "Leading missing values and infinite values are unsupported"
            )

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

        self._params_df = pd.DataFrame(
            [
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
            ]
        )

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
        return pd.DataFrame(
            {
                "unique_id": np.repeat(df_wide.columns.to_numpy(), len(df_wide)),
                "ds": np.tile(df_wide.index.to_numpy(), df_wide.shape[1]),
                "y": df_wide.to_numpy().T.ravel(),
            }
        )

    def _split_long(
        self, df_long_norm: pd.DataFrame, split_point: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        train = df_long_norm["ds"] < self._date_index[split_point]
        return (
            df_long_norm.loc[train].reset_index(drop=True),
            df_long_norm.loc[~train].reset_index(drop=True),
        )

    def _make_model(self, ModelClass: type, model_name: str):
        kwargs = dict(
            h=self.horizon,
            input_size=self.input_size,
            max_steps=self.max_steps,
            early_stop_patience_steps=int(self.early_stop_patience_steps),
        )
        if model_name in self.MODELS_REQUIRE_NSERIES:
            kwargs["n_series"] = self._N
        try:
            return ModelClass(**kwargs)
        except TypeError:
            # Some models may not expose early_stop_patience_steps in constructor.
            kwargs.pop("early_stop_patience_steps", None)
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
        return results.denormalize_prediction(
            self._norm_params[uid],
            ds,
            y_pred_norm,
            normalize=self.normalize,
            detrend=self.detrend,
            date_index=self._date_index,
            freq=self.freq,
        )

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
