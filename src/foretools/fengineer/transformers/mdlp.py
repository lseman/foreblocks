"""Minimum Description Length Principle (MDLP) binning.

Supervised binning using the Fayyad-Irani MDL stopping criterion.
Recursively splits where information gain exceeds the MDL threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .support import (
    BaseFeatureTransformer,
    _digitize_edges,
    _enforce_min_support_edges,
    mdlp_edges,
    require_fitted,
)


class MDLPTransformer(BaseFeatureTransformer):
    """
    MDLP (Fayyad-Irani) supervised binning for numerical features.

    Recursively splits features at points that maximize information gain
    while satisfying the MDL stopping criterion. Returns bin indices
    suitable for one-hot encoding or direct use.

    Parameters
    ----------
    config:
        FeatureConfig instance.
    max_bins:
        Maximum number of bins (default 50).
    min_samples_per_bin:
        Minimum samples per bin (default 10).
    """

    def __init__(self, config: Any, max_bins: int = 50, min_samples_per_bin: int = 10):
        super().__init__(config)
        self.max_bins = max_bins
        self.min_samples_per_bin = min_samples_per_bin
        self.binning_configs_: dict[str, dict] = {}
        self.numerical_cols_: list[str] = []
        self.fill_values_: dict[str, float] = {}
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> MDLPTransformer:
        if y is None:
            raise ValueError("MDLP requires a target y.")

        self.numerical_cols_ = self.get_numerical_cols(X)
        self.binning_configs_.clear()
        self.fill_values_.clear()

        target = pd.Series(y, index=X.index).to_numpy()

        for col in self.numerical_cols_:
            if col not in X.columns:
                continue
            data = X[col].dropna()
            if data.empty or data.nunique(dropna=True) <= 1:
                continue

            self.fill_values_[col] = float(X[col].median(skipna=True))
            x_vals = pd.to_numeric(X[col], errors="coerce").to_numpy()

            edges = mdlp_edges(x_vals, target, max_bins=self.max_bins)
            valid_edges = _enforce_min_support_edges(
                x_vals, edges, self.min_samples_per_bin
            )
            self.binning_configs_[col] = {
                "edges": valid_edges,
                "n_bins": len(valid_edges) - 1,
            }

        self.is_fitted = True
        return self

    @require_fitted
    def transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        features = {}
        for col, info in self.binning_configs_.items():
            if col not in X.columns:
                continue
            col_data = pd.to_numeric(X[col], errors="coerce")
            col_data = col_data.fillna(self.fill_values_.get(col, 0.0))
            edges = info["edges"]
            binned = _digitize_edges(col_data.to_numpy(), edges)
            features[f"{col}_mdlp"] = binned.astype(int)
        return pd.DataFrame(features, index=X.index)

    def get_bin_edges(self, col: str) -> np.ndarray | None:
        """Return bin edges for a column."""
        info = self.binning_configs_.get(col)
        if info is None:
            return None
        return info["edges"]
