"""Weight of Evidence (WoE) encoding for binary classification.

Computes per-category WoE values with smoothing, and optionally Information
Value (IV) for feature selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .support import BaseFeatureTransformer, require_fitted
from .support.binning_strategies import _weight_of_evidence


class WeightOfEvidenceTransformer(BaseFeatureTransformer):
    """
    Weight of Evidence encoding for binary classification.

    For each category, computes:
        WoE = ln(P(category|event) / P(category|non-event))

    With Laplace smoothing to handle zero counts.

    Parameters
    ----------
    config:
        FeatureConfig instance.
    smoothing:
        Laplace smoothing factor (default 1e-6).
    """

    def __init__(self, config: Any, smoothing: float = 1e-6):
        super().__init__(config)
        self.smoothing = smoothing
        self.woe_map_: dict[str, dict[str, float]] = {}
        self.iv_: dict[str, float] = {}
        self.global_event_rate_ = 0.0
        self.categorical_cols_: list[str] = []
        self.is_fitted = False

    def fit(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> WeightOfEvidenceTransformer:
        if y is None:
            raise ValueError("WoE requires a binary target y.")

        target = pd.Series(y, index=X.index)
        valid = target.notna()
        classes, encoded = np.unique(target[valid], return_inverse=True)
        if len(classes) != 2:
            raise ValueError("WoE requires a binary target (exactly 2 unique values).")
        self.categorical_cols_ = self.get_categorical_cols(X)
        self.global_event_rate_ = float(encoded.mean())
        self.woe_map_.clear()
        self.iv_.clear()
        for col in self.categorical_cols_:
            codes, labels = pd.factorize(
                X.loc[valid, col].astype("string").fillna("MISSING")
            )
            values, iv = _weight_of_evidence(
                codes, encoded, len(labels), self.smoothing
            )
            self.woe_map_[col] = dict(zip(labels, values.tolist(), strict=True))
            self.iv_[col] = iv

        self.is_fitted = True
        return self

    @require_fitted
    def transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        features = {}

        for col in self.categorical_cols_:
            if col not in X.columns or col not in self.woe_map_:
                continue
            s = X[col].astype("string").fillna("MISSING")
            woe_vals = s.map(self.woe_map_[col]).fillna(0.0)
            features[f"{col}_woe"] = woe_vals.to_numpy()

        return pd.DataFrame(features, index=X.index)

    def get_feature_iv(self) -> pd.Series:
        """Return Information Value per feature."""
        return pd.Series(self.iv_, name="iv").sort_values(ascending=False)

    def get_woe_map(self, col: str) -> dict[str, float] | None:
        """Return the WoE mapping for a specific column."""
        return self.woe_map_.get(col)
