from __future__ import annotations

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import make_purged_forecast_splits
from run_reviewer_experiments import confirmation_split_kwargs


def test_calendar_confirmation_starts_exactly_at_declared_boundary() -> None:
    timestamps = pd.date_range(
        "2025-01-01 00:00:00", periods=15_312, freq="h"
    ).to_numpy()
    kwargs = confirmation_split_kwargs(timestamps, "2025-12-01 00:00:00")
    splits = make_purged_forecast_splits(
        np.arange(len(timestamps), dtype=float),
        lookback=50,
        horizon=15,
        **kwargs,
    )

    assert splits.validation_target_end == 8_016
    assert splits.test.origins[0] == 8_016
    assert timestamps[splits.test.origins[0]] == np.datetime64(
        "2025-12-01T00:00:00"
    )
