import numpy as np
import pandas as pd
import pytest

from summarize_common_october import check_october_window, select_by_validation


def test_selection_ignores_external_error_and_records_numerical_fallback():
    frame = pd.DataFrame([
        {"source": "solar", "horizon": 10, "seed": 11, "validation_loss": 0.01,
         "finite_predictions": False, "combined_mae": np.nan},
        {"source": "solar", "horizon": 10, "seed": 23, "validation_loss": 0.02,
         "finite_predictions": True, "combined_mae": 100},
        {"source": "solar", "horizon": 10, "seed": 37, "validation_loss": 0.03,
         "finite_predictions": True, "combined_mae": 1},
    ])
    selected = select_by_validation(frame).iloc[0]
    assert selected.seed == 23
    assert selected.lowest_validation_seed == 11
    assert selected.rejected_nonfinite_seeds == [11]
    frame.loc[frame.seed == 37, "combined_mae"] = 1000
    assert select_by_validation(frame).iloc[0].seed == 23


@pytest.mark.parametrize("horizon", [5, 10, 15])
def test_common_october_window_rejects_boundary_shift(horizon):
    origins = np.arange(15312, 15912 - horizon + 1)
    member = {"origins": origins, "target_indices": origins[:, None] + np.arange(horizon)}
    check_october_window(member, horizon)
    member["target_indices"] += 1
    with pytest.raises(ValueError, match="target timestamps"):
        check_october_window(member, horizon)
