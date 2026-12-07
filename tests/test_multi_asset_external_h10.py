import numpy as np
import pytest

from run_multi_asset_external_h10 import compare


def predictions(error):
    actual=np.arange(60,dtype=float).reshape(6,10)+1
    return {"actual":actual,"predicted":actual+error,
            "origins":np.arange(6),"target_indices":np.arange(60).reshape(6,10)}


def test_additional_asset_comparison_preserves_native_units_and_skill():
    result=compare(predictions(1),predictions(2))
    assert result["finite_dtarts"]
    assert result["dtarts_mae"]==1
    assert result["dtarts_rmse"]==1
    assert result["dtarts_mse"]==1
    assert result["baseline_mae"]==2
    assert result["mae_skill_pct"]==50


@pytest.mark.parametrize("field",["actual","origins","target_indices"])
def test_additional_asset_comparison_rejects_misaligned_targets(field):
    baseline=predictions(2)
    baseline[field]=baseline[field]+1
    with pytest.raises(ValueError,match="unaligned"):
        compare(predictions(1),baseline)


def test_nonfinite_search_is_retained_as_failure_without_a_replacement():
    method=predictions(1)
    method["predicted"][0,0]=np.nan
    result=compare(method,predictions(2))
    assert not result["finite_dtarts"]
    assert result["baseline_mae"]==2
    assert "dtarts_mae" not in result
