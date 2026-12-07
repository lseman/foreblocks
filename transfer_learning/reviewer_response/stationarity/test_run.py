"""Independent checks for stationarity test interpretation and affine invariance."""
import numpy as np
import pytest
from run import classify,test_series as evaluate_series


def test_opposite_null_hypotheses_are_interpreted_jointly():
    assert classify(.001,.1)=='consistent_with_stationarity'
    assert classify(.4,.01)=='consistent_with_nonstationarity'
    assert classify(.001,.01)=='conflicting_rejections'
    assert classify(.4,.1)=='inconclusive_neither_rejects'


def test_adf_and_kpss_do_not_change_with_affine_standardization():
    x=np.random.default_rng(81).normal(size=700)
    a=evaluate_series(x)
    b=evaluate_series((x-17.)/8.)
    for key in ['adf_statistic','adf_p','kpss_statistic','kpss_p']:
        np.testing.assert_allclose(a[key],b[key],rtol=1e-8,atol=1e-10)
    assert a['adf_lag']==b['adf_lag']
    assert a['kpss_lag']==b['kpss_lag']


def test_nonfinite_and_constant_inputs_are_not_silently_tested():
    with pytest.raises(ValueError,match='Nonfinite'):
        evaluate_series(np.r_[np.arange(600.),np.nan])
    with pytest.raises(ValueError,match='Constant'):
        evaluate_series(np.ones(600))
