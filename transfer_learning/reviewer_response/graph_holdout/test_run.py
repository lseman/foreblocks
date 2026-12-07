"""Independent numerical and missing-observation checks for the graph diagnostic."""
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
from run import MAXLAG, ftest_from_gram, lagged, pair_gram


def test_f_tests_match_statsmodels_on_same_regression_rows():
    rng=np.random.default_rng(301)
    x=rng.normal(size=1200)
    y=np.zeros(1200)
    for t in range(2,len(y)):
        y[t]=.4*y[t-1]+.5*x[t-2]+rng.normal()
    g,n=pair_gram(lagged(y),lagged(x))
    for p in (1,3,12,48):
        pv,f=ftest_from_gram(g,n,p)
        ref=grangercausalitytests(np.column_stack([y,x])[MAXLAG-p:],maxlag=[p])[p][0]['ssr_ftest']
        np.testing.assert_allclose([f,pv],ref[:2],rtol=1e-7,atol=1e-10)


def test_missing_observations_exclude_every_affected_lag_row():
    rng=np.random.default_rng(9)
    a=rng.normal(size=1200)
    b=rng.normal(size=1200)
    a[600]=np.nan
    _,n=pair_gram(lagged(a),lagged(b))
    assert n==1200-MAXLAG-(MAXLAG+1)


def test_discovery_and_confirmation_lagged_designs_share_no_raw_indices():
    # diff[t] uses raw[t-1] and raw[t]. Exclude diff[CUT] at the boundary.
    cut=2692
    raw_indices=np.arange(4488,dtype=float)
    discovery_diffs=raw_indices[1:cut]
    confirmation_diffs=raw_indices[cut+1:]
    discovery=lagged(discovery_diffs)
    confirmation=lagged(confirmation_diffs)
    assert int(discovery.max())==cut-1
    assert int(confirmation.min())-1==cut
