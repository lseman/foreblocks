"""Behavior checks for target separation, regime calibration and paired resampling."""
import numpy as np

from analyze import block_bootstrap
from study import descriptors, fold_indices, make_windows, regimes


def test_split_target_timestamps_do_not_overlap():
    scored = []
    for fractions in ((.4,.5,.6),(.6,.7,.8),(.8,.9,1.)):
        train, dev, score = fold_indices(6960, fractions)
        timestamps = [set((indices[:,None]+np.arange(50,55)).ravel()) for indices in (train,dev,score)]
        assert not timestamps[0] & timestamps[1]
        assert not timestamps[1] & timestamps[2]
        assert not timestamps[0] & timestamps[2]
        assert len(score)==692
        scored.append(timestamps[2])
    assert all(not scored[a] & scored[b] for a in range(3) for b in range(a+1,3))


def test_windows_preserve_last_reference_and_targets():
    x,y=make_windows(np.arange(100,dtype=np.float32))
    np.testing.assert_array_equal(x[0],np.arange(50))
    np.testing.assert_array_equal(y[0],np.arange(50,55))
    np.testing.assert_array_equal(y[-1],np.arange(95,100))
    np.testing.assert_array_equal(descriptors(x,y)['persistence_error'],np.full(len(x),11.))


def test_thresholds_use_training_only_and_observable_regimes_ignore_future_targets():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(100,50))
    y=rng.normal(size=(100,5))
    train=np.arange(60)
    masks,thresholds,_=regimes(x,y,train)
    changed=y.copy()
    changed[60:]=1000
    masks2,thresholds2,_=regimes(x,changed,train)
    assert thresholds==thresholds2
    for key in ('volatility','trend','last_jump'):
        np.testing.assert_array_equal(masks[f'high_{key}'],masks2[f'high_{key}'])
        assert np.all(masks[f'high_{key}'] ^ masks[f'other_{key}'])
    assert masks2['high_persistence_error'][60:].all()


def test_bootstrap_preserves_pairing_for_identical_arms():
    rng=np.random.default_rng(7)
    a=rng.uniform(size=(2,4,30,3))
    masks=np.ones((2,30,2),dtype=bool)
    masks[0,:10,1]=False
    masks[1,15:,1]=False
    difference,reduction=block_bootstrap(a,a,masks,7,draws=111)
    np.testing.assert_array_equal(difference,0)
    np.testing.assert_array_equal(reduction,0)


def test_bootstrap_conditional_denominator_and_seed_weights():
    a=np.full((2,4,30,3),2.)
    b=np.ones_like(a)
    masks=np.ones((2,30,2),dtype=bool)
    masks[0,:10,1]=False
    masks[1,15:,1]=False
    difference,reduction=block_bootstrap(a,b,masks,7,draws=111)
    np.testing.assert_allclose(difference,1)
    np.testing.assert_allclose(reduction,-100)
