import numpy as np
import pytest

from foretools.bohb.tpe import TPE, TPEConf


@pytest.mark.parametrize("joint", [True, False])
def test_batch_matches_individual_with_constraints(joint):
    sampler = TPE(
        {
            "x": ("float", (-2.0, 2.0)),
            "y": ("float", (0.0, 3.0)),
            "mode": ("choice", ["on", "off"]),
            "k": ("int", (0, 999), {"parent": "mode", "value": "on"}),
        },
        TPEConf(
            extra={
                "multivariate": joint,
                "seed": 4,
                "warping": True,
                "local_bandwidth": True,
            },
            constraints={
                "soft_constraints": [lambda c: c["x"]],
                "soft_penalty_weight": 2.0,
            },
        ),
    )
    obs = [sampler._sample_prior() for _ in range(64)]
    good = sampler._build_models(obs[:32], None)
    bad = sampler._build_models(obs[32:], None)
    assert ("__joint__" in good) == joint
    samples = [*obs[:8], {"mode": "off", "x": 0.2}]
    actual = sampler._acq_ratio_batch(samples, good, bad)
    expected = [sampler._acq_ratio(c, good, bad) for c in samples]
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


def test_cache_tracks_fitted_models_and_observations():
    sampler = TPE({"x": ("float", (0.0, 10.0))}, TPEConf(batch={"acq_cache_size": 2}))
    x = {"x": 1.0}
    a = sampler._build_models([x], None)
    b = sampler._build_models([{"x": 9.0}], None)
    assert sampler._acq_ratio(x, a, b) > sampler._acq_ratio(x, b, a)
    assert sampler._acq_cache
    sampler.observe(x, 2.0)
    assert not sampler._acq_cache


def test_empty_integer_density_uses_uniform_prior():
    sampler = TPE({"steps": ("int", (0, 999))})
    model = sampler._build_models([], None)["steps"]
    assert model.log_pdf(100) == pytest.approx(-np.log(1000))


def test_recent_models_use_arrival_order(monkeypatch):
    sampler = TPE(
        {"x": ("float", (0.0, 20.0))},
        TPEConf(
            extra={
                "seed": 7,
                "multi_scale": True,
                "n_startup_trials": 3,
                "recent_frac": 0.25,
                "multivariate": False,
            }
        ),
    )
    for i in range(20):
        sampler.observe({"x": float(i)}, 20 - i)
    seen = []
    build = sampler._build_models

    def capture(configs, weights, model_tag=""):
        if model_tag.startswith("recent_"):
            seen.extend(c["x"] for c in configs)
        return build(configs, weights, model_tag)

    monkeypatch.setattr(sampler, "_build_models", capture)
    sampler.suggest()
    assert sorted(seen) == list(range(15, 20))
