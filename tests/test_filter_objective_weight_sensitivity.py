import numpy as np
import optuna
import pandas as pd

from foreblocks.processing.auto_filter import tune_filter
from run_filter_objective_weight_sensitivity import DEFAULT, scenarios, search


def test_default_experiment_matches_production_selector():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rng = np.random.default_rng(17)
    x = pd.Series(np.sin(np.arange(128)/7)+rng.normal(0,.12,128), name="training")
    expected = tune_filter(x, n_trials=12, seed=11, families=("gaussian","whittaker"))
    actual = search(x, DEFAULT, trials=12, seed=11).best_trial
    assert actual.user_attrs["filter"] == expected.name
    assert actual.user_attrs["params"] == expected.params
    np.testing.assert_allclose(actual.value, expected.objective_value, rtol=1e-12)


def test_sensitivity_design_changes_one_coefficient_per_scenario():
    configs = list(scenarios())
    assert len(configs) == 13
    assert configs[0] == ("default", DEFAULT)
    for _, weights in configs[1:]:
        changed = [key for key in DEFAULT if weights[key] != DEFAULT[key]]
        assert len(changed) == 1
        assert weights[changed[0]]/DEFAULT[changed[0]] in (.5,2.)
