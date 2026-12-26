import numpy as np
import pandas as pd
import pytest
import torch

from foreblocks.models.baselines import CycleNet, ForecastConfig, SeasonalNaive
from foretools import NPTimeseriesNFBenchmark, backtest
from foretools.benchmarking.benchmark import _window_rmse


def test_rolling_origin_history_only_and_sample_offsets():
    x = torch.arange(18.0).view(-1, 1)
    cyclic = CycleNet(ForecastConfig(4, 2, 1, use_norm=False), period=3)
    with torch.no_grad():
        cyclic.model.weight.zero_()
        cyclic.model.bias.zero_()
        cyclic.cycle[:, 0] = torch.arange(3.0)
    cyclic.model.eval()
    models = {"last": SeasonalNaive(2), "cycle": cyclic}
    frame = backtest(
        models, x, start=6, lookback=4, horizon=2, offset=11, batch_size=2, stride=2
    )
    last = frame[frame.model == "last"]
    assert list(last.origin) == [17, 19, 21, 23, 25, 27]
    np.testing.assert_allclose(last.mse, 2.5)
    np.testing.assert_allclose(last.mae, 1.5)
    expected = [
        np.mean((np.arange(i, i + 2) - np.arange(i + 11 + 4, i + 13 + 4) % 3) ** 2)
        for i in range(6, 17, 2)
    ]
    np.testing.assert_allclose(frame[frame.model == "cycle"].mse, expected)
    assert cyclic.training and not cyclic.model.training


def test_reject_invalid_horizon_and_restore_mode():
    model = SeasonalNaive(1)
    with pytest.raises(ValueError, match="shaped"):
        backtest({"bad": model}, torch.ones(12, 1), start=6, lookback=4, horizon=2)
    assert model.training


def test_transforms_learn_only_from_training_prefix():
    x = np.random.default_rng(2).normal(size=(100, 2))
    y = x.copy()
    y[80:] += 1000
    settings = dict(normalize=True, detrend=True, series_names=["z", "a"])
    first = NPTimeseriesNFBenchmark(x, **settings)
    second = NPTimeseriesNFBenchmark(y, **settings)
    pd.testing.assert_frame_equal(first._train_df, second._train_df)
    frame = first._df_norm_full
    restored = first._denorm_vectorized(frame.unique_id, frame.ds, frame.y)
    np.testing.assert_allclose(restored, x.T.flatten(), atol=1e-6)
    with pytest.raises(ValueError, match="step_size"):
        first.run(step_size=0)


def test_window_rmse_groups_overlapping_predictions_by_cutoff():
    data = pd.DataFrame({"cutoff": [1, 1, 2], "a": [1, 2, 3], "b": [4, 6, 3]})
    assert _window_rmse(data, "a", "b") == {"1": pytest.approx(np.sqrt(12.5)), "2": 0.0}


def test_cross_validation_round_trip(monkeypatch):
    import sys
    from types import SimpleNamespace

    class Identity:
        def __init__(self, **kwargs):
            self.h = kwargs["h"]

    class Backend:
        def __init__(self, models, freq):
            self.h = models[0].h

        def cross_validation(self, df, **kwargs):
            last = df.groupby("unique_id").tail(self.h)
            return last.assign(Identity=last.y, cutoff=1)

    monkeypatch.setitem(
        sys.modules, "neuralforecast", SimpleNamespace(NeuralForecast=Backend)
    )
    x = np.random.default_rng(6).normal(size=(100, 2))
    bench = NPTimeseriesNFBenchmark(
        x, horizon=5, series_names=["ds", "y"], normalize=True, detrend=True
    )
    for scores in bench.run(models=[(Identity, "Identity")]):
        assert scores.loc["Identity", "N_Points"] == 10
        assert scores.loc["Identity", "RMSE"] < 1e-5
