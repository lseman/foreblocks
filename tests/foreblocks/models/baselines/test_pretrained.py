"""Exercise optional backend tensor contracts without downloads."""

import sys
from types import SimpleNamespace

import pytest
import torch

from foreblocks.models.baselines.pretrained import load_pretrained


@pytest.mark.parametrize("name", ["chronos-2", "timesfm-2.5", "moirai-2"])
def test_preserves_batch_and_channel_order(name, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert kwargs["local_files_only"]
            return cls()

        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            return None, list(inputs[:, :, -prediction_length:])

        quantile_levels = (0.1, 0.5, 0.9)

    class Times:
        def __init__(self, torch_compile):
            pass

        def load_checkpoint(self, path):
            pass

        def compile(self, config):
            pass

        def forecast(self, horizon, inputs):
            import numpy as np

            return np.stack(inputs)[:, -horizon:], None

    class Moirai(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["target_dim"] == 1
            self.horizon = kwargs["prediction_length"]

        def forward(self, past_target, past_observed_target, past_is_pad):
            assert past_observed_target.all() and not past_is_pad.any()
            y = past_target[:, -self.horizon :, 0]
            return torch.stack([y - 1, y, y + 1], dim=1)

    monkeypatch.setitem(
        sys.modules, "chronos", SimpleNamespace(Chronos2Pipeline=Pipeline)
    )
    monkeypatch.setitem(
        sys.modules,
        "timesfm",
        SimpleNamespace(ForecastConfig=dict, TimesFM_2p5_200M_torch=Times),
    )
    monkeypatch.setitem(
        sys.modules,
        "uni2ts.model.moirai2",
        SimpleNamespace(Moirai2Module=Pipeline, Moirai2Forecast=Moirai),
    )
    predict = load_pretrained(name, tmp_path, 11, 3, 4)
    x = torch.arange(88, dtype=torch.float64).reshape(2, 11, 4)
    torch.testing.assert_close(predict(x), x[:, -3:])
    with pytest.raises(ValueError, match="Expected finite"):
        predict(x[:, :8])
