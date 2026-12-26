"""Regression tests for hierarchical interpolation and channel sharing."""

import pytest
import torch

from foreblocks.models.baselines import NHiTS


@pytest.mark.parametrize("mode", ["nearest", "linear", "cubic"])
def test_uneven_windows_match_independent_channels(mode):
    model = NHiTS(input_size=17, pred_len=7, mlp_units=[16], interpolation_mode=mode)
    x = torch.randn(2, 17, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 7, 3)
    with torch.no_grad():
        expected = torch.cat([model(channel) for channel in x.split(1, dim=2)], dim=2)
    torch.testing.assert_close(y, expected)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for parameter in model.parameters():
        assert torch.isfinite(parameter.grad).all()


def test_coarse_to_fine_residuals():
    model = NHiTS(input_size=17, pred_len=7, mlp_units=[16])
    assert [block.n_theta_forecast for block in model.blocks] == [1, 3, 7]
    assert all(block.n_theta_backcast == 17 for block in model.blocks)
    x = torch.randn(2, 17, 1)
    residual = x.squeeze(-1).flip(-1)
    forecasts = [x[:, -1, :]]
    for block in model.blocks:
        backcast, forecast = block(residual)
        forecasts.append(forecast)
        residual = residual - backcast
    torch.testing.assert_close(model(x).squeeze(-1), sum(forecasts))
