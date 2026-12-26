"""Contracts from the ServiceNow N-BEATS and cchallu N-BEATSx models."""

import pytest
import torch

from foreblocks.models.baselines import NBEATS, NBEATSInterpretable, NBEATSx


def test_generic_identity_and_reversed_residuals():
    model = NBEATS(5, 3, n_blocks=2, hidden_size=8)
    history = torch.randn(3, 5)
    residual = history.flip(1)
    expected = history[:, -1:]
    for block in model.blocks:
        backcast, forecast = block.layers(residual).split([5, 3], dim=1)
        residual = residual - backcast
        expected = expected + forecast
    torch.testing.assert_close(model(history), expected)


def test_interpretable_shares_weights_and_uses_signed_horizon_grid():
    model = NBEATSInterpretable(17, 7, n_harmonics=2, hidden_size=8)
    short = NBEATSInterpretable(
        17, 7, trend_blocks=1, season_blocks=1, n_harmonics=2, hidden_size=8
    )
    short.load_state_dict(model.state_dict())
    block = model.season_block
    # DC and harmonics 1, 1.5, 2, 2.5, 3 per horizon.
    freqs = torch.tensor([0.0, 1.0, 1.5, 2.0, 2.5, 3.0])
    phase = 2 * torch.pi * freqs / 7
    torch.testing.assert_close(
        block.backcast_basis[1], torch.cat([phase.cos(), -phase.sin()])
    )
    torch.testing.assert_close(
        block.forecast_basis[1], torch.cat([phase.cos(), phase.sin()])
    )
    history = torch.randn(4, 17)
    parts = model.decompose(history)
    torch.testing.assert_close(model(history), parts["trend"] + parts["seasonality"])
    assert not torch.allclose(model(history), short(history))


@pytest.mark.parametrize("mode", ["linear", "tcn"])
def test_exogenous_basis_and_gradients(mode):
    model = NBEATSx(17, 7, 2, exog_mode=mode, hidden_size=8, n_filters=4)
    y = torch.randn(3, 17, requires_grad=True)
    past = torch.randn(3, 17, 2)
    future = torch.randn(3, 7, 2, requires_grad=True)
    parts = model.decompose(y, past, future)
    forecast = model(y, past, future)
    torch.testing.assert_close(
        forecast,
        parts["level"] + parts["trend"] + parts["seasonality"] + parts["exogenous"],
    )
    forecast.sum().backward()
    assert y.grad.isfinite().all() and future.grad.isfinite().all()
    if mode == "tcn":
        encoder = model.exog_stack[0].encoder
        # Future basis elements cannot affect the past or earlier future steps.
        source = torch.cat([past.flip(1), future], dim=1).mT
        torch.testing.assert_close(encoder(source)[..., :19], encoder(source[..., :19]))
    else:
        torch.testing.assert_close(
            model(y, past, future * 2), forecast + parts["exogenous"]
        )
    with pytest.raises(ValueError, match="covariates"):
        model.decompose(y, past, future[:, :-1])
