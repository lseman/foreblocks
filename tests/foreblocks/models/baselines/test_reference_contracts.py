"""Local regressions identified by the Time-Series-Library comparison."""

import pytest
import torch

from foreblocks.models.baselines import (
    DLinear,
    SegRNN,
    TemporalFusionTransformer,
    TimeMixer,
    TimeXer,
    TSMixer,
)


@pytest.mark.parametrize("kernel", [4, 25])
def test_short_decomposition_preserves_time(kernel):
    x = torch.randn(3, 5, 2)
    trend = DLinear._moving_average(x, kernel)
    assert trend.shape == x.shape
    assert DLinear(7, ma_kernel=kernel)(x).shape == (3, 7, 2)


def test_replicated_endpoint():
    series = torch.tensor([1.0, 4.0, 7.0]).view(1, 3, 1)
    actual = DLinear._moving_average(series, 3, "replicate")
    torch.testing.assert_close(actual.flatten(), torch.tensor([2.0, 4.0, 6.0]))


def test_reference_mixer_skips_window_scaling():
    model = TSMixer(16, 8, 3, variant="tslib").eval()
    x = torch.randn(2, 16, 3)
    torch.testing.assert_close(
        model(x), model.head(model.blocks(x).transpose(1, 2)).transpose(1, 2)
    )


def test_segrnn_segment_layout_and_gradients():
    model = SegRNN(24, 16, 3, hidden=16).eval()
    x = torch.randn(2, 24, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 16, 3)
    torch.testing.assert_close(model(x + 2), y + 2)
    y.square().sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError, match="divisible"):
        SegRNN(25, 16, 3)


def test_tft_respects_forecast_boundary_with_mixed_variable_widths():
    model = TemporalFusionTransformer(
        pred_len=6,
        d_model=16,
        n_heads=2,
        n_layers_enc=1,
        n_layers_dec=1,
        dim_ff=32,
        num_obs_vars=2,
        d_obs_per_var=2,
        num_known_in_vars=1,
        num_known_out_vars=1,
        d_known_per_var=3,
        num_static_vars=1,
    ).eval()
    hist = {
        "target": torch.randn(2, 24, 1),
        "observed": torch.randn(2, 24, 2, 2),
        "known": torch.randn(2, 24, 1, 3),
    }
    future = {"known": torch.randn(2, 6, 1, 3)}
    static = torch.randn(2, 1, 1)
    teacher = torch.randn(2, 6, 1, requires_grad=True)
    result = model(
        hist, future, static, teacher_forcing_target=teacher, return_selection=True
    )
    assert result["y"].shape == (2, 6, 1)
    assert result["w_enc"].shape == (2, 24, 4)
    assert result["w_dec"].shape == (2, 6, 2)
    result["y"][:, 3].sum().backward()
    assert teacher.grad[:, :3].abs().sum() > 0
    assert teacher.grad[:, 3:].count_nonzero() == 0
    with pytest.raises(ValueError, match="teacher_forcing_target"):
        model(hist, future, static, teacher_forcing_target=teacher[:, :5])


@pytest.mark.parametrize("cls", [TimeMixer, TimeXer])
@pytest.mark.parametrize("quantiles", [None, (0.1, 0.5, 0.9)])
def test_reversible_multivariate_output(cls, quantiles):
    model = cls(
        pred_len=8,
        in_channels=2,
        out_channels=2,
        d_model=16,
        instance_norm_time=True,
        quantiles=quantiles,
    ).eval()
    x = torch.randn(2, 96, 2)
    shift = torch.tensor([2.0, -3.0])
    expected = shift.repeat_interleave(len(quantiles) if quantiles else 1)
    torch.testing.assert_close(
        model(x + shift), model(x) + expected, atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError, match="matching"):
        cls(pred_len=8, in_channels=2, out_channels=1, instance_norm_time=True)
