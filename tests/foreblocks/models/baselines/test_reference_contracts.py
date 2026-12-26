"""Local regressions identified by the Time-Series-Library comparison."""

import pytest
import torch

from foreblocks.models.baselines import (
    DLinear,
    ForecastConfig,
    SegRNN,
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


def test_mixer_joint_normalization():
    model = TSMixer(16, 8, 3, depth=1).eval()
    x = torch.randn(2, 16, 3, requires_grad=True)
    block = model.blocks[0]

    def norm(t):
        return torch.nn.functional.layer_norm(t, (16, 3), eps=1e-3)

    t = x + block.time[0](norm(x).mT).relu().mT
    f = t + block.features[4](block.features[1](norm(t)).relu())
    y = model(x)
    torch.testing.assert_close(y, model.head(f.mT).mT)
    y.sum().backward()
    assert x.grad.isfinite().all()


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


@pytest.mark.parametrize("cls", [TimeMixer, TimeXer])
def test_reversible_multivariate_output(cls):
    model = cls(ForecastConfig(96, 8, 2, d_model=16)).eval()
    x = torch.randn(2, 96, 2)
    shift = torch.tensor([2.0, -3.0])
    torch.testing.assert_close(model(x + shift), model(x) + shift, atol=1e-5, rtol=1e-5)


def test_dlinear_starts_with_shared_mean_projection():
    x = torch.randn(2, 17, 3)
    model = DLinear(5, bias=False)
    torch.testing.assert_close(model(x), x.mean(dim=1, keepdim=True).expand(-1, 5, -1))
    assert model.W_season.shape == model.W_trend.shape == (5, 17)
