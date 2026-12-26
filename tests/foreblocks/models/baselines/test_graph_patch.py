import pytest
import torch

from foreblocks.models.baselines import ForecastConfig, PAttn, TimeFilter


@pytest.mark.parametrize("cls", [TimeFilter, PAttn])
def test_patch_forecast_contract(cls):
    cfg = ForecastConfig(24, 7, 3, d_model=16, patch_len=6, stride=3)
    model = cls(cfg).eval()
    x = torch.randn(2, 24, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 7, 3)
    shift = torch.tensor([1.0, -2.0, 3.0])
    torch.testing.assert_close(model(x + shift), y + shift, atol=1e-5, rtol=1e-5)
    y.mean().backward()
    assert x.grad.isfinite().all()
    with pytest.raises(ValueError, match="Expected"):
        model(x[:, :-1])
    if cls is PAttn:
        assert len(model.encoder.attn_layers) == 1
        torch.testing.assert_close(model(x.flip(-1)), y.flip(-1))


def test_timefilter_routes_and_trains_experts():
    model = TimeFilter(ForecastConfig(24, 5, 3, patch_len=6, d_model=16))
    assert model.relations.shape == (12, 3, 12)
    assert model.relations[0].sum(-1).tolist() == [2, 3, 6]
    torch.testing.assert_close(
        model.relations.sum(1), 1 - torch.eye(12, dtype=torch.long)
    )
    y, aux = model(torch.randn(2, 24, 3), return_aux=True)
    assert aux.ndim == 0 and aux > 0
    (y.square().mean() + 0.05 * aux).backward()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_timefilter_rejects_crossing_channel_boundaries():
    with pytest.raises(ValueError, match="divisible"):
        TimeFilter(ForecastConfig(23, 5, 3, patch_len=6))
