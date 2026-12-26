"""Regression coverage for phase-aware forecasts and MultiPatchFormer."""

from dataclasses import replace

import pytest
import torch

from foreblocks.models.baselines import (
    GTR,
    CycleNet,
    ForecastConfig,
    MultiPatchFormer,
    SparseTSF,
    TQNet,
)

CONFIG = ForecastConfig(96, 24, 3, label_len=0, d_model=16, d_ff=32, dropout=0.0)


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (CycleNet, {}),
        (CycleNet, {"model_type": "mlp"}),
        (GTR, {}),
        (GTR, {"individual": True}),
        (TQNet, {}),
    ],
)
def test_origin_follows_batch_rows(cls, kwargs):
    torch.manual_seed(17)
    model = cls(replace(CONFIG, seq_len=28), period=7, **kwargs).eval()
    with torch.no_grad():
        model.cycle.normal_()
    x = torch.randn(3, 28, 3, requires_grad=True)
    origin = torch.tensor([0, 3, 6])
    y = model(x, origin)
    assert y.shape == (3, 24, 3)
    torch.testing.assert_close(model(x.flip(0), origin.flip(0) + 7), y.flip(0))
    assert not torch.allclose(model(x, origin + 1), y)
    y.square().mean().backward()
    assert x.grad.isfinite().all()
    assert model.cycle.grad.abs().sum() > 0
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    for invalid in (origin[:1], origin.float()):
        with pytest.raises(ValueError, match="cycle_index"):
            model(x, invalid)


def test_cyclenet_forecast_phase_after_partial_period():
    cfg = replace(CONFIG, seq_len=5, pred_len=4, enc_in=1, use_norm=False)
    model = CycleNet(cfg, period=3)
    with torch.no_grad():
        model.cycle.copy_(torch.arange(3.0)[:, None])
        model.model.weight.zero_()
        model.model.bias.zero_()
    actual = model(torch.zeros(2, 5, 1), torch.tensor([0, 2]))
    torch.testing.assert_close(
        actual.squeeze(-1), torch.tensor([[2.0, 0.0, 1.0, 2.0], [1.0, 2.0, 0.0, 1.0]])
    )


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_sparsetsf_channel_independence(kind):
    model = SparseTSF(CONFIG, model_type=kind)
    if kind == "linear":
        assert sum(p.numel() for p in model.parameters()) == 25 + 4
    x = torch.randn(2, 96, 3, requires_grad=True)
    y = model(x)
    torch.testing.assert_close(model(x.flip(-1) + 2), y.flip(-1) + 2)
    y[:, :, 0].square().mean().backward()
    assert x.grad[..., 1:].count_nonzero() == 0
    assert x.grad[..., 0].abs().sum() > 0


def test_multiscale_patches_and_chunk_remainder():
    model = MultiPatchFormer(replace(CONFIG, pred_len=27)).eval()
    x = torch.randn(2, 96, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 27, 3)
    torch.testing.assert_close(model(x + 1), y + 1)
    y[:, -1].sum().backward()
    assert x.grad.isfinite().all()
    assert all(layer[1].weight.grad.abs().sum() > 0 for layer in model.scales)
    assert all(head.weight.grad.abs().sum() > 0 for head in model.heads)


def test_invalid_shapes():
    with pytest.raises(ValueError, match="period"):
        SparseTSF(CONFIG, period=7)
    with pytest.raises(ValueError, match="four"):
        TQNet(replace(CONFIG, seq_len=27))
    with pytest.raises(ValueError, match="aligned"):
        MultiPatchFormer(replace(CONFIG, seq_len=48))
