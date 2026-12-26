"""Forecasting regressions for ModernTCN temporal filters and SOFTS tokens."""

import pytest
import torch
from torch.nn import functional as F

from foreblocks.models.baselines import SOFTS, ModernTCN


def test_modern_patch_padding_and_shared_batch_statistics():
    model = ModernTCN(16, 5, 3, width=4, kernel=7, small_kernel=3).eval()
    x = torch.randn(2, 16, 3)
    block = model.blocks[0]
    assert block.norm.num_features == 4
    assert block.features[0].groups == 3
    assert block.variables[0].groups == 4
    # Four stride-4 patches including the final right-padded patch.
    windows = F.pad(x.mT, (0, 4), mode="replicate").unfold(-1, 8, 4)
    stem = model.stem[0]
    z = F.linear(windows, stem.weight.squeeze(1), stem.bias).mT
    z = model.stem[1](z.flatten(0, 1)).reshape(2, 3, 4, 4)
    t = z.flatten(1, 2)
    t = block.large(t) + block.small(t)
    t = block.norm(t.reshape(6, 4, 4))
    t = block.features(t.reshape(2, 12, 4)).reshape(2, 3, 4, 4)
    t = block.variables(t.transpose(1, 2).reshape(2, 12, 4))
    expected = z + t.reshape(2, 4, 3, 4).transpose(1, 2)
    torch.testing.assert_close(model.forecast(x), model.head(expected.flatten(2)).mT)


def test_modern_revin_detaches_statistics():
    model = ModernTCN(17, 5, 2, width=3, small_kernel=None).eval()
    x = torch.randn(2, 17, 2, requires_grad=True)
    with torch.no_grad():
        model.head[0].weight.zero_()
    model(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


def test_softs_history_tokens_are_not_targets():
    model = SOFTS(17, 7, 2, hidden=8, core_dim=3, d_ff=11).eval()
    x = torch.randn(3, 17, 2, requires_grad=True)
    past = torch.randn(3, 17, 4, requires_grad=True)
    y = model(x, past_features=past)
    assert y.shape == (3, 7, 2)
    torch.testing.assert_close(y, model(x, past_features=past.flip(-1)))
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all()
    assert past.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="past_features"):
        model(x, past_features=past[:, :-1])


def test_softs_draws_a_series_for_each_core_dimension(monkeypatch):
    model = SOFTS(12, 4, 3, hidden=8, core_dim=5, depth=1, dropout=0)
    draws = []
    sample = torch.multinomial

    def record(weights, count):
        draws.append(weights.shape)
        return sample(weights, count)

    monkeypatch.setattr(torch, "multinomial", record)
    x = torch.randn(2, 12, 3)
    model(x)
    assert draws == [(2 * 5, 3)]
    model.eval()
    torch.testing.assert_close(model(x), model(x))
    assert len(draws) == 1
