"""Check training, variable layout and inference for the window baselines."""

import pytest
import torch

from foreblocks.models.baselines import (
    ETS,
    SOFTS,
    ModernTCN,
    PatchTST,
    SeasonalNaive,
    TiDE,
    TSMixer,
)
from foreblocks.models.baselines.pretrained import load_pretrained

MODELS = [ModernTCN, SOFTS, TiDE, TSMixer]


@pytest.mark.parametrize("cls", MODELS)
@pytest.mark.parametrize("channels,length", [(1, 5), (3, 17)])
def test_training_and_reversible_scaling(cls, channels, length):
    model = cls(length, 7, channels)
    x = torch.randn(4, length, channels, requires_grad=True)
    y = model(x)
    assert y.shape == (4, 7, channels)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )
    model.eval()
    shift = torch.arange(1, channels + 1).float()
    torch.testing.assert_close(model(x + shift), model(x) + shift, atol=1e-5, rtol=1e-5)
    assert model(torch.ones_like(x)).isfinite().all()
    with pytest.raises(ValueError, match="Expected"):
        model(x[:, 1:])


def test_softs_equivariant_to_channel_order():
    model = SOFTS(16, 5, 3).eval()
    x = torch.randn(2, 16, 3)
    torch.testing.assert_close(model(x.flip(-1)), model(x).flip(-1))


def test_statistical_forecasts():
    x = torch.tensor([[[1.0, 2.0], [3.0, 6.0], [8.0, 10.0]]])
    torch.testing.assert_close(SeasonalNaive(5, 2)(x), x[:, [1, 2, 1, 2, 1]])
    torch.testing.assert_close(
        ETS(3, 0.5)(x), torch.tensor([[[5.0, 7.0]]]).expand(1, 3, 2)
    )
    torch.testing.assert_close(ETS(4, 1.0)(x), SeasonalNaive(4)(x))
    with pytest.raises(ValueError):
        SeasonalNaive(3, 4)(x)
    with pytest.raises(ValueError):
        ETS(1, 0)


@pytest.mark.parametrize("length", [7, 19])
def test_patch_flatten_uses_latest_observation(length):
    model = PatchTST(
        pred_len=5,
        input_len=length,
        patch_len=8,
        stride=4,
        d_model=16,
        n_heads=2,
        n_layers=1,
        output_mode="flatten",
        use_cls_token=True,
    ).eval()
    x = torch.randn(2, length, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 5, 3)
    y.sum().backward()
    assert x.grad[:, -1].abs().sum() > 0
    with pytest.raises(ValueError, match="input_len"):
        model(x[:, 1:])


def test_patch_normalization_restores_scale_before_channel_projection():
    model = PatchTST(
        pred_len=5,
        d_model=16,
        n_heads=2,
        n_layers=1,
        instance_norm_time=True,
        in_channels=3,
        out_channels=2,
    ).eval()
    x = torch.randn(2, 32, 3)
    shift = torch.tensor([1.0, 3.0, 5.0])
    torch.testing.assert_close(
        model(x + shift), model(x) + model.channel_mixer.weight @ shift
    )


def test_pretrained_requires_known_backend(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        load_pretrained("other", tmp_path, 96, 24, 7)
