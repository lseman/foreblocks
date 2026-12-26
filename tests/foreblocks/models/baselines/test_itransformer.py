"""Variable-level forecasting contracts."""

import pytest
import torch

from foreblocks.models.baselines import ITransformer


@pytest.mark.parametrize("use_cls", [False, True])
def test_variable_head_restores_channel_levels(use_cls):
    model = ITransformer(
        input_len=17,
        pred_len=5,
        d_model=16,
        n_heads=2,
        n_layers=1,
        output_mode="per_variable",
        instance_norm_time=True,
        use_cls_token=use_cls,
    ).eval()
    x = torch.randn(2, 17, 3, requires_grad=True)
    shift = torch.tensor([2.0, -1.0, 5.0])
    y = model(x)
    assert y.shape == (2, 5, 3)
    torch.testing.assert_close(model(x + shift), y + shift, atol=1e-5, rtol=1e-5)
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()


def test_variable_head_accepts_pooled_weights_and_keeps_distinct_tokens():
    options = dict(input_len=17, pred_len=5, d_model=16, n_heads=2, n_layers=1)
    pooled = ITransformer(**options).eval()
    separate = ITransformer(output_mode="per_variable", **options).eval()
    separate.load_state_dict(pooled.state_dict(), strict=True)
    x = torch.randn(2, 17, 3)
    shared = pooled(x)
    torch.testing.assert_close(shared[..., 0], shared[..., 1])
    y = separate(x)
    assert not torch.allclose(y[..., 0], y[..., 1])
