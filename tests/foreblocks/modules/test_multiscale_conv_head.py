import pytest
import torch

from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScaleConvHead
from foreblocks.nn.heads.blocks.revin_head import RevINHead
from foreblocks.nn.heads.core.types import HeadSpec
from foreblocks.nn.heads.engine.composer import HeadComposer


def test_multiscale_conv_head_preserves_shape_in_legacy_mode():
    head = MultiScaleConvHead(
        feature_dim=3,
        num_scales=4,
        pool_factor=2,
        use_nhits_style_refinement=False,
    )
    x = torch.randn(2, 64, 3)

    y = head(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_multiscale_conv_head_supports_nhits_like_refinement():
    head = MultiScaleConvHead(
        feature_dim=2,
        num_scales=4,
        pool_factor=2,
        use_fft_filter=True,
        use_nhits_style_refinement=True,
        interpolation_mode="linear",
        refinement_hidden_mult=2.0,
        refinement_dropout=0.1,
    )
    x = torch.randn(4, 96, 2)

    y = head(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_multiscale_conv_head_supports_nearest_interpolation_refinement():
    head = MultiScaleConvHead(
        feature_dim=1,
        num_scales=3,
        pool_factor=2,
        use_nhits_style_refinement=True,
        interpolation_mode="nearest",
    )
    x = torch.randn(3, 48, 1)

    y = head(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_fixed_length_head_trains_spectral_weights_from_first_optimizer_step():
    torch.manual_seed(7)
    head = MultiScaleConvHead(feature_dim=1, seq_len=50, num_scales=4)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    registered = {id(p) for group in optimizer.param_groups for p in group["params"]}
    spectral = head.module._filters[0].H
    before = spectral.detach().clone()
    output = head(torch.randn(3, 50, 1))
    assert {id(p) for p in head.parameters()} == registered
    output.square().mean().backward()
    assert spectral.grad is not None and spectral.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(spectral, before)


def test_fixed_length_rejects_shape_change_without_replacing_parameters():
    head = MultiScaleConvHead(feature_dim=1, seq_len=50, num_scales=4)
    parameters = {id(p) for p in head.parameters()}
    with pytest.raises(ValueError, match="Expected seq_len=50"):
        head(torch.randn(2, 48, 1))
    assert {id(p) for p in head.parameters()} == parameters


def test_fixed_length_checkpoint_loads_before_any_forward():
    torch.manual_seed(4)
    head = MultiScaleConvHead(feature_dim=2, seq_len=50, num_scales=4).eval()
    other = MultiScaleConvHead(feature_dim=2, seq_len=50, num_scales=4).eval()
    other.load_state_dict(head.state_dict())
    x = torch.randn(2, 50, 2)
    torch.testing.assert_close(head(x), other(x))


def test_fixed_length_matches_lazy_initialization_and_checkpoint_format():
    x = torch.randn(2, 50, 2)
    torch.manual_seed(19)
    lazy = MultiScaleConvHead(feature_dim=2, num_scales=4).eval()
    expected = lazy(x)
    torch.manual_seed(19)
    eager = MultiScaleConvHead(feature_dim=2, seq_len=50, num_scales=4).eval()
    torch.testing.assert_close(eager(x), expected)
    eager.load_state_dict(lazy.state_dict(), strict=True)
    torch.testing.assert_close(eager(x), expected)


def test_lazy_build_preserves_explicit_double_precision():
    head = MultiScaleConvHead(feature_dim=1, num_scales=3).double()
    output = head(torch.randn(2, 32, 1, dtype=torch.float64))
    assert output.dtype == torch.float64
    assert all(p.dtype == torch.float64 for p in head.parameters())


@pytest.mark.parametrize("seq_len", [0, -1, 8])
def test_fixed_length_rejects_invalid_pyramid_geometry(seq_len):
    with pytest.raises(ValueError, match="seq_len"):
        MultiScaleConvHead(feature_dim=1, seq_len=seq_len, num_scales=4)


def test_anchor_last_restores_zero_forecast_to_last_observation_with_revin():
    norm = RevINHead(1)
    with torch.no_grad():
        norm.module.gamma.fill_(2.0)
        norm.module.beta.fill_(3.0)
    head = MultiScaleConvHead(1, seq_len=50, anchor_last=True)
    composer = HeadComposer(
        [
            HeadSpec(norm, name="norm", combine="invert"),
            HeadSpec(head, name="msconv", combine="invert"),
        ],
        output_dim=1,
    )
    x = torch.randn(3, 50, 1) + 20.0
    _, state = composer.forward_pre(x)
    forecast = composer.inverse_post(torch.zeros(3, 5, 1), state)
    torch.testing.assert_close(forecast, x[:, -1:].expand(-1, 5, -1))


def test_anchor_last_is_translation_invariant_with_per_call_context():
    head = MultiScaleConvHead(2, seq_len=50, anchor_last=True).eval()
    x = torch.randn(2, 50, 2)
    features, first = head(x)
    shifted, second = head(x + 4.0)
    torch.testing.assert_close(features, shifted)
    forecast = torch.randn(2, 5, 2)
    torch.testing.assert_close(
        head.invert(forecast, second), head.invert(forecast, first) + 4.0
    )


def test_anchor_last_checkpoint_loads_before_forward_and_preserves_parameters():
    torch.manual_seed(12)
    original = MultiScaleConvHead(1, seq_len=50).eval()
    torch.manual_seed(12)
    anchored = MultiScaleConvHead(1, seq_len=50, anchor_last=True).eval()
    assert original.state_dict().keys() == anchored.state_dict().keys()
    anchored.load_state_dict(original.state_dict(), strict=True)
    x = torch.randn(2, 50, 1)
    features, context = anchored(x)
    torch.testing.assert_close(features, original(x - x[:, -1:]))
    torch.testing.assert_close(context["anchor"], x[:, -1:])


def test_anchor_last_has_finite_gradients_and_optimizer_coverage():
    head = MultiScaleConvHead(1, seq_len=50, anchor_last=True)
    optimizer = torch.optim.AdamW(head.parameters())
    ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    x = torch.randn(2, 50, 1, requires_grad=True)
    features, context = head(x)
    head.invert(features[:, -5:], context).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert head.module._filters[0].H.grad.abs().sum() > 0
    assert all(id(p) in ids for p in head.parameters())


def test_anchor_last_rejects_invalid_shapes():
    head = MultiScaleConvHead(1, seq_len=50, anchor_last=True)
    with pytest.raises(ValueError, match="nonempty"):
        head(torch.empty(2, 0, 1))
    _, state = head(torch.randn(2, 50, 1))
    with pytest.raises(ValueError, match="dimensions"):
        head.invert(torch.randn(3, 5, 1), state)


def test_unanchored_head_requires_explicit_residual_mode_for_inversion():
    head = MultiScaleConvHead(1, seq_len=50)
    with pytest.raises(RuntimeError, match="anchor_last=True"):
        head.invert(torch.randn(2, 5, 1), {})
