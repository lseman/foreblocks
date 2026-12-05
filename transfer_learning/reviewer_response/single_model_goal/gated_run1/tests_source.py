import pytest
import torch

from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScaleConvHead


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


def test_zero_controlled_residual_starts_as_identity():
    head = MultiScaleConvHead(
        1, seq_len=50, fusion_mode="weighted", residual_scale_init=0.0
    )
    x = torch.randn(2, 50, 1)
    torch.testing.assert_close(head(x), x, rtol=0, atol=0)


def test_weighted_fusion_and_residual_parameters_receive_updates():
    head = MultiScaleConvHead(
        1, seq_len=50, fusion_mode="weighted", residual_scale_init=0.1
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    old_fusion = head.module.fusion_logits.detach().clone()
    old_residual = head.module.residual_logit.detach().clone()
    head(torch.randn(4, 50, 1)).square().mean().backward()
    assert head.module.fusion_logits.grad.abs().sum() > 0
    assert head.module.residual_logit.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(head.module.fusion_logits, old_fusion)
    assert not torch.equal(head.module.residual_logit, old_residual)


def test_weighted_fusion_checkpoint_restores_before_forward():
    first = MultiScaleConvHead(
        2, seq_len=50, fusion_mode="weighted", residual_scale_init=0.2
    ).eval()
    second = MultiScaleConvHead(
        2, seq_len=50, fusion_mode="weighted", residual_scale_init=0.2
    ).eval()
    second.load_state_dict(first.state_dict(), strict=True)
    x = torch.randn(2, 50, 2)
    torch.testing.assert_close(first(x), second(x))


@pytest.mark.parametrize(
    "options",
    [
        {"fusion_mode": "unknown"},
        {"fine_weight_init": 0.0},
        {"fine_weight_init": 1.0},
        {"residual_scale_init": 1.0},
        {"residual_scale_init": float("nan")},
        {"residual_scale_init": 0.1, "keep_input_residual": False},
        {"fusion_mode": "weighted", "use_nhits_style_refinement": True},
    ],
)
def test_invalid_fusion_options_are_rejected(options):
    with pytest.raises(ValueError):
        MultiScaleConvHead(1, **options)
