"""Search choices must execute and survive conversion to fixed models."""

import pytest
import torch
import torch.nn.functional as F

from darts.architecture.blocks.attention import SelfAttention
from darts.architecture.blocks.bridges import AttentionBridge
from darts.architecture.darts.converter import ArchitectureConverter
from darts.architecture.darts.mixed_encoder_decoder import MixedDecoder, MixedEncoder
from darts.architecture.darts.time_series_darts import TimeSeriesDARTS


@pytest.mark.parametrize("mode", SelfAttention.CAUSAL_MODES)
def test_causal_attention_choice_has_forward_and_fixed_equivalent(mode: str) -> None:
    torch.manual_seed(2)
    mixed = SelfAttention(8, heads=2, causal=True, attention_type="auto",
                          position_mode="none", dropout=0.0).eval()
    assert mixed.MODES == SelfAttention.CAUSAL_MODES
    assert mixed.attn_alphas.numel() == len(mixed.MODES)
    with torch.no_grad():
        mixed.attn_alphas.fill_(-30.0)
        mixed.attn_alphas[mixed.MODES.index(mode)] = 30.0
    fixed = SelfAttention(8, heads=2, causal=True, attention_type=mode,
                          position_mode="none", dropout=0.0).eval()
    fixed.load_state_dict(mixed.state_dict(), strict=False)
    x = torch.randn(2, 12, 8)
    later = x.clone()
    later[:, 6:] += 10.0
    with torch.no_grad():
        searched = mixed(x)
        deployed = fixed(x)
        causal_output = fixed(later)
    assert torch.allclose(searched, deployed, atol=1e-5)
    assert torch.allclose(deployed[:, :6], causal_output[:, :6], atol=1e-5)


def test_three_choice_causal_attention_logits_expand_on_load() -> None:
    attention = SelfAttention(8, heads=2, causal=True, attention_type="auto")
    old_state = attention.state_dict()
    old_state["attn_alphas"] = torch.tensor([1., 4., 5.])
    attention.load_state_dict(old_state, strict=True)
    assert torch.equal(
        attention.attn_alphas.detach(), torch.tensor([1., -30., -30., 4., 5.])
    )


@pytest.mark.parametrize("with_bias", [False, True])
def test_causal_linear_matches_explicit_feature_kernel(with_bias: bool) -> None:
    torch.manual_seed(10)
    attention = SelfAttention(8, heads=2, causal=True,
                              attention_type="linear", position_mode="none").eval()
    q = torch.randn(2, 2, 9, 4, requires_grad=True)
    k = torch.randn(2, 2, 9, 4, requires_grad=True)
    v = torch.randn(2, 2, 9, 4, requires_grad=True)
    bias = torch.randn(1, 2, 9, 9) if with_bias else None
    qf = F.elu(q * attention.scale) + 1.0
    kf = F.elu(k) + 1.0
    scores = qf @ kf.transpose(-2, -1)
    if bias is not None:
        scores = scores * bias.exp()
    mask = torch.ones(9, 9, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, 0.0)
    expected = (scores @ v) / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    actual = attention._linear_kernel(q, k, v, bias, 9)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    actual.sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all()
               for t in (q, k, v))


def test_causal_linear_half_precision_prefix_is_finite() -> None:
    attention = SelfAttention(8, heads=2, causal=True,
                              attention_type="linear", position_mode="none")
    q = torch.full((1, 2, 256, 4), 8.0, dtype=torch.bfloat16)
    k = torch.full_like(q, 8.0)
    v = torch.full_like(q, 2.0)
    output = attention._linear_kernel(q, k, v, None, 256)
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    assert torch.allclose(output.float(), torch.full_like(output.float(), 2.0),
                          atol=1e-2)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("position", ["alibi", "seasonal", "relative"])
def test_linear_lag_bias_matches_pairwise_reference(
    causal: bool, position: str,
) -> None:
    torch.manual_seed(13)
    attention = SelfAttention(8, heads=2, causal=causal,
                              attention_type="linear", position_mode=position).eval()
    with torch.no_grad():
        attention.relative_pos_bias.normal_(std=0.2)
    q_raw = torch.randn(2, 2, 13, 4, requires_grad=True)
    k_raw = torch.randn(2, 2, 13, 4, requires_grad=True)
    v = torch.randn(2, 2, 13, 4, requires_grad=True)
    q, k, bias = attention._apply_position_mode(q_raw, k_raw, position)
    fast = attention._linear_kernel(q, k, v, None, 13, position_mode=position)
    qf = F.elu(q * attention.scale) + 1.0
    kf = F.elu(k) + 1.0
    scores = (qf @ kf.transpose(-2, -1)) * bias.exp()
    if causal:
        scores = scores.masked_fill(
            ~torch.ones(13, 13, dtype=torch.bool).tril(), 0.0
        )
    reference = (scores @ v) / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    assert torch.allclose(fast, reference, atol=2e-5, rtol=2e-5)
    inputs = (q_raw, k_raw, v, attention.relative_pos_bias)
    fast_grads = torch.autograd.grad(fast.sum(), inputs, allow_unused=True,
                                     retain_graph=True)
    ref_grads = torch.autograd.grad(reference.sum(), inputs, allow_unused=True)
    for fast_grad, ref_grad in zip(fast_grads, ref_grads):
        if ref_grad is None:
            assert fast_grad is None
        else:
            assert torch.allclose(fast_grad, ref_grad, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("position", ["alibi", "seasonal", "relative"])
def test_fixed_linear_attention_does_not_build_pairwise_bias(
    position: str, monkeypatch,
) -> None:
    attention = SelfAttention(
        8, heads=2, causal=True, attention_type="linear", position_mode=position
    ).eval()

    def forbidden(*args, **kwargs):
        raise AssertionError("pairwise position bias was materialized")

    monkeypatch.setattr(attention, "_build_relative_bias", forbidden)
    monkeypatch.setattr(attention, "_apply_relative_pos", forbidden)
    with torch.no_grad():
        output = attention(torch.randn(2, 64, 8))
    assert output.shape == (2, 64, 8)
    assert torch.isfinite(output).all()


def test_causal_relative_lag_normalization_ignores_future_bias() -> None:
    torch.manual_seed(14)
    attention = SelfAttention(
        8, heads=2, causal=True, attention_type="linear",
        position_mode="relative",
    ).eval()
    length = 16
    with torch.no_grad():
        attention.relative_pos_bias.zero_()
        # Positive key-minus-query offsets are future positions.
        center = attention.relative_pos_bias.size(0) // 2
        attention.relative_pos_bias[center + 1 : center + length] = 1000.0
    x = torch.randn(1, length, 8)
    with torch.no_grad():
        output = attention(x)
    assert torch.isfinite(output).all()
    weights = attention._linear_lag_weights(
        "relative", length, torch.float32, x.device
    )
    assert torch.all(weights[:, :length - 1] == 0)
    assert torch.all(weights[:, length - 1 :] == 1)


@pytest.mark.parametrize("position", ["none", "alibi", "relative"])
def test_causal_probsparse_is_sparse_distinct_and_prefix_invariant(position: str) -> None:
    torch.manual_seed(11)
    sparse = SelfAttention(8, heads=2, causal=True, attention_type="probsparse",
                           position_mode=position, dropout=0.0)
    sparse.PROBSPARSE_C = 1
    sparse.eval()
    dense = SelfAttention(8, heads=2, causal=True, attention_type="sdp",
                          position_mode=position, dropout=0.0).eval()
    dense.load_state_dict(sparse.state_dict(), strict=False)
    x = torch.randn(2, 80, 8)
    altered = x.clone()
    altered[:, 45:] += 20.0
    with torch.no_grad():
        full = sparse(x)
        changed = sparse(altered)
        prefix = sparse(x[:, :45])
        dense_out = dense(x)
    assert torch.allclose(full[:, :45], changed[:, :45], atol=1e-5)
    assert torch.allclose(full[:, :45], prefix, atol=1e-5)
    assert not torch.allclose(full, dense_out, atol=1e-4)
    sparse.train()
    output = sparse(x.requires_grad_())
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP regression")
def test_causal_probsparse_supports_cuda_autocast_backward() -> None:
    attention = SelfAttention(
        8,
        heads=2,
        causal=True,
        attention_type="probsparse",
        position_mode="none",
        dropout=0.0,
    ).cuda().train()
    inputs = torch.randn(2, 24, 8, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = attention(inputs)
        loss = output.square().mean()
    loss.backward()
    assert torch.isfinite(output).all()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize("causal", [False, True])
def test_long_probsparse_search_matches_fixed_model(causal: bool) -> None:
    torch.manual_seed(12)
    mixed = SelfAttention(8, heads=2, causal=causal, attention_type="auto",
                          position_mode="none", dropout=0.0).eval()
    mixed.PROBSPARSE_C = 1
    with torch.no_grad():
        mixed.attn_alphas.fill_(-30.0)
        mixed.attn_alphas[mixed.MODES.index("probsparse")] = 30.0
    fixed = SelfAttention(8, heads=2, causal=causal,
                          attention_type="probsparse", position_mode="none",
                          dropout=0.0).eval()
    fixed.PROBSPARSE_C = 1
    fixed.load_state_dict(mixed.state_dict(), strict=False)
    x = torch.randn(2, 80, 8)
    with torch.no_grad():
        assert torch.allclose(mixed(x), fixed(x), atol=1e-5)
        assert torch.allclose(fixed(x), fixed(x), atol=1e-6)


@pytest.mark.parametrize("position", SelfAttention.POSITION_MODES)
def test_causal_position_choice_has_fixed_equivalent(position: str) -> None:
    torch.manual_seed(3)
    mixed = SelfAttention(8, heads=2, causal=True, attention_type="sdp",
                          position_mode="auto", dropout=0.0).eval()
    with torch.no_grad():
        mixed.position_alphas.fill_(-30.0)
        mixed.position_alphas[mixed.POSITION_MODES.index(position)] = 30.0
    fixed = SelfAttention(8, heads=2, causal=True, attention_type="sdp",
                          position_mode=position, dropout=0.0).eval()
    fixed.load_state_dict(mixed.state_dict(), strict=False)
    x = torch.randn(2, 10, 8)
    with torch.no_grad():
        assert torch.allclose(mixed(x), fixed(x), atol=1e-5)


@pytest.mark.parametrize("mode", SelfAttention.MODES)
def test_encoder_attention_choice_has_fixed_equivalent(mode: str) -> None:
    torch.manual_seed(7)
    mixed = SelfAttention(8, heads=2, attention_type="auto",
                          position_mode="none", dropout=0.0).eval()
    with torch.no_grad():
        mixed.attn_alphas.fill_(-30.0)
        mixed.attn_alphas[mixed.MODES.index(mode)] = 30.0
    fixed = SelfAttention(8, heads=2, attention_type=mode,
                          position_mode="none", dropout=0.0).eval()
    fixed.load_state_dict(mixed.state_dict(), strict=False)
    x = torch.randn(2, 12, 8)
    with torch.no_grad():
        assert torch.allclose(mixed(x), fixed(x), atol=1e-5)


@pytest.mark.parametrize("patch", [
    "direct", "patch_8", "patch_16", "patch_32", "multi_scale_patch",
    "hierarchical", "variate_tokens",
])
def test_encoder_patch_choice_survives_fixed_transfer(patch: str) -> None:
    torch.manual_seed(4)
    mixed = MixedEncoder(4, 8, seq_len=32, dropout=0.0,
                         transformer_self_attention_type="sdp",
                         transformer_ffn_variant="swiglu").eval()
    transformer = mixed.transformer
    with torch.no_grad():
        transformer.patch_alpha_logits.fill_(-30.0)
        transformer.patch_alpha_logits[transformer.patch_mode_names.index(patch)] = 30.0
        for layer in transformer.layers:
            attention = layer["self_attn"]
            attention.position_alphas.fill_(-30.0)
            attention.position_alphas[attention.POSITION_MODES.index("rope")] = 30.0
    fixed = ArchitectureConverter.create_fixed_encoder(mixed, dropout=0.0).eval()
    x = torch.randn(2, 32, 4)
    with torch.no_grad():
        searched = mixed(x)[0]
        deployed = fixed(x)[0]
    assert fixed.rnn.patching_mode == patch
    assert torch.allclose(searched, deployed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", SelfAttention.CAUSAL_MODES)
def test_decoder_self_attention_choice_survives_fixed_transfer(mode: str) -> None:
    torch.manual_seed(6)
    mixed = MixedDecoder(
        4, 8, seq_len=12, dropout=0.0, use_learned_memory_pooling=False,
        transformer_self_attention_type="auto",
        transformer_cross_attention_type="sdp",
        transformer_ffn_variant="swiglu",
    ).eval()
    with torch.no_grad():
        for layer in mixed.transformer.layers:
            attention = layer["self_attn"]
            attention.attn_alphas.fill_(-30.0)
            attention.attn_alphas[attention.MODES.index(mode)] = 30.0
            attention.position_alphas.fill_(-30.0)
            attention.position_alphas[attention.POSITION_MODES.index("rope")] = 30.0
            cross = layer["cross_attn"]
            cross.position_alphas.fill_(-30.0)
            cross.position_alphas[cross.POSITION_MODES.index("rope")] = 30.0
    fixed = ArchitectureConverter.create_fixed_decoder(mixed, dropout=0.0).eval()
    tgt = torch.randn(2, 5, 4)
    memory = torch.randn(2, 12, 8)
    with torch.no_grad():
        searched = mixed(tgt, memory, encoder_output=memory)[0]
        deployed = fixed(tgt, memory)[0]
    assert fixed.rnn.layers[0]["self_attn"].attention_type == mode
    assert torch.allclose(searched, deployed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", AttentionBridge.MODES)
def test_decoder_cross_attention_choice_survives_fixed_transfer(mode: str) -> None:
    torch.manual_seed(8)
    mixed = MixedDecoder(
        4, 8, seq_len=12, dropout=0.0, use_learned_memory_pooling=False,
        transformer_self_attention_type="sdp",
        transformer_cross_attention_type="auto",
        transformer_ffn_variant="swiglu",
    ).eval()
    with torch.no_grad():
        for layer in mixed.transformer.layers:
            attention = layer["self_attn"]
            attention.position_alphas.fill_(-30.0)
            attention.position_alphas[attention.POSITION_MODES.index("rope")] = 30.0
            cross = layer["cross_attn"]
            cross.attn_alphas.fill_(-30.0)
            cross.attn_alphas[cross.MODES.index(mode)] = 30.0
            cross.position_alphas.fill_(-30.0)
            cross.position_alphas[cross.POSITION_MODES.index("rope")] = 30.0
    fixed = ArchitectureConverter.create_fixed_decoder(mixed, dropout=0.0).eval()
    tgt = torch.randn(2, 5, 4)
    memory = torch.randn(2, 12, 8)
    with torch.no_grad():
        searched = mixed(tgt, memory, encoder_output=memory)[0]
        deployed = fixed(tgt, memory)[0]
    assert fixed.rnn.layers[0]["cross_attn"].attention_type == mode
    assert torch.allclose(searched, deployed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("position", AttentionBridge.POSITION_MODES)
def test_decoder_cross_position_survives_fixed_transfer(position: str) -> None:
    torch.manual_seed(9)
    mixed = MixedDecoder(
        4, 8, seq_len=12, dropout=0.0, use_learned_memory_pooling=False,
        transformer_self_attention_type="sdp",
        transformer_cross_attention_type="sdp",
        transformer_ffn_variant="swiglu",
    ).eval()
    with torch.no_grad():
        for layer in mixed.transformer.layers:
            attention = layer["self_attn"]
            attention.position_alphas.fill_(-30.0)
            attention.position_alphas[attention.POSITION_MODES.index("rope")] = 30.0
            cross = layer["cross_attn"]
            cross.position_alphas.fill_(-30.0)
            cross.position_alphas[cross.POSITION_MODES.index(position)] = 30.0
    fixed = ArchitectureConverter.create_fixed_decoder(mixed, dropout=0.0).eval()
    tgt = torch.randn(2, 5, 4)
    memory = torch.randn(2, 12, 8)
    with torch.no_grad():
        searched = mixed(tgt, memory, encoder_output=memory)[0]
        deployed = fixed(tgt, memory)[0]
    assert fixed.rnn.layers[0]["cross_attn"].position_mode == position
    assert torch.allclose(searched, deployed, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("style,expected", [
    ("autoregressive", 1.0), ("informer", 2.0), ("autoformer", 3.0),
])
def test_decoder_style_choice_has_fixed_routing(style: str, expected: float) -> None:
    class SearchDecoder(torch.nn.Module):
        def __init__(self, selected: str):
            super().__init__()
            names = ("autoregressive", "informer", "autoformer")
            self.decode_style_alphas = torch.nn.Parameter(
                torch.tensor([30.0 if name == selected else -30.0 for name in names])
            )

        def get_decode_style_weights(self):
            return torch.softmax(self.decode_style_alphas, dim=0)

    class FixedStyleDecoder(torch.nn.Module):
        def __init__(self, selected: str):
            super().__init__()
            self.decode_style = selected
            self.anchor = torch.nn.Parameter(torch.zeros(()))

    class Stub(TimeSeriesDARTS):
        def __init__(self, decoder):
            torch.nn.Module.__init__(self)
            self.forecast_decoder = decoder

        def _decode_autoregressive_path(self, *args):
            return torch.tensor(1.0)

        def _decode_parallel_informer_path(self, *args):
            return torch.tensor(2.0)

        def _decode_autoformer_path(self, *args):
            return torch.tensor(3.0)

    inputs = dict(
        x_seq=torch.ones(1, 2, 1), x_future=None, decoder_targets=None,
        teacher_forcing_ratio=0.0, memory=torch.ones(1, 2, 1),
        encoder_output=torch.ones(1, 2, 1), decoder_hidden=None,
    )
    searched = Stub(SearchDecoder(style))._decode_with_style(**inputs)
    fixed = Stub(FixedStyleDecoder(style))._decode_with_style(**inputs)
    assert searched.item() == expected
    assert fixed.item() == expected


@pytest.mark.parametrize("mode", ["sdp", "linear"])
def test_causal_relative_attention_preserves_prefix_past_position_table(mode):
    torch.manual_seed(17)
    model = SelfAttention(8, heads=2, causal=True, attention_type=mode,
                          position_mode="relative", rope_max_seq_len=5).double().eval()
    x = torch.randn(2, 9, 8, dtype=torch.float64)
    with torch.no_grad():
        model.relative_pos_bias.normal_()
        expected = model(x[:, :4])
        actual = model(x)
    torch.testing.assert_close(actual[:, :4], expected)


def test_causal_linear_attention_excludes_future_bias_from_backward():
    model = SelfAttention(8, heads=2, causal=True, attention_type="linear",
                          position_mode="relative", rope_max_seq_len=6)
    with torch.no_grad():
        model.relative_pos_bias[6:].fill_(1000.)
    x = torch.randn(2, 6, 8, requires_grad=True)
    model(x).square().sum().backward()
    grad = model.relative_pos_bias.grad
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[6:]) == 0
    assert torch.isfinite(x.grad).all()


def test_causal_local_attention_window_depends_only_on_observed_prefix():
    torch.manual_seed(61)
    model = SelfAttention(8, heads=2, causal=True, attention_type="local",
                          position_mode="none").double().eval()
    x = torch.randn(2, 48, 8, dtype=torch.float64)
    with torch.no_grad():
        full = model(x)
        for length in (12, 24, 37):
            torch.testing.assert_close(full[:, :length], model(x[:, :length]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_rotary_cache_extension_preserves_long_position_precision(dtype, device):
    from darts.architecture.blocks.positional import RotaryPositionalEncoding

    rotary = RotaryPositionalEncoding(16, max_seq_len=4).to(device=device, dtype=dtype)
    reference = RotaryPositionalEncoding(16, max_seq_len=4).to(device)
    actual = rotary(4099)
    expected = reference(4099)
    for table, baseline in zip(actual, expected):
        torch.testing.assert_close(table, baseline, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_long_position_features_match_rounded_float_reference(dtype):
    from darts.architecture.common.attention_math import _sinusoidal_features

    model = SelfAttention(8, heads=2)
    for mode in ("seasonal", "alibi"):
        bias = model._build_relative_bias(mode, 3, 4099, "cpu", dtype)
        ref = model._build_relative_bias(mode, 3, 4099, "cpu", torch.float32)
        torch.testing.assert_close(bias, ref.to(dtype), atol=0, rtol=0)
    features = _sinusoidal_features(4099, 8, device="cpu", dtype=dtype)
    ref = _sinusoidal_features(4099, 8, device="cpu", dtype=torch.float32)
    torch.testing.assert_close(features, ref.to(dtype), atol=0, rtol=0)


def test_cached_causal_mask_from_inference_supports_training_and_shorter_lengths(monkeypatch):
    from darts.architecture.common import attention_math

    monkeypatch.setattr(attention_math, "_causal_mask_cache", {})
    with torch.inference_mode():
        large = attention_math._causal_mask(13, torch.device("cpu"))
    short = attention_math._causal_mask(5, torch.device("cpu"))
    assert short.data_ptr() == large.data_ptr()
    scores = torch.ones(5, 5, requires_grad=True)
    scores.masked_fill(short, 0).sum().backward()
    torch.testing.assert_close(scores.grad, torch.ones_like(scores).tril())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_rotary_cache_expanded_during_inference_supports_training(device):
    model = SelfAttention(8, heads=2, rope_max_seq_len=4).to(device)
    reference = SelfAttention(8, heads=2, rope_max_seq_len=4).to(device)
    reference.load_state_dict(model.state_dict())
    x = torch.randn(2, 19, 8, device=device, requires_grad=True)
    with torch.inference_mode():
        model.eval()(x)
    actual = model.train()(x)
    expected = reference.train()(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), x)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moving_rotary_model_to_cpu_releases_expanded_cuda_cache():
    import weakref
    from darts.architecture.blocks.positional import RotaryPositionalEncoding

    rotary = RotaryPositionalEncoding(16, max_seq_len=4).cuda()
    rotary(4099)
    cached = weakref.ref(rotary._device_cache[str(rotary._frequency_indices.device)]["cos"])
    rotary.cpu()
    assert cached() is None
    cpu_cos, cpu_sin = rotary(4099)
    reference = RotaryPositionalEncoding(16, max_seq_len=4)
    torch.testing.assert_close((cpu_cos, cpu_sin), reference(4099))


@pytest.mark.parametrize("query_len,key_len", [(7, 11), (13, 4), (0, 3), (3, 0)])
def test_relative_bias_values_and_gradients_match_dense_gather(query_len, key_len):
    model = SelfAttention(8, heads=2, rope_max_seq_len=4).double()
    table = model.relative_pos_bias
    with torch.no_grad():
        table.normal_()
    lags = torch.arange(key_len) - torch.arange(query_len)[:, None]
    expected = table[(lags + 3).clamp(0, 6)].permute(2, 0, 1)[None]
    actual = model._apply_relative_pos(None, None, query_len, key_len, "cpu", table.dtype)[2]
    upstream = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, table, upstream)[0],
                               torch.autograd.grad(expected, table, upstream)[0])


@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize(("dec", "enc"), [(7, 11), (131, 97)])
def test_local_bridge_matches_dense_window_attention_gradients(use_bias, dec, enc):
    bridge = AttentionBridge(8, 2, dropout=0).double()
    q, k, v = [torch.randn(2, length, 8, dtype=torch.float64, requires_grad=True)
               for length in (dec, enc, enc)]
    bias = torch.randn(1, 2, dec, enc, dtype=q.dtype, requires_grad=True) if use_bias else None
    actual = bridge._local(q, k, v, 2, dec, enc, bias)
    qh, kh, vh = [bridge._reshape(x, 2, x.size(1)) for x in (q, k, v)]
    scores = qh @ kh.transpose(-1, -2) * bridge.scale
    if use_bias:
        scores = scores + bias
    center = torch.arange(dec) * enc // dec
    blocked = (center[:, None] - torch.arange(enc)).abs() > max(4, int(enc * bridge.LOCAL_WINDOW_RATIO)) // 2
    expected = bridge._merge(scores.masked_fill(blocked, -torch.inf).softmax(-1) @ vh, 2, dec)
    inputs = (q, k, v, bias) if use_bias else (q, k, v)
    upstream = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(expected, inputs, upstream))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("length", [29, 139])
def test_local_self_attention_matches_dense_values_and_gradients(causal, use_bias, length):
    model = SelfAttention(8, 2, causal=causal, dropout=0)
    q, k, v = (torch.randn(2, 2, length, 4, dtype=torch.float64, requires_grad=True)
               for _ in range(3))
    bias = torch.randn(1, 2, length, length, dtype=q.dtype, requires_grad=True) if use_bias else None
    actual = model._local_kernel(q, k, v, bias, length)
    scores = q @ k.transpose(-1, -2) * model.scale
    if use_bias:
        scores = scores + bias
    allowed = torch.zeros(length, length, dtype=torch.bool)
    for i in range(length):
        radius = max(4, (i + 1 if causal else length) // 4) // 2
        allowed[i, max(i - radius, 0):(i + 1 if causal else i + radius + 1)] = True
    expected = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v
    inputs = (q, k, v, bias) if use_bias else (q, k, v)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(expected, inputs, upstream))


@pytest.mark.parametrize("causal", [False, True])
def test_cosine_self_attention_matches_dense_temperature_gradient(causal):
    model = SelfAttention(8, 2, causal=causal).double()
    q, k, v = (torch.randn(2, 2, 9, 4, dtype=torch.float64, requires_grad=True)
               for _ in range(3))
    bias = torch.randn(1, 2, 9, 9, dtype=q.dtype, requires_grad=True)
    actual = model._cosine_kernel(q, k, v, bias, 9)
    scores = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2)
    scores = scores * model.cos_log_scale.exp() + bias
    if causal:
        scores = scores.masked_fill(torch.ones(9, 9, dtype=torch.bool).triu(1), -torch.inf)
    expected = scores.softmax(-1) @ v
    inputs = (q, k, v, bias, model.cos_log_scale)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(expected, inputs, upstream))


@pytest.mark.parametrize("with_bias", [False, True])
def test_half_cosine_bridge_handles_zero_queries_and_keys(with_bias):
    bridge = AttentionBridge(8, 2, dropout=0).half()
    q = torch.zeros(1, 5, 8, dtype=torch.float16, requires_grad=True)
    k = torch.zeros(1, 7, 8, dtype=torch.float16, requires_grad=True)
    v = torch.ones_like(k, requires_grad=True)
    bias = torch.zeros(1, 2, 5, 7, dtype=q.dtype) if with_bias else None
    actual = bridge._cosine(q, k, v, 1, 5, 7, bias)
    expected = bridge.float()._cosine(q.float(), k.float(), v.float(), 1, 5, 7,
                                      bias.float() if with_bias else None)
    torch.testing.assert_close(actual, expected.half())
    for grad in torch.autograd.grad(actual.sum(), (q, k, v)):
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_bridge_normalizes_large_half_scores_and_honors_position_bias(with_bias):
    bridge = AttentionBridge(8, 2, dropout=0).half()
    q = torch.full((1, 3, 8), 128., dtype=torch.float16, requires_grad=True)
    k = torch.full((1, 32, 8), 128., dtype=torch.float16, requires_grad=True)
    v = torch.arange(32, dtype=q.dtype).reshape(1, 32, 1).expand_as(k).requires_grad_()
    bias = torch.linspace(-2, 2, 32, dtype=q.dtype).reshape(1, 1, 1, 32) if with_bias else None
    expected = (bias.float().softmax(-1).flatten() @ v[0].float() if with_bias
                else v[0].float().mean(0))
    actual = bridge._linear(q, k, v, 1, 3, 32, bias)
    torch.testing.assert_close(actual, expected.half().expand_as(actual))
    for gradient in torch.autograd.grad(actual.sum(), (q, k, v)):
        assert torch.isfinite(gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast")
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_self_attention_accumulation_under_cuda_autocast(with_bias):
    model = SelfAttention(8, 2, dropout=0).cuda()
    q = torch.full((1, 2, 32, 4), 256., device="cuda", dtype=torch.float16, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.randn_like(q, requires_grad=True)
    bias = torch.randn(1, 2, 32, 32, device=q.device) if with_bias else None
    reference = model._linear_kernel(q.float(), k.float(), v.float(), bias, 32)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = model._linear_kernel(q, k, v, bias, 32)
    torch.testing.assert_close(actual, reference.half())
    for gradient in torch.autograd.grad(actual.sum(), (q, k, v)):
        assert torch.isfinite(gradient).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast")
def test_probsparse_cross_attention_handles_large_half_scores():
    bridge = AttentionBridge(8, 2, dropout=0).cuda()
    q = torch.full((1, 5, 8), 256., device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.full((1, 7, 8), 256., device="cuda", dtype=q.dtype, requires_grad=True)
    v = torch.linspace(-1, 1, k.numel(), device=k.device, dtype=k.dtype).reshape_as(k).requires_grad_()
    bias = torch.arange(-3, 4, device=q.device, dtype=torch.float32).view(1, 1, 1, 7)
    with torch.autocast("cuda", dtype=torch.float16):
        output = bridge._probsparse(q, k, v, 1, 5, 7, bias)
    reference = bias.flatten().softmax(0) @ v[0].float()
    torch.testing.assert_close(output, reference.half().expand_as(output), atol=0.002, rtol=0.002)
    for grad in torch.autograd.grad(output.sum(), (q, k, v)):
        assert torch.isfinite(grad).all()


def test_probsparse_bridge_evaluation_is_repeatable_and_preserves_training_sampler():
    torch.manual_seed(891)
    bridge = AttentionBridge(16, 4, dropout=0, attention_type="probsparse",
                             position_mode="none").eval()
    query = torch.randn(2, 49, 16)
    source = torch.randn(2, 67, 16)
    training_state = bridge._probsparse_gen.get_state().clone()
    with torch.no_grad():
        first = bridge(query, source)
        second = bridge(query, source)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert torch.equal(training_state, bridge._probsparse_gen.get_state())
    bridge.train()(query, source)
    assert not torch.equal(training_state, bridge._probsparse_gen.get_state())


@pytest.mark.parametrize("module_type", [SelfAttention, AttentionBridge])
def test_fixed_positions_skip_search_weights(module_type, monkeypatch):
    model = module_type(8, 2, dropout=0, attention_type="sdp", position_mode="seasonal")
    x = torch.randn(2, 7, 8, requires_grad=True)
    args = (x,) if module_type is SelfAttention else (x, x)
    expected = model(*args)
    monkeypatch.setattr(model, "_position_mix_weights",
                        lambda: pytest.fail("fixed position mode entered architecture search"))
    actual = model(*args)
    torch.testing.assert_close(actual, expected)
    assert torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all()


def test_mixed_bridge_shares_position_computation_and_gradients(monkeypatch):
    from unittest.mock import Mock

    bridge = AttentionBridge(8, 2, dropout=0, position_mode="seasonal",
                             attention_modes=["sdp", "linear", "local"]).double().eval()
    query = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    source = torch.randn(2, 7, 8, dtype=torch.float64, requires_grad=True)
    position = Mock(wraps=bridge._apply_position_mode)
    monkeypatch.setattr(bridge, "_apply_position_mode", position)
    mixed = bridge(query, source)
    assert position.call_count == 1
    weights = bridge._attn_mix_weights()
    bridge.searchable = False
    refs = []
    for mode in bridge.MODES:
        bridge.attention_type = mode
        refs.append(bridge(query, source))
    reference = sum(w * r for w, r in zip(weights, refs))
    upstream = torch.randn_like(mixed)
    inputs = (query, source, bridge.attn_alphas, bridge.q_proj.weight)
    torch.testing.assert_close(mixed, reference)
    torch.testing.assert_close(torch.autograd.grad(mixed, inputs, upstream),
                               torch.autograd.grad(reference, inputs, upstream))


@pytest.mark.parametrize("override", [False, True])
def test_bridge_call_overrides_apply_to_both_search_distributions(monkeypatch, override):
    bridge = AttentionBridge(8, 2, dropout=0, position_mode="auto", temperature=2,
                             attention_modes=["sdp", "local"], variant_gdas=not override)
    calls = []
    original = F.gumbel_softmax
    def record(logits, *, tau, hard, dim):
        calls.append((tau, hard))
        return original(logits, tau=tau, hard=hard, dim=dim)
    monkeypatch.setattr(F, "gumbel_softmax", record)
    x = torch.randn(2, 7, 8)
    bridge(x, x, temperature=0.4, variant_gdas=override)
    assert calls == [(0.4, override), (0.4, override)]
    assert bridge.temperature == 2 and bridge.variant_gdas != override


@pytest.mark.parametrize("candidates,message", [
    ([], "at least one"), (["local", "typo"], "typo"), (["SDP", "sdp"], "duplicate"),
])
def test_bridge_rejects_invalid_search_space_before_training(candidates, message):
    with pytest.raises(ValueError, match=message):
        AttentionBridge(8, 2, attention_modes=candidates)


def test_custom_bridge_keeps_candidate_order_and_restricts_fixed_choice():
    bridge = AttentionBridge(8, 2, attention_modes=["LOCAL", "SDP"])
    assert bridge.MODES == ("local", "sdp")
    assert bridge.attn_alphas.shape == (2,)
    with pytest.raises(ValueError, match="attention_type"):
        AttentionBridge(8, 2, attention_modes=["local"], attention_type="linear")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA autocast")
@pytest.mark.parametrize("causal", [False, True])
def test_probsparse_self_attention_large_scores_match_exact_short_sequence(causal):
    model = SelfAttention(8, 2, dropout=0, causal=causal).cuda()
    q = torch.full((1, 2, 7, 4), 256., device="cuda", dtype=torch.float16, requires_grad=True)
    k = q.detach().clone().requires_grad_()
    v = torch.linspace(-1, 1, q.numel(), device=q.device, dtype=q.dtype).reshape_as(q).requires_grad_()
    bias = torch.arange(7, device=q.device, dtype=torch.float32).view(1, 1, 1, 7)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = model._probsparse_kernel(q, k, v, bias, 1, 2, 7)
    scores = bias.expand(1, 2, 7, 7)
    if causal:
        scores = scores.masked_fill(torch.ones(7, 7, device=q.device).triu(1).bool(), -torch.inf)
    expected = scores.softmax(-1) @ v.float()
    torch.testing.assert_close(actual, expected.half(), atol=0.002, rtol=0.002)
    for grad in torch.autograd.grad(actual.sum(), (q, k, v)):
        assert torch.isfinite(grad).all()


@pytest.mark.parametrize("causal", [False, True])
def test_short_probsparse_sequences_skip_ranking(monkeypatch, causal):
    def unexpected(*args, **kwargs):
        pytest.fail("ranked queries even though every query gets exact attention")
    monkeypatch.setattr(torch.Tensor, "topk", unexpected)
    attention = SelfAttention(8, 2, causal=causal, dropout=0)
    bridge = AttentionBridge(8, 2, dropout=0)
    q = torch.randn(2, 2, 9, 4)
    actual = attention._probsparse_kernel(q, q, q, None, 2, 2, 9)
    torch.testing.assert_close(actual, attention._sdp_kernel(q, q, q, None, 9))
    query = torch.randn(2, 9, 8)
    source = torch.randn(2, 37, 8)
    torch.testing.assert_close(bridge._probsparse(query, source, source, 2, 9, 37),
                               bridge._sdp(query, source, source, 2, 9, 37))


def test_learned_pooling_matches_explicit_attention_output_and_gradients():
    from darts.architecture.blocks.bridges import LearnedPoolingBridge

    bridge = LearnedPoolingBridge(8, num_queries=3, num_heads=2).double()
    x = torch.randn(2, 11, 8, dtype=torch.float64, requires_grad=True)
    actual = bridge(x)
    queries = bridge.queries.expand(2, -1, -1)
    memory, _ = bridge.attn(queries, x, x, need_weights=True)
    reference = bridge.norm(memory)
    upstream = torch.randn_like(actual)
    inputs = (x, *bridge.parameters())
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(reference, inputs, upstream))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_sinusoidal_extension_preserves_custom_base_and_long_positions(dtype):
    from darts.architecture.blocks.positional import PositionalEncoding

    short = PositionalEncoding(8, max_len=4, base=100.0).to(dtype)
    reference = PositionalEncoding(8, max_len=4101, base=100.0)
    x = torch.zeros(1, 4101, 8, dtype=dtype)
    expected = reference(x.float()).to(dtype)
    torch.testing.assert_close(short(x), expected, rtol=0, atol=0)
    short.extend_max_len(4101)
    torch.testing.assert_close(short(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rotary_tables_recover_after_precision_roundtrip(dtype):
    from darts.architecture.blocks.positional import RotaryPositionalEncoding

    rotary = RotaryPositionalEncoding(16, max_seq_len=8)
    reference = rotary(35)
    rotary.to(dtype).float()
    for actual, expected in zip(rotary(35), reference):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sinusoidal_prefix_is_stable_after_precision_roundtrip(dtype):
    from darts.architecture.blocks.positional import PositionalEncoding

    encoding = PositionalEncoding(8, max_len=64).to(dtype).float()
    x = torch.zeros(1, 65, 8)
    torch.testing.assert_close(encoding(x[:, :64]), encoding(x)[:, :64], atol=0, rtol=0)


def test_cross_attention_identity_search_skips_projections(monkeypatch):
    bridge = AttentionBridge(8, 2, attention_modes=["none"], variant_gdas=True)
    query = torch.randn(2, 5, 8, requires_grad=True)
    source = torch.randn(2, 7, 8)

    def unexpected_projection(*args):
        pytest.fail("identity cross-attention ran a projection")

    for projection in (bridge.q_proj, bridge.k_proj, bridge.v_proj):
        monkeypatch.setattr(projection, "forward", unexpected_projection)
    for training in (True, False):
        bridge.train(training)
        output = bridge(query, source)
        torch.testing.assert_close(output, query)
        gradient, = torch.autograd.grad(output.sum(), query)
        torch.testing.assert_close(gradient, torch.ones_like(query))


def test_learned_positions_extend_without_changing_causal_prefix():
    torch.manual_seed(17)
    attention = SelfAttention(
        8, heads=2, causal=True, position_mode="learned", rope_max_seq_len=3
    )
    reference = SelfAttention(
        8, heads=2, causal=True, position_mode="learned", rope_max_seq_len=7
    )
    with torch.no_grad():
        reference.to_qkv.load_state_dict(attention.to_qkv.state_dict())
        reference.out_proj.load_state_dict(attention.out_proj.state_dict())
        reference.learned_pos.copy_(attention.learned_pos[[0, 1, 2, 2, 2, 2, 2]])
    x = torch.randn(2, 7, 8)
    out = attention(x)
    expected = reference(x)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(out[:, :3], attention(x[:, :3]))
    out.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(
        attention.learned_pos.grad[-1], reference.learned_pos.grad[2:].sum(dim=0)
    )


def test_probsparse_bridge_empty_encoder_matches_sdp():
    sparse = AttentionBridge(16, 4, attention_type="probsparse", position_mode="seasonal")
    dense = AttentionBridge(16, 4, attention_type="sdp", position_mode="seasonal")
    dense.load_state_dict(sparse.state_dict())
    query = torch.randn(2, 32, 16, requires_grad=True)
    memory = torch.empty(2, 0, 16, requires_grad=True)
    actual = sparse(query, memory)
    expected = dense(query, memory)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), (query, memory)),
        torch.autograd.grad(expected.sum(), (query, memory)),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("mode", ["alibi", "seasonal"])
def test_probsparse_bridge_selected_bias_rows_match_dense(mode):
    bridge = AttentionBridge(12, 3, position_mode=mode, attention_type="probsparse")
    query_rows = torch.tensor([[[3, 0], [4, 2], [1, 1]], [[4, 1], [0, 0], [2, 3]]])
    dense = bridge._build_relative_bias(mode, 5, 9, query_rows.device, torch.float64)
    selected = bridge._build_relative_bias(
        mode, 5, 9, query_rows.device, torch.float64, query_rows=query_rows
    )
    expected = dense.expand(2, -1, -1, -1).gather(
        2, query_rows.unsqueeze(-1).expand(-1, -1, -1, 9)
    )
    torch.testing.assert_close(selected, expected, atol=0, rtol=0)


@pytest.mark.parametrize("shape", [(2, 0, 8), (0, 5, 8)])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("mode", ["relative", "seasonal", "alibi"])
def test_linear_positional_attention_empty_inputs(shape, causal, mode):
    model = SelfAttention(8, heads=2, causal=causal, attention_type="linear", position_mode=mode)
    x = torch.empty(shape, requires_grad=True)
    result = model(x)
    assert result.shape == x.shape
    result.sum().backward()
    assert x.grad.shape == x.shape
    if mode == "relative":
        torch.testing.assert_close(model.relative_pos_bias.grad, torch.zeros_like(model.relative_pos_bias))


def test_causal_linear_attention_preserves_denominator_floor_across_chunks():
    model = SelfAttention(8, heads=2, causal=True, attention_type="linear", position_mode="none")
    q = torch.full((1, 2, 11, 4), -16.0, dtype=torch.float64, requires_grad=True)
    k = torch.full_like(q, -12.0, requires_grad=True)
    v = torch.randn_like(q, requires_grad=True)
    actual = model._linear_kernel(q, k, v, None, 11)
    q_feat, k_feat = F.elu(q * model.scale) + 1, F.elu(k) + 1
    weights = (q_feat @ k_feat.transpose(-1, -2)).tril()
    expected = (weights @ v) / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), (q, k, v)),
        torch.autograd.grad(expected.sum(), (q, k, v)),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("position", ["alibi", "relative", "seasonal"])
def test_causal_lag_kernel_ignores_large_future_values(position):
    torch.manual_seed(42)
    model = SelfAttention(8, heads=2, causal=True, attention_type="linear", position_mode=position)
    q, k, v = [torch.rand(1, 2, 97, 4) for _ in range(3)]
    expected = model._linear_kernel(q, k, v, None, 97, position)
    v[:, :, 39:] *= 1e6
    actual = model._linear_kernel(q, k, v, None, 97, position)
    torch.testing.assert_close(actual[:, :, :39], expected[:, :, :39], atol=0, rtol=0)


def test_causal_relative_linear_prefix_survives_large_distant_lag():
    torch.manual_seed(15)
    model = SelfAttention(8, heads=2, causal=True, attention_type="linear",
                          position_mode="relative", rope_max_seq_len=32)
    with torch.no_grad():
        model.relative_pos_bias.zero_()
        model.relative_pos_bias[31 - 12] = 1000
    x = torch.randn(1, 79, 8, requires_grad=True)
    full = model(x)
    prefix = model(x[:, :8])
    torch.testing.assert_close(full[:, :8], prefix)
    grad_full = torch.autograd.grad(full[:, :8].sum(), x)[0]
    grad_prefix = torch.autograd.grad(prefix.sum(), x)[0]
    torch.testing.assert_close(grad_full, grad_prefix)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_causal_relative_extreme_bias_excludes_nonfinite_future(invalid):
    model = SelfAttention(8, heads=2, causal=True, attention_type="linear",
                          position_mode="relative", rope_max_seq_len=32)
    with torch.no_grad():
        model.relative_pos_bias[31 - 12].fill_(1000)
        x = torch.randn(1, 79, 8)
        expected = model(x)[:, :13]
        x[:, 13:] = invalid
        torch.testing.assert_close(model(x)[:, :13], expected, rtol=0, atol=0)


@pytest.mark.parametrize("bridge", [False, True])
def test_cosine_attention_extreme_temperature_preserves_finite_gradients(bridge):
    if bridge:
        model = AttentionBridge(16, 4, attention_type="cosine", position_mode="alibi")
    else:
        model = SelfAttention(16, heads=4, attention_type="cosine", position_mode="alibi")
    x = torch.randn(2, 12, 16, requires_grad=True)
    source = torch.randn(2, 7, 16, requires_grad=True)
    with torch.no_grad():
        model.cos_log_scale.fill_(1000)
    out = model(x, source) if bridge else model(x)
    out.square().sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(x.grad).all()
    assert model.cos_log_scale.grad.item() == 0
    if bridge:
        assert torch.isfinite(source.grad).all()


@pytest.mark.parametrize("bridge", [False, True])
def test_half_cosine_zero_direction_backward(bridge):
    torch.manual_seed(42)
    q = torch.randn(1, 2, 8, 8, dtype=torch.float16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    q[:, :, 0] = 0
    k[:, :, 1] = 0
    q.requires_grad_()
    k.requires_grad_()
    if bridge:
        model = AttentionBridge(16, 2, attention_type="cosine").half()
        def merged(x):
            return x.transpose(1, 2).reshape(1, 8, 16)
        output = model._cosine(merged(q), merged(k), merged(v), 1, 8, 8, q.new_zeros(1, 2, 8, 8))
    else:
        model = SelfAttention(16, heads=2, attention_type="cosine").half()
        output = model._cosine_kernel(q, k, v, None, 8)
    output.float().sum().backward()
    assert q.grad.isfinite().all() and k.grad.isfinite().all()
    assert q.grad[:, :, 0].count_nonzero() == k.grad[:, :, 1].count_nonzero() == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cosine_direction_and_gradient_for_large_finite_vectors(dtype):
    from darts.architecture.common.attention_math import _cosine_unit_vector

    vector = torch.tensor([[1e30, -2e30, 4e30]], dtype=dtype, requires_grad=True)
    reference = vector.detach().double().requires_grad_()
    actual = _cosine_unit_vector(vector)
    expected = F.normalize(reference, dim=-1)
    torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=1e-6)
    grad = torch.autograd.grad(actual.sum(), vector)[0]
    ref_grad = torch.autograd.grad(expected.sum(), reference)[0]
    torch.testing.assert_close(grad, ref_grad.to(dtype), atol=0, rtol=1e-6)


@pytest.mark.parametrize("width,heads", [(8, 0), (0, 2), (8, 16), (8, 3), (8, -2)])
def test_self_attention_rejects_invalid_head_layout(width, heads):
    with pytest.raises(ValueError, match="divisible by heads"):
        SelfAttention(width, heads=heads)


def test_self_attention_rejects_unknown_position_mode():
    with pytest.raises(ValueError, match="position_mode"):
        SelfAttention(8, heads=2, position_mode="unknown")


def test_rotary_double_cache_growth_matches_double_phase_reference():
    from darts.architecture.blocks.positional import RotaryPositionalEncoding

    rope = RotaryPositionalEncoding(9, max_seq_len=11, base=12345).half().double()
    prefix = rope(15)
    length = 4099
    cos, sin = rope(length)
    phase = torch.arange(length, dtype=torch.float64)[:, None] / (
        12345 ** (torch.arange(0, 8, 2, dtype=torch.float64) / 8)
    )
    for actual, expected, initial in zip((cos, sin), (phase.cos(), phase.sin()), prefix):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(actual[:15], initial, atol=0, rtol=0)


def test_causal_probsparse_prefix_ranking_with_growing_budget_and_ties():
    positions = torch.arange(150)
    scores = ((positions * 17) % 13).float().reshape(1, 1, -1)
    budgets = (positions.double() + 2).log().long().clamp_min(1)
    expected = torch.stack([
        (scores[..., :t] >= scores[..., t:t + 1]).sum(-1) < budgets[t]
        for t in range(scores.size(-1))
    ], dim=-1)
    selected = SelfAttention._prefix_top_queries(scores, budgets, int(budgets.max()))
    torch.testing.assert_close(selected, expected)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_probsparse_reuses_seeded_indices_after_inference(monkeypatch, device):
    attn = SelfAttention(8, heads=2, causal=False, attention_type="probsparse",
                         position_mode="none", dropout=0.0).to(device)
    randperm = torch.randperm
    lengths = []

    def counted(length, **kwargs):
        lengths.append(length)
        return randperm(length, **kwargs)

    monkeypatch.setattr(torch, "randperm", counted)
    for length, factor in [(64, 1), (64, 2), (65, 2)]:
        attn.PROBSPARSE_C = factor
        x = torch.randn(2, length, 8, device=device, requires_grad=True)
        with torch.inference_mode():
            expected = attn(x)
        actual = attn(x)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        assert x.grad.isfinite().all()
    assert lengths == [64, 64, 65]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_bridge_eval_key_samples_follow_seed_and_training_stream(device):
    bridge = AttentionBridge(16, 4, attention_type="probsparse").eval()
    device = torch.device(device)
    for seed in (13, 73):
        bridge._probsparse_gen.manual_seed(seed)
        reference = torch.Generator().manual_seed(seed)
        expected = torch.randperm(67, generator=reference)[:9].to(device)
        with torch.inference_mode():
            first = bridge._sample_encoder_keys(67, 9, device)
        torch.testing.assert_close(first, expected)
        assert bridge._sample_encoder_keys(67, 9, device) is first
        bridge.train()
        torch.testing.assert_close(bridge._sample_encoder_keys(67, 9, device), expected)
        expected_next = torch.randperm(67, generator=reference)[:9].to(device)
        torch.testing.assert_close(bridge._sample_encoder_keys(67, 9, device), expected_next)
        bridge.eval()


@pytest.mark.parametrize("mode", ["relative", "seasonal", "alibi"])
@pytest.mark.parametrize("causal", [False, True])
def test_local_position_bias_blocks_match_full_bias(mode, causal):
    model = SelfAttention(8, 2, causal=causal, attention_type="local",
                          position_mode=mode, dropout=0).double()
    x = torch.randn(2, 139, 8, dtype=torch.double, requires_grad=True)
    actual = model(x)
    q, k, v = model.to_qkv(x).reshape(2, 139, 3, 2, 4).permute(2, 0, 3, 1, 4)
    q, k, bias = model._apply_position_mode(q, k, mode)
    ref = model._local_kernel(q, k, v, bias, 139)
    expected = model.out_proj(ref.transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(actual, expected)
    inputs = (x, model.relative_pos_bias) if mode == "relative" else (x,)
    grad = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad))


@pytest.mark.parametrize("mode", ["seasonal", "alibi"])
@pytest.mark.parametrize(("dec", "enc"), [(139, 83), (83, 139)])
def test_bridge_local_bias_uses_absolute_encoder_decoder_positions(mode, dec, enc):
    bridge = AttentionBridge(8, 2, dropout=0, position_mode=mode, attention_type="local").double()
    query, source = (torch.randn(2, n, 8, dtype=torch.double, requires_grad=True)
                     for n in (dec, enc))
    actual = bridge(query, source)
    q, k, bias = bridge._apply_position_mode(
        bridge._reshape(bridge.q_proj(query), 2, dec),
        bridge._reshape(bridge.k_proj(source), 2, enc), mode, dec, enc,
    )
    raw = bridge._local(bridge._merge(q, 2, dec), bridge._merge(k, 2, enc),
                        bridge.v_proj(source), 2, dec, enc, bias)
    expected = bridge.norm(query + bridge.out_proj(raw))
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (query, source), grad),
                               torch.autograd.grad(expected, (query, source), grad))


def test_seasonal_bias_retains_phase_at_large_absolute_displacements():
    from darts.architecture.common.attention_math import _seasonal_relative_bias

    kwargs = dict(device=torch.device("cpu"), dtype=torch.float32)
    offsets = torch.arange(7)[None, :] - torch.arange(5)[:, None] + 48 * 10**7 + 1
    periods = torch.tensor([4, 8, 16, 24, 48], dtype=torch.double)
    wave = (2 * torch.pi * offsets[..., None].remainder(periods) / periods).cos().mean(-1)
    actual = _seasonal_relative_bias(5, 7, 1, lag_offset=48 * 10**7 + 1, **kwargs)
    torch.testing.assert_close(actual[0, 0], (0.1 * wave / 256).float(), atol=1e-10, rtol=1e-6)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_sinusoidal_phase_accuracy_and_training_after_inference(device):
    from darts.architecture.common.attention_math import _sinusoidal_features

    with torch.inference_mode():
        table = _sinusoidal_features(8192, 30, device=device, dtype=torch.float32)
    frequencies = 10000.0 ** (-torch.arange(15, dtype=torch.float64) / 15)
    phase = 8191 * frequencies
    expected = torch.cat((phase.sin(), phase.cos())).float()
    torch.testing.assert_close(table[-1].cpu(), expected, rtol=1e-6, atol=1e-7)
    scale = torch.tensor(1.0, device=device, requires_grad=True)
    reused = _sinusoidal_features(8192, 30, device=device, dtype=torch.float32)
    assert reused is table
    torch.testing.assert_close(torch.autograd.grad((scale * reused).sum(), scale)[0], table.sum())


def test_long_causal_mask_preserves_bounded_cache(monkeypatch):
    from darts.architecture.common import attention_math

    monkeypatch.setattr(attention_math, "_causal_mask_cache", {})
    device = torch.device("cpu")
    for length in range(1, 34):
        mask = attention_math._causal_mask(length, device)
        torch.testing.assert_close(mask, torch.ones_like(mask).triu(1))
    cached = attention_math._causal_mask_cache[device]
    assert cached.size(0) == 64
    long_mask = attention_math._causal_mask(2049, device)
    assert long_mask[0, -1] and not long_mask[-1, 0]
    assert attention_math._causal_mask_cache[device] is cached


@pytest.mark.parametrize("mode", ["relative", "alibi", "seasonal"])
@pytest.mark.parametrize(("queries", "keys", "selected"), [(8, 0, 2), (0, 9, 0), (8, 9, 0)])
def test_selected_position_bias_empty_dimensions(mode, queries, keys, selected):
    model = SelfAttention(8, heads=2)
    rows = torch.zeros(3, 2, selected, dtype=torch.long)
    bias = model._build_relative_bias(mode, queries, keys, rows.device, torch.float32, rows)
    assert bias.shape == (3, 2, selected, keys)
    if mode == "relative":
        grad, = torch.autograd.grad(bias.sum(), model.relative_pos_bias)
        torch.testing.assert_close(grad, torch.zeros_like(grad))


@pytest.mark.parametrize(("batch", "length"), [(3, 9), (3, 1), (0, 1), (0, 5), (2, 0), (0, 0)])
def test_learned_pooling_shared_query_projection_matches_multihead_attention(batch, length):
    from darts.architecture.blocks.bridges import LearnedPoolingBridge

    model = LearnedPoolingBridge(12, num_queries=5, num_heads=3).double()
    source = torch.randn(batch, length, 12, dtype=torch.double, requires_grad=True)
    actual = model(source)
    expected, _ = model.attn(model.queries.expand(batch, -1, -1), source, source,
                             need_weights=False)
    expected = model.norm(expected)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    inputs = (source, *model.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad))


@pytest.mark.parametrize("summary_vector", [False, True])
def test_single_source_pooling_inference_matches_attention(summary_vector):
    from darts.architecture.blocks.bridges import LearnedPoolingBridge

    model = LearnedPoolingBridge(12, num_queries=5, num_heads=3, dropout=0.5).double().eval()
    source = torch.randn(3, 1, 12, dtype=torch.double)
    with torch.inference_mode():
        actual = model(source[:, 0] if summary_vector else source)
        reference, _ = model.attn(model.queries.expand(3, -1, -1), source, source,
                                  need_weights=False)
        torch.testing.assert_close(actual, model.norm(reference))
        saved = actual[:, 1].clone()
        actual[:, 0].zero_()
        torch.testing.assert_close(actual[:, 1], saved)


@pytest.mark.parametrize("mode", ["sdp", "local", "probsparse"])
@pytest.mark.parametrize("position", ["seasonal", "rope", "auto"])
def test_single_source_bridge_inference_matches_regular_forward(mode, position):
    model = AttentionBridge(16, 4, attention_type=mode, position_mode=position, dropout=0.5).eval()
    q = torch.randn(3, 39, 16)
    source = torch.randn(3, 16)
    expected = model(q, encoder_context=source).detach()
    with torch.inference_mode():
        actual = model(q, encoder_context=source)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("method", ["_cosine", "_linear"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_bridge_large_values_match_double_precision(method, device):
    bridge = AttentionBridge(8, 2, dropout=0).eval().to(device)
    q = torch.ones(1, 4, 8, device=device, requires_grad=True)
    k = torch.linspace(0.1, 1, 256, device=device).reshape(1, 32, 8).requires_grad_()
    v = (k.detach() * 1e38).requires_grad_()
    inputs = (q, k, v)
    reference_inputs = tuple(x.detach().double().requires_grad_() for x in inputs)
    run = getattr(bridge, method)
    actual = run(*inputs, 1, 4, 32)
    qr, kr, vr = (x.reshape(1, -1, 2, 4).transpose(1, 2) for x in reference_inputs)
    if method == "_cosine":
        qr = torch.nn.functional.normalize(qr, dim=-1).relu() + 1e-6
        kr = torch.nn.functional.normalize(kr, dim=-1).relu() + 1e-6
    else:
        qr = torch.nn.functional.elu(qr * bridge.scale) + 1
        kr = torch.nn.functional.elu(kr) + 1
    weights = qr @ kr.transpose(-1, -2)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    expected = (weights @ vr).transpose(1, 2).reshape_as(actual)
    torch.testing.assert_close(actual, expected.float())
    grad = torch.full_like(actual, 1e-30)
    for result, reference, tolerance in zip(torch.autograd.grad(actual, inputs, grad),
                                            torch.autograd.grad(expected, reference_inputs, grad.double()),
                                            (8, 8, 1e-35)):
        torch.testing.assert_close(result, reference.float(), rtol=1e-3, atol=tolerance)


@pytest.mark.parametrize("bridge", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_sparse_and_selected_probsparse_rows_preserve_large_means(bridge, device):
    # Uniform scores make the lazy fill and the selected SDPA rows identical.
    q = torch.zeros(1, 2, 64, 4, device=device)
    v = torch.linspace(0.5, 1, 64, device=device)[None, None, :, None]
    v = (v.expand_as(q) * 1e38).contiguous().requires_grad_()
    if bridge:
        layer = AttentionBridge(8, 2, dropout=0).to(device).eval()
        tokens = lambda x: x.transpose(1, 2).reshape(1, 64, 8)
        actual = layer._probsparse(tokens(q), tokens(q), tokens(v), 1, 64, 64)
    else:
        layer = SelfAttention(8, 2, causal=False, dropout=0).to(device).eval()
        actual = layer._probsparse_kernel(q, q, v, None, 1, 2, 64)
    torch.testing.assert_close(actual, v.double().mean().float().expand_as(actual))
    gradient, = torch.autograd.grad(actual.sum(), v)
    torch.testing.assert_close(gradient, torch.ones_like(v))


def test_causal_sdp_and_probsparse_boolean_masks_exclude_future_values():
    layer = SelfAttention(8, 2, dropout=0, causal=True).eval()
    q = torch.zeros(1, 2, 64, 4)
    v = torch.ones_like(q, requires_grad=True)
    allowed = torch.ones(64, 64, dtype=torch.bool)
    allowed[0, 0] = False
    for mode in ("sdp", "probsparse"):
        out = layer._apply_kernel(mode, q, q, v, allowed, 1, 2, 64)
        torch.testing.assert_close(out[:, :, 0], torch.zeros_like(out[:, :, 0]))
        grad, = torch.autograd.grad(out[:, :, :8].sum(), v)
        assert grad[:, :, 8:].count_nonzero() == 0


@pytest.mark.parametrize("length", [7, 64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_causal_probsparse_large_values_preserve_prefix_means(length, device):
    layer = SelfAttention(8, 2, causal=True, dropout=0).eval().to(device)
    q = torch.zeros(1, 2, length, 4, device=device)
    v = torch.full_like(q, 1e38)
    v[:, :, :3] = 1e-38
    v.requires_grad_()
    actual = layer._probsparse_kernel(q, q, v, None, 1, 2, length)
    count = torch.arange(1, length + 1, device=device).view(1, 1, -1, 1)
    reference = v.double().cumsum(dim=2) / count
    torch.testing.assert_close(actual, reference.float(), atol=0, rtol=1e-5)
    upstream = torch.ones_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, v, upstream),
                               torch.autograd.grad(reference, v, upstream.double()))


@pytest.mark.parametrize("mode", ["bridge", "causal", "noncausal"])
@pytest.mark.parametrize("kernel", ["linear", "probsparse"])
def test_attention_excludes_disallowed_values_from_all_rows(mode, kernel):
    q = torch.zeros(1, 64, 8)
    keys = 31 if mode == "bridge" else 64
    k = torch.zeros(1, keys, 8)
    v = torch.randn_like(k, requires_grad=True)
    # Every query can see key zero alone, except the final all-masked row.
    mask = torch.zeros(64, keys, dtype=torch.bool)
    mask[:-1, 0] = True
    if mode == "bridge":
        layer = AttentionBridge(8, 2, dropout=0).eval()
        run = getattr(layer, f"_{kernel}")
        actual = run(q, k, v, 1, 64, keys, mask)
    else:
        layer = SelfAttention(8, 2, causal=mode == "causal", dropout=0).eval()
        def heads(x):
            return x.reshape(1, 64, 2, 4).transpose(1, 2)
        actual = layer._apply_kernel(kernel, heads(q), heads(k), heads(v), mask, 1, 2, 64)
        actual = actual.transpose(1, 2).reshape_as(q)
    torch.testing.assert_close(actual[:, :-1], v[:, :1].expand_as(actual[:, :-1]))
    assert actual[:, -1].count_nonzero() == 0
    grad, = torch.autograd.grad(actual.sum(), v)
    assert grad[:, 1:].count_nonzero() == 0


@pytest.mark.parametrize("mode", [None, "alibi", "seasonal"])
def test_local_bridge_full_window_uses_one_sdpa_call(monkeypatch, mode):
    bridge = AttentionBridge(8, 2, dropout=0).eval()
    q, k, v = (torch.randn(2, length, 8, requires_grad=True) for length in (131, 3, 3))
    bias = None if mode is None else bridge._build_relative_bias(mode, 131, 3, q.device, q.dtype)
    expected = bridge._sdp(q, k, v, 2, 131, 3, bias)
    calls = []
    original = bridge._sdp
    def record(*args):
        calls.append(args[-1])
        return original(*args)
    monkeypatch.setattr(bridge, "_sdp", record)
    actual = bridge._local(q, k, v, 2, 131, 3, deferred_mode=mode)
    assert len(calls) == 1
    if mode is None:
        assert calls[0] is None
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (q, k, v), upstream),
                               torch.autograd.grad(expected, (q, k, v), upstream))


def test_single_key_probsparse_skips_ranking_and_preserves_training_dropout(monkeypatch):
    import math

    layer = AttentionBridge(8, 2, dropout=0, attention_type="probsparse").train()
    q, k, v = (torch.randn(1, length, 8, requires_grad=True) for length in (80, 1, 1))
    calls = []
    sampler = layer._sample_encoder_keys
    def sample(*args):
        calls.append(args)
        return sampler(*args)
    monkeypatch.setattr(layer, "_sample_encoder_keys", sample)
    actual = layer._probsparse(q, k, v, 1, 80, 1)
    assert not calls
    torch.testing.assert_close(actual, v.expand_as(actual))
    grad_q, grad_k, grad_v = torch.autograd.grad(actual.sum(), (q, k, v))
    torch.testing.assert_close(grad_q, torch.zeros_like(q))
    torch.testing.assert_close(grad_k, torch.zeros_like(k))
    torch.testing.assert_close(grad_v, torch.full_like(v, 80))

    layer.dropout_p = 1
    dropped = layer._probsparse(q, k, v, 1, 80, 1)
    assert not calls
    budget = int(layer.PROBSPARSE_C * math.log(81))
    assert (dropped[0, :, 0] == 0).sum() == budget


def test_probsparse_bridge_full_key_ranking_matches_dense_reference(monkeypatch):
    import math

    model = AttentionBridge(8, 2, dropout=0).double().train()
    def unexpected_sample(*args):
        pytest.fail("all eight keys fit the ranking budget")
    monkeypatch.setattr(model, "_sample_encoder_keys", unexpected_sample)
    q, k, v = (torch.randn(1, n, 8, dtype=torch.double, requires_grad=True)
               for n in (64, 8, 8))
    actual = model._probsparse(q, k, v, 1, 64, 8)
    qh, kh, vh = (x.reshape(1, -1, 2, 4).transpose(1, 2) for x in (q, k, v))
    scores = qh @ kh.transpose(-1, -2)
    rank = scores.amax(-1) - scores.mean(-1)
    selected = rank.topk(int(model.PROBSPARSE_C * math.log(65))).indices
    active = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, selected, True)
    expected = torch.where(active.unsqueeze(-1), (scores * model.scale).softmax(-1) @ vh,
                           vh.mean(2, keepdim=True)).transpose(1, 2).reshape_as(actual)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (q, k, v), upstream),
                               torch.autograd.grad(expected, (q, k, v), upstream))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_probsparse_wide_half_queries_rank_across_blocks(device):
    from darts.architecture.common.attention_math import _probsparse_top_queries

    # Converting the full query tensor to float32 exceeds the 8 MiB block budget.
    q = torch.zeros(1, 2, 2051, 512, dtype=torch.float16, device=device)
    k = q.new_zeros(1, 2, 3, 512)
    k[:, :, 0, 0] = 1
    peaks = torch.tensor([[2050, 0, 1511], [10, 2049, 105]], device=device)
    q[0, torch.arange(2, device=device)[:, None], peaks, 0] = q.new_tensor([3, 2, 1])
    actual = _probsparse_top_queries(q, k, count=3)
    torch.testing.assert_close(actual, peaks.unsqueeze(0))


def test_patch_mode_resolution_is_deterministic_during_search():
    from darts.architecture.blocks.transformers import LightweightTransformerEncoder

    model = LightweightTransformerEncoder(
        8, 8, num_layers=1, enable_patch_search=True, patching_mode="auto"
    ).half()
    alpha = model.patch_alpha_logits
    with torch.no_grad():
        alpha.fill_(100)
        alpha[-1] = 100.125
    rng = torch.get_rng_state()
    for training in (True, False):
        model.train(training)
        torch.testing.assert_close(model.get_patch_mode_probs(), alpha.softmax(0))
        assert model.resolve_patch_mode() == model.patch_mode_names[-1]
        assert torch.equal(torch.get_rng_state(), rng)
    model.variant_gdas = False
    weights = model._get_patch_mode_weights(temperature=0.001)
    torch.testing.assert_close(weights, (alpha.float() / 0.001).softmax(0).half())


@pytest.mark.parametrize("layer_type", [SelfAttention, AttentionBridge])
@pytest.mark.parametrize("training", [False, True])
def test_attention_search_temperature_preserves_large_common_offset(layer_type, training):
    layer = layer_type(8, 2, position_mode="auto", attention_type="auto").half()
    layer.train(training)
    layer.set_temperature(0.001)
    for alpha, mix in ((layer.attn_alphas, layer._attn_mix_weights),
                       (layer.position_alphas, layer._position_mix_weights)):
        with torch.no_grad():
            alpha.fill_(100)
        weights = mix()
        assert weights.dtype == alpha.dtype
        assert weights.isfinite().all()
        torch.testing.assert_close(weights.sum(), weights.new_tensor(1))
        assert torch.autograd.grad(weights[0], alpha)[0].isfinite().all()


def test_sequence_path_dropout_retains_sampled_operation(monkeypatch):
    from darts.architecture.blocks.sequence import BaseMixedSequenceBlock

    model = BaseMixedSequenceBlock(4, 4, 8, arch_path_keep_prob=0.5).half()
    with torch.no_grad():
        model.alphas.copy_(torch.tensor([100.0, 0.0, 0.0]))
        model.layer_alpha_offsets.zero_()
    model.temperature = 0.001
    def keep_inactive(probs):
        mask = torch.ones_like(probs)
        mask[:, 0] = 0
        return mask

    monkeypatch.setattr(torch, "bernoulli", keep_inactive)
    for training in (True, False):
        model.train(training)
        weights = model._get_arch_weights()
        torch.testing.assert_close(weights[:, 0], torch.ones_like(weights[:, 0]))
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[:, 0]))
        assert torch.autograd.grad(weights[:, 0].sum(), model.alphas)[0].isfinite().all()


def test_decomposition_filter_initializes_every_channel_as_identity():
    from darts.architecture.blocks.sequence import SearchableDecomposition

    model = SearchableDecomposition(4, kernel_size=3)
    with torch.no_grad():
        model.alpha_logits.copy_(torch.tensor([-100., -100., -100., 100.]))
    x = torch.randn(2, 7, 4, requires_grad=True)
    output = model(x)
    torch.testing.assert_close(output, x, rtol=0, atol=0)
    upstream = torch.randn_like(output)
    grad, = torch.autograd.grad(output, x, upstream)
    torch.testing.assert_close(grad, upstream, rtol=0, atol=0)


@pytest.mark.parametrize("role", ["encoder", "decoder"])
def test_fixed_conversion_preserves_double_decomposition_and_transformer(role):
    cls = MixedEncoder if role == "encoder" else MixedDecoder
    source = cls(4, 8, seq_len=12, dropout=0).double().eval()
    with torch.no_grad():
        source.searchable_decomp.learnable_filter.weight.uniform_()
    convert = getattr(ArchitectureConverter, f"create_fixed_{role}")
    fixed = convert(source, dropout=0.3)
    assert all(not module.training for module in fixed.modules())
    assert len(fixed.rnn.layers) == len(source.transformer.layers)
    assert all(p.dtype == torch.float64 for p in fixed.parameters())
    x = torch.randn(2, 12, 4, dtype=torch.float64)
    torch.testing.assert_close(
        fixed.searchable_decomp(x, fixed.decomposition_temperature),
        source.searchable_decomp(x, source.temperature), rtol=0, atol=0,
    )
    memory = torch.randn(2, 12, 8, dtype=x.dtype)
    out = fixed(x)[0] if role == "encoder" else fixed(x, memory, encoder_output=memory)[0]
    assert out.isfinite().all()


@pytest.mark.parametrize("options,expected", [({}, 0.35), ({"dropout": 0.15}, 0.15)])
def test_fixed_decoder_preserves_training_configuration(options, expected):
    source = MixedDecoder(4, 8, seq_len=12, dropout=0.35, use_checkpoint=True)
    fixed = ArchitectureConverter.create_fixed_decoder(source, **options)
    assert fixed.rnn.use_checkpoint
    dropout = [m.p for m in fixed.rnn.modules() if isinstance(m, torch.nn.Dropout)]
    assert dropout and set(dropout) == {expected}


@pytest.mark.parametrize("role", ["encoder", "decoder"])
def test_gradient_free_training_forward_skips_checkpoint(role, monkeypatch):
    from unittest.mock import Mock
    from darts.architecture.blocks import transformers

    checkpoint = Mock(wraps=transformers.checkpoint)
    monkeypatch.setattr(transformers, "checkpoint", checkpoint)
    cls = (transformers.LightweightTransformerEncoder if role == "encoder"
           else transformers.LightweightTransformerDecoder)
    model = cls(8, 8, num_layers=2, dropout=0.25, use_checkpoint=True)
    x = torch.randn(2, 7, 8)
    args = (x,) if role == "encoder" else (x, x)
    with torch.no_grad():
        model(*args)
    checkpoint.assert_not_called()
    model(*args)[0].sum().backward()
    assert checkpoint.call_count == len(model.layers)


def test_single_path_patch_search_backpropagates_to_architecture_logits():
    from darts.architecture.blocks.transformers import LightweightTransformerEncoder

    torch.manual_seed(73)
    model = LightweightTransformerEncoder(
        4, 8, num_layers=1, dropout=0, enable_patch_search=True, patching_mode="auto"
    )
    x = torch.randn(2, 16, 4)
    output, _, _ = model(x, variant_gdas=True)
    grad, = torch.autograd.grad(output.square().mean(), model.patch_alpha_logits)
    assert grad.isfinite().all() and grad.abs().max() > 0


@pytest.mark.parametrize("training", [True, False])
def test_decoder_style_and_memory_weights_at_low_temperature(training):
    model = MixedDecoder(4, 8, seq_len=12, temperature=.001, variant_gdas=False).half()
    model.train(training)
    for logits, getter in ((model.decode_style_alphas, model.get_decode_style_weights),
                           (model.memory_query_alphas, model._get_memory_query_weights)):
        with torch.no_grad():
            logits.fill_(100)
        weights = getter()
        assert weights.isfinite().all()
        torch.testing.assert_close(weights.sum(), weights.new_tensor(1))
        grad, = torch.autograd.grad(weights[0], logits)
        assert grad.isfinite().all()


def test_decoder_memory_inspection_and_hard_routing():
    model = MixedDecoder(4, 8, seq_len=12, temperature=100, dropout=0).bfloat16()
    with torch.no_grad():
        model.memory_query_alphas.zero_()
        model.memory_query_alphas[-1] = 0.001
    rng = torch.get_rng_state()
    probs = model._get_memory_query_weights(probabilities_only=True)
    assert torch.equal(torch.get_rng_state(), rng)
    # BF16 probabilities tie even though the last logit wins.
    assert probs.unique().numel() == 1
    model.eval()
    assert model._get_memory_query_weights().argmax() == probs.numel() - 1
    source = torch.randn(2, 12, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        actual = model._build_shared_memory(source, None, None)
        expected = model._resize_memory_queries(
            model.memory_pool_bridges[-1](source), model.default_memory_num_queries
        )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_bf16_patch_and_decoder_style_choices_agree_with_logits():
    encoder = MixedEncoder(4, 8, seq_len=12).bfloat16().eval().transformer
    decoder = MixedDecoder(4, 8, seq_len=12).bfloat16().eval()
    with torch.no_grad():
        for logits in (encoder.patch_alpha_logits, decoder.decode_style_alphas):
            logits.zero_()
            logits[-1] = 0.0001
            assert logits.softmax(0).unique().numel() == 1
    assert encoder._get_patch_mode_weights().argmax() == len(encoder.patch_mode_names) - 1
    assert decoder.get_decode_style_weights().argmax() == len(decoder.decode_style_names) - 1
    assert encoder.resolve_patch_mode() == encoder.patch_mode_names[-1]
    assert decoder.resolve_decode_style() == decoder.decode_style_names[-1]


@pytest.mark.parametrize("kind", [SelfAttention, AttentionBridge])
def test_bf16_position_mode_dispatch_matches_resolver(kind, monkeypatch):
    from unittest.mock import Mock

    layer = kind(8, 2, attention_type="sdp", position_mode="auto").bfloat16().eval()
    with torch.no_grad():
        layer.position_alphas.zero_()
        layer.position_alphas[-1] = 0.0001
    assert layer.get_position_mode_probs().unique().numel() == 1
    apply = Mock(wraps=layer._apply_position_mode)
    monkeypatch.setattr(layer, "_apply_position_mode", apply)
    x = torch.randn(2, 5, 8, dtype=torch.bfloat16)
    args = (x,) if kind is SelfAttention else (x, x)
    layer(*args)
    assert apply.call_args.args[2] == layer.resolve_position_mode() == layer.POSITION_MODES[-1]


def test_bf16_fixed_encoder_retains_close_patch_and_position_winners():
    mixed = MixedEncoder(4, 8, seq_len=12).bfloat16().eval()
    with torch.no_grad():
        patch = mixed.transformer.patch_alpha_logits
        patch.zero_()
        patch[-1] = 0.0001
        for layer in mixed.transformer.layers:
            attn = layer["self_attn"]
            attn.position_alphas.zero_()
            attn.position_alphas[-1] = 0.0001
    fixed = ArchitectureConverter.create_fixed_encoder(mixed)
    assert fixed.rnn.patching_mode == mixed.transformer.patch_mode_names[-1]
    for layer in fixed.rnn.layers:
        assert layer["self_attn"].position_mode == attn.POSITION_MODES[-1]


@pytest.mark.parametrize("kind", [SelfAttention, AttentionBridge])
def test_hard_position_evaluation_matches_frozen_forecast(kind):
    import copy

    model = kind(8, 2, attention_type="sdp", position_mode="auto", variant_gdas=True).eval()
    with torch.no_grad():
        model.position_alphas.zero_()
        model.position_alphas[-1] = 0.1
    frozen = copy.deepcopy(model)
    frozen.freeze_position_mode(model.resolve_position_mode())
    x = torch.randn(2, 5, 8)
    args = (x,) if kind is SelfAttention else (x, x)
    expected = frozen(*args)
    output = model(*args)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    grad, = torch.autograd.grad(output.square().mean(), model.position_alphas)
    assert grad.isfinite().all()
    with torch.no_grad():
        torch.testing.assert_close(model(*args), frozen(*args), rtol=0, atol=0)


@pytest.mark.parametrize("pool", [True, False])
def test_converted_decoder_passes_searched_memory_to_transformer(pool):
    source = MixedDecoder(4, 8, seq_len=12, dropout=0, use_learned_memory_pooling=pool).eval()
    history = torch.randn(2, 12, 8)
    context = history[:, -1:]
    with torch.no_grad():
        if pool:
            source.memory_query_alphas.zero_()
            source.memory_query_alphas[0] = 1
        expected = source._build_shared_memory(context, history, None)
        fixed = ArchitectureConverter.create_fixed_decoder(source)
        seen = []
        hook = fixed.rnn.register_forward_pre_hook(lambda _, args: seen.append(args[1]))
        try:
            fixed(torch.randn(2, 4, 4), context, encoder_output=history)
        finally:
            hook.remove()
    torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)


def test_legacy_converted_decoder_strict_load_and_context_routing():
    source = MixedDecoder(4, 8, seq_len=12, dropout=0).eval()
    current = ArchitectureConverter.create_fixed_decoder(source)
    old_state = {k: v for k, v in current.state_dict().items() if not k.startswith("memory_pool.")}
    with pytest.raises(RuntimeError, match="memory_pool"):
        current.load_state_dict(old_state)
    legacy = ArchitectureConverter.create_fixed_decoder(source, legacy_decoder_memory=True)
    legacy.load_state_dict(old_state, strict=True)
    history = torch.randn(2, 12, 8)
    context = torch.randn(2, 1, 8)
    target = torch.randn(2, 4, 4)
    with torch.no_grad():
        with_history = legacy(target, context, encoder_output=history)[0]
        context_only = legacy(target, context)[0]
    torch.testing.assert_close(with_history, context_only, rtol=0, atol=0)
