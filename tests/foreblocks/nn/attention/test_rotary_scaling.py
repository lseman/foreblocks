import pytest
import torch

from foreblocks.nn.embeddings.rotary import RotaryEmbedding, apply_rotary_emb


def test_linear_position_scaling_preserves_rotation_and_decode_offset():
    torch.manual_seed(42)
    qkv = torch.randn(2, 9, 3, 2, 8)
    scaled = RotaryEmbedding(8, scaling_type="linear", scaling_factor=2)
    output = scaled(qkv.clone())
    expected = RotaryEmbedding(8)(qkv[:, ::2].contiguous())
    torch.testing.assert_close(output[:, ::2], expected)
    decoded = scaled(qkv[:, 5:].clone(), seqlen_offset=5)
    torch.testing.assert_close(decoded, output[:, 5:])


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("row_tables", [False, True])
@pytest.mark.parametrize("shared_offset", [False, True])
def test_packed_offsets_match_independent_rotations(device, row_tables, shared_offset):
    torch.manual_seed(7)
    lengths = [3, 0, 4, 2]
    boundaries = torch.tensor([0, 3, 3, 7, 9], device=device, dtype=torch.int32)
    offsets = 2 if shared_offset else torch.tensor([1, 9, 2, 3], device=device)
    angles = torch.randn((4, 6, 3) if row_tables else (6, 3), device=device)
    cos, sin = angles.cos(), angles.sin()
    x = torch.randn(9, 2, 8, device=device, requires_grad=True)
    result = apply_rotary_emb(
        x, cos, sin, seqlen_offsets=offsets, cu_seqlens=boundaries, max_seqlen=4
    )
    parts = []
    for row, piece in enumerate(x.split(lengths)):
        if piece.size(0):
            start = offsets if shared_offset else int(offsets[row])
            table = angles[row] if row_tables else angles
            phase = table[start : start + piece.size(0), None]
            a, b, tail = piece.split([3, 3, 2], dim=-1)
            parts.append(
                torch.cat(
                    (
                        a * phase.cos() - b * phase.sin(),
                        b * phase.cos() + a * phase.sin(),
                        tail,
                    ),
                    dim=-1,
                )
            )
    reference = torch.cat(parts)
    torch.testing.assert_close(result, reference)
    grad = torch.randn_like(result)
    torch.testing.assert_close(
        torch.autograd.grad(result, x, grad)[0],
        torch.autograd.grad(reference, x, grad)[0],
    )


@pytest.mark.parametrize("method", ["ntk", "yarn"])
def test_transformer_scaled_rotations_match_frequency_formula(method):
    import math

    from foreblocks.nn.attention.multihead import MultiAttention
    from foreblocks.nn.transformer.config import TransformerConfig

    dim, factor, context = 16, 4, 512
    config = TransformerConfig(
        d_model=32,
        n_heads=2,
        position="rope",
        rope_scaling=method,
        rope_scaling_factor=factor,
        rope_original_context_length=context,
    )
    rope = MultiAttention(config.attention_config()).rotary_emb
    qkv = torch.zeros(1, 13, 3, 2, dim)
    qkv[..., : dim // 2] = 1
    rotated = rope(qkv)[0, -1, 0, 0]
    expected = []
    for pair in range(dim // 2):
        exponent = -2 * pair / dim
        frequency = 10000**exponent
        amplitude = 1.0
        if method == "ntk":
            frequency = (10000 * factor ** (dim / (dim - 2))) ** exponent
        else:
            rotations = context * frequency / (2 * math.pi)
            weight = min(1, max(0, (rotations - 1) / 31))
            frequency *= weight + (1 - weight) / factor
            amplitude += 0.1 * math.log(factor)
        expected.append(
            [amplitude * math.cos(12 * frequency), amplitude * math.sin(12 * frequency)]
        )
    torch.testing.assert_close(rotated, torch.tensor(expected).T.flatten())


@pytest.mark.parametrize("method", ["ntk", "yarn", "xpos"])
def test_scaled_static_decode_reuses_tables_and_matches_full_attention(method):
    from foreblocks.nn.attention.cache.kv import StaticKVCache
    from foreblocks.nn.attention.multihead import MultiAttention
    from foreblocks.nn.transformer.config import TransformerConfig

    torch.manual_seed(13)
    model = MultiAttention(
        TransformerConfig(
            d_model=32,
            n_heads=2,
            position="rope",
            rope_scaling="none" if method == "xpos" else method,
            xpos_scale_base=32 if method == "xpos" else None,
            rope_scaling_factor=4,
            rope_original_context_length=8,
        ).attention_config()
    ).eval()
    x = torch.randn(2, 13, 32)
    cache = StaticKVCache(2, 2, 16, 16, device="cpu", dtype=x.dtype)
    state = {"static_cache": cache}
    with torch.no_grad():
        full = model(x, is_causal=True)[0]
        prefix = model(x[:, :8], layer_state=state, is_causal=True)[0]
        table = model.rotary_emb._cos_cached
        tail = model(x[:, 8:], layer_state=state, is_causal=True)[0]
    if method != "xpos":
        assert table.shape[0] == 16 and model.rotary_emb._cos_cached is table
    torch.testing.assert_close(torch.cat([prefix, tail], 1), full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", ["linear", "gla", "deltanet", "gated_delta", "gdn2", "pgdn", "kimi"])
def test_linear_encoder_uses_configured_rotary_frequencies(backend):
    from foreblocks.nn.transformer.encoder import TransformerEncoder

    torch.manual_seed(21)
    encoder = TransformerEncoder(
        input_size=4,
        d_model=32,
        n_heads=2,
        num_layers=1,
        attention=backend,
        position="rope",
        rope_scaling="yarn",
        rope_scaling_factor=4,
        rope_original_context_length=96,
        rope_base=3200,
        xpos_scale_base=128,
        patching="none",
    ).eval()
    with torch.no_grad():
        output = encoder(torch.randn(2, 12, 4)).last_hidden_state
    assert output.shape == (2, 12, 32) and torch.isfinite(output).all()
    (rope,) = [
        m
        for m in encoder.modules()
        if isinstance(m, RotaryEmbedding) and m._cos_cached is not None
    ]
    ref = RotaryEmbedding(
        16, base=3200, scale_base=128, scaling_type="yarn", scaling_factor=4, original_context_length=96
    )
    ref._update_cos_sin_cache(12, device=output.device, dtype=output.dtype, xpos_center=0)
    torch.testing.assert_close(rope._cos_k_cached[:12], ref._cos_k_cached)
    torch.testing.assert_close(rope._cos_cached[:12], ref._cos_cached)
    torch.testing.assert_close(rope._sin_cached[:12], ref._sin_cached)


@pytest.mark.parametrize("scale_base", [None, 512])
def test_rotary_training_reuses_tables_built_in_inference(scale_base):
    rotary = RotaryEmbedding(8, scale_base=scale_base)
    qkv = torch.randn(2, 13, 3, 2, 8, requires_grad=True)
    with torch.inference_mode():
        rotary(qkv.detach().clone())
        cached = rotary._cos_cached
    output = rotary(qkv.clone())
    assert rotary._cos_cached is cached
    reference = RotaryEmbedding(8, scale_base=scale_base)(qkv.clone())
    upstream = torch.randn_like(output)
    torch.testing.assert_close(torch.autograd.grad(output, qkv, upstream)[0],
                               torch.autograd.grad(reference, qkv, upstream)[0])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_xpos_long_tables_match_rounded_float_reference(device, dtype):
    device = torch.device(device)
    model = RotaryEmbedding(16, scale_base=512).to(device=device, dtype=dtype)
    reference = RotaryEmbedding(16, scale_base=512).to(device)
    model._update_cos_sin_cache(4099, device, dtype)
    reference._update_cos_sin_cache(4099, device, torch.float32)
    for name in ("_cos_cached", "_sin_cached", "_cos_k_cached", "_sin_k_cached"):
        torch.testing.assert_close(getattr(model, name), getattr(reference, name).to(dtype),
                                   rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_xpos_releases_all_cuda_tables_when_moved_to_cpu():
    import weakref

    model = RotaryEmbedding(8, scale_base=512).cuda()
    qkv = torch.randn(1, 17, 3, 2, 8)
    with torch.no_grad():
        model(qkv.cuda())
    names = ("_cos_cached", "_sin_cached", "_cos_k_cached", "_sin_k_cached")
    old_tables = [weakref.ref(getattr(model, name)) for name in names]
    model.cpu()
    assert all(ref() is None for ref in old_tables)
    torch.testing.assert_close(model(qkv.clone()), RotaryEmbedding(8, scale_base=512)(qkv.clone()))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_rotary_precision_roundtrip_restores_full_precision_tables(device, dtype):
    device = torch.device(device)
    options = dict(dim=16, scale_base=512, scaling_type="yarn", scaling_factor=2)
    reference = RotaryEmbedding(**options, device=device)
    converted = RotaryEmbedding(**options, device=device).to(dtype=dtype).float()
    for model in (reference, converted):
        model._update_cos_sin_cache(2049, device, torch.float32)
    for name in ("_cos_cached", "_sin_cached", "_cos_k_cached", "_sin_k_cached"):
        torch.testing.assert_close(getattr(converted, name), getattr(reference, name),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_alibi_inference_cache_on_requested_device_supports_autograd(device):
    from foreblocks.nn.embeddings.alibi_bias import ALiBiPositionalBias

    bias = ALiBiPositionalBias(2, slopes=[0.5, 0.25])
    target = torch.device(device)
    with torch.inference_mode():
        warm = bias(6, 7, device=target)
    cached = bias(3, 4, device=target)
    assert cached.data_ptr() == warm.data_ptr()
    reference = bias(3, 4, device=target, query_offset=torch.zeros(1, dtype=torch.long))
    torch.testing.assert_close(cached, reference)
    scale = torch.ones_like(cached, requires_grad=True)
    (scale * cached).sum().backward()
    torch.testing.assert_close(scale.grad, reference)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_double_rotary_decode_matches_analytic_phase(device):
    rotary = RotaryEmbedding(14).to(device).double()
    qkv = torch.zeros(1, 1, 3, 1, 14, device=device, dtype=torch.float64)
    qkv[..., :7] = 1
    indices = torch.arange(7, device=device, dtype=torch.float64)
    phase = 8191 / (10000 ** (indices / 7))
    expected = torch.cat((phase.cos(), phase.sin()))
    output = rotary(qkv, seqlen_offset=8191)
    torch.testing.assert_close(output[0, 0, 0, 0], expected, atol=2e-12, rtol=2e-12)


def test_empty_batch_with_per_example_rotary_offsets():
    qkv = torch.empty(0, 3, 3, 2, 8)
    offsets = torch.empty(0, dtype=torch.long)
    result = RotaryEmbedding(8)(qkv, seqlen_offset=offsets)
    assert result.shape == qkv.shape


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_attention_rotary_cache_covers_longer_key_sequence(device):
    from foreblocks.nn.attention.preparation.position import _AttentionPositions

    positions = _AttentionPositions()
    positions.rotary_emb = RotaryEmbedding(8)
    q = torch.randn(2, 3, 2, 8, device=device)
    k = torch.randn(2, 1, 5, 8, device=device)
    offsets = torch.tensor([0, 4], device=device)
    actual_q, actual_k = positions._apply_rope(q, k, offsets)
    for row, offset in enumerate([0, 4]):
        for source, actual in [(q, actual_q), (k, actual_k)]:
            times = torch.arange(source.size(2), device=device) + offset
            phases = times[:, None] * positions.rotary_emb.inv_freq.to(device)
            a, b = source[row].chunk(2, dim=-1)
            expected = torch.cat((a * phases.cos() - b * phases.sin(),
                                  b * phases.cos() + a * phases.sin()), dim=-1)
            torch.testing.assert_close(actual[row], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("scale_base", [None, 64])
def test_attention_interleaved_strided_cuda_matches_eager_gradients(scale_base):
    from foreblocks.nn.attention.preparation.position import _AttentionPositions
    from foreblocks.nn.embeddings.rotary import apply_rotary_emb_torch

    positions = _AttentionPositions()
    rope = RotaryEmbedding(8, interleaved=True, scale_base=scale_base)
    positions.rotary_emb = rope
    q, k = [
        torch.randn(2, 7, heads, 12, device="cuda").transpose(1, 2).requires_grad_()
        for heads in (4, 2)
    ]
    outputs = positions._apply_rope(q, k, seqlen_offset=3)
    tables = [(rope._cos_cached, rope._sin_cached)] * 2
    if scale_base is not None:
        tables[1] = (rope._cos_k_cached, rope._sin_k_cached)
    for source, actual, (cos, sin) in zip((q, k), outputs, tables):
        expected = apply_rotary_emb_torch(
            source.transpose(1, 2), cos[3:], sin[3:], interleaved=True
        ).transpose(1, 2)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, source, grad)[0],
            torch.autograd.grad(expected, source, grad)[0],
        )


def test_decode_reuses_rotary_tables_and_matches_full_rotation():
    from foreblocks.nn.embeddings.rope_alibi_helpers import apply_rope_qkv

    q = torch.randn(2, 3, 65, 12)
    k = torch.randn(2, 1, 65, 12)
    rope = RotaryEmbedding(8, interleaved=True)
    expected = apply_rope_qkv(q, k, RotaryEmbedding(8, interleaved=True))
    capacities = set()
    for t in range(65):
        actual = apply_rope_qkv(q[:, :, t:t+1], k[:, :, t:t+1], rope, t)
        for token, full in zip(actual, expected):
            torch.testing.assert_close(token, full[:, :, t:t+1])
        capacities.add(rope._seq_len_cached)
    assert len(capacities) <= 8


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_xpos_short_sequence_after_long_inference_matches_fresh_module(device):
    rotary = RotaryEmbedding(8, scale_base=64).to(device)
    with torch.inference_mode():
        rotary(torch.randn(2, 71, 3, 2, 8, device=device))
    qkv = torch.randn(2, 7, 3, 2, 8, device=device, requires_grad=True)
    output = rotary(qkv.clone())
    reference = RotaryEmbedding(8, scale_base=64).to(device)(qkv.clone())
    torch.testing.assert_close(output, reference)
    grad = torch.randn_like(output)
    torch.testing.assert_close(torch.autograd.grad(output, qkv, grad)[0],
                               torch.autograd.grad(reference, qkv, grad)[0])


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("mla", [False, True])
def test_xpos_incremental_decode_matches_full_attention(paged, mla):
    from foreblocks.nn.attention.config import AttentionConfig
    from foreblocks.nn.attention.multihead import MultiAttention

    torch.manual_seed(19)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=32, n_heads=2, dropout=0, pos_encoding_type="rope",
        use_mla=mla, use_paged_cache=paged, xpos_scale_base=32,
    )).eval()
    x = torch.randn(2, 13, 32)
    state = {}
    with torch.no_grad():
        full = model(x, is_causal=True)[0]
        parts = [model(chunk, layer_state=state, is_causal=True)[0]
                 for chunk in x.split([5, 4, 3, 1], dim=1)]
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)


def test_fixed_center_xpos_decode_amortizes_table_growth():
    rotary = RotaryEmbedding(16, scale_base=32)
    reference = RotaryEmbedding(16, scale_base=32)
    options = dict(device=torch.device("cpu"), dtype=torch.float64, xpos_center=2)
    reference._update_cos_sin_cache(69, **options)
    capacities = set()
    for length in range(5, 70):
        rotary._update_cos_sin_cache(length, **options)
        capacities.add(rotary._seq_len_cached)
        for name in ("_cos_cached", "_sin_cached", "_cos_k_cached", "_sin_k_cached"):
            torch.testing.assert_close(getattr(rotary, name)[:length], getattr(reference, name)[:length])
    assert len(capacities) <= 5


@pytest.mark.parametrize("head_dim", [1, 7])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_odd_width_transformer_attention_matches_cached_decode(head_dim, device):
    from foreblocks.nn.attention.multihead import MultiAttention
    from foreblocks.nn.transformer.config import TransformerConfig

    model = MultiAttention(TransformerConfig(
        d_model=2 * head_dim, n_heads=2, position="rope", dropout=0,
    ).attention_config()).to(device).eval()
    assert model.use_rotary == (head_dim > 1)
    if model.use_rotary:
        assert model.rotary_emb.dim == head_dim - 1
    x = torch.randn(2, 9, 2 * head_dim, device=device, requires_grad=True)
    full = model(x, is_causal=True)[0]
    full.sum().backward()
    assert x.grad.isfinite().all()
    state = {}
    with torch.no_grad():
        parts = [model(chunk, layer_state=state, is_causal=True)[0]
                 for chunk in x.detach().split([4, 3, 2], dim=1)]
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("width", [1, 7])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_standalone_rotary_factory_rotates_only_complete_pairs(width, device):
    from foreblocks.nn.embeddings.rope_alibi_helpers import create_rotary_embedding

    module = create_rotary_embedding(width).to(device)
    x = torch.randn(2, 5, 3, 2, width, device=device, requires_grad=True)
    actual = module(x.clone())
    expected = x.clone()
    if width > 1:
        expected[..., :-1] = RotaryEmbedding(width - 1).to(device)(x[..., :-1].contiguous())
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_rotary_separate_query_and_kv_backward_preserves_expanded_gradients(device):
    rope = RotaryEmbedding(8).to(device)
    q = torch.randn(2, 5, 3, 8, device=device, requires_grad=True)
    kv = torch.randn(2, 5, 2, 1, 8, device=device, requires_grad=True)
    out_q, out_kv = rope(q.clone(), kv.clone())
    one = q.new_ones(())
    gradients = torch.autograd.grad((out_q, out_kv), (q, kv),
                                    (one.expand_as(q), one.expand_as(kv)))
    assert one.item() == 1
    cos, sin = rope._cos_cached, rope._sin_cached
    rotated = torch.cat((cos + sin, cos - sin), dim=-1)[None, :, None]
    torch.testing.assert_close(gradients[0], rotated.expand_as(q))
    torch.testing.assert_close(gradients[1][:, :, 0], rotated.expand_as(kv[:, :, 0]))
    torch.testing.assert_close(gradients[1][:, :, 1], torch.ones_like(kv[:, :, 1]))


@pytest.mark.parametrize("layout", ["single", "single_inplace", "qkv", "kv"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_rotary_input_and_table_gradients_match_eager(layout, device):
    from foreblocks.nn.embeddings.rotary import (
        apply_rotary_emb_kv_,
        apply_rotary_emb_qkv_,
        apply_rotary_emb_torch,
    )

    count = 3 if layout == "qkv" else 2 if layout == "kv" else 1
    x = torch.randn(2, 4, count, 2, 8, device=device, requires_grad=True)
    cos, sin = [torch.randn(6, 3, device=device, requires_grad=True) for _ in range(2)]
    work = x.clone()
    if layout == "qkv":
        actual = apply_rotary_emb_qkv_(work, cos, sin, seqlen_offsets=2)
    elif layout == "kv":
        actual = apply_rotary_emb_kv_(work, cos, sin, seqlen_offsets=2)
    else:
        actual = apply_rotary_emb(work[:, :, 0], cos, sin, inplace=layout == "single_inplace",
                                  seqlen_offsets=2).unsqueeze(2)
    expected = torch.stack([
        apply_rotary_emb_torch(x[:, :, i], cos[2:], sin[2:])
        if i < max(1, count - 1) else x[:, :, i] for i in range(count)
    ], dim=2)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, cos, sin), grad),
                               torch.autograd.grad(expected, (x, cos, sin), grad))


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_trainable_rotary_tables_skip_out_of_range_rows(batched, device):
    x = torch.randn(2, 3, 2, 8, device=device, requires_grad=True)
    offsets = torch.tensor([-1, 2], device=device)
    shape = (2, 3, 4) if batched else (3, 4)
    c, s = [torch.randn(shape, device=device, requires_grad=True) for _ in range(2)]
    actual = apply_rotary_emb(x, c, s, seqlen_offsets=offsets)
    expected = x.clone()
    for row, (start, end, table_start) in enumerate([(1, 3, 0), (0, 1, 2)]):
        key = slice(table_start, table_start + end - start)
        a, b = x[row, start:end].chunk(2, dim=-1)
        cos, sin = [((z[row] if batched else z)[key]).unsqueeze(1) for z in (c, s)]
        expected[row, start:end] = torch.cat((a*cos - b*sin, a*sin + b*cos), -1)
    grad = torch.randn_like(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, c, s), grad),
                               torch.autograd.grad(expected, (x, c, s), grad))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("length", [0, 3])
def test_packed_outside_table_matches_per_example_gradients(device, length):
    x = torch.randn(5, 2, 7, device=device, requires_grad=True)
    tables = [torch.randn(3, length, 3, device=device, requires_grad=True) for _ in range(2)]
    offsets = torch.tensor([-1, 7, 2], device=device)
    boundaries = torch.tensor([0, 3, 3, 5], device=device)
    actual = apply_rotary_emb(x, *tables, seqlen_offsets=offsets, cu_seqlens=boundaries)
    expected = torch.cat([
        apply_rotary_emb(chunk.unsqueeze(0), *(t[i] for t in tables),
                         seqlen_offsets=offsets[i:i+1]).squeeze(0)
        for i, chunk in enumerate(x.split([3, 0, 2]))
    ])
    grad = torch.randn_like(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, *tables), grad),
                               torch.autograd.grad(expected, (x, *tables), grad))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("batched", [False, True])
def test_short_rotary_table_does_not_broadcast_or_modify_input(device, batched):
    x = torch.randn(2, 4, 3, 8, device=device)
    saved = x.clone()
    shape = (2, 1, 4) if batched else (1, 4)
    table = torch.randn(shape, device=device)
    with pytest.raises(ValueError, match="position range"):
        apply_rotary_emb(x, table, table, inplace=True)
    torch.testing.assert_close(x, saved, rtol=0, atol=0)
