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


@pytest.mark.parametrize("method", ["ntk", "yarn"])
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
            rope_scaling=method,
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
    assert table.shape[0] == 16 and model.rotary_emb._cos_cached is table
    torch.testing.assert_close(torch.cat([prefix, tail], 1), full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", ["linear", "gla", "pgdn"])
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
        16, base=3200, scaling_type="yarn", scaling_factor=4, original_context_length=96
    )
    ref._update_cos_sin_cache(12, device=output.device, dtype=output.dtype)
    torch.testing.assert_close(rope._cos_cached[:12], ref._cos_cached)
    torch.testing.assert_close(rope._sin_cached[:12], ref._sin_cached)
