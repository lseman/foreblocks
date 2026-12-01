"""Cached SDPA and registered causal backends retain eager semantics."""

from unittest.mock import patch

import pytest
import torch

from foreblocks.nn.attention.config import (
    AttentionConfig,
    AttentionShapeConfig,
    AttentionVariantConfig,
)
from foreblocks.nn.attention.execution.backends import (
    ATTENTION_BACKENDS,
    _flash_attention_runner,
)
from foreblocks.nn.attention.multihead import MultiAttention
from foreblocks.nn.attention.preparation.masking import (
    build_attention_mask,
    to_additive_mask,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("mask_kind", [None, "padding", "attention"])
def test_cached_sdpa_output_and_gradients(device, length, kv_heads, mask_kind):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(19)
    attention = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=64, n_heads=4, n_kv_heads=kv_heads, dropout=0
                ),
                variant=AttentionVariantConfig(backend="sdpa"),
            )
        )
        .to(device)
        .eval()
    )
    tensors = [
        torch.randn(2, h, t, 16, device=device)
        for h, t in [(4, length), (kv_heads, 9), (kv_heads, 9)]
    ]
    positions = torch.tensor([0, 4], device=device)
    mask = torch.zeros(length, 9, device=device, dtype=torch.bool)
    mask[:, -1] = True
    padding = torch.zeros(2, 9, device=device, dtype=torch.bool)
    padding[1, 0] = True
    kwargs = dict(
        attn_mask=mask if mask_kind == "attention" else None,
        key_padding_mask=padding if mask_kind == "padding" else None,
        is_causal=True,
        need_weights=False,
        q_start_pos=positions,
    )
    results = []
    for backend in ["sdpa", "eager"]:
        attention.attn_implementation = backend
        inputs = [x.clone().requires_grad_() for x in tensors]
        if backend == "sdpa":
            with patch.object(
                attention, "_repeat_kv", side_effect=AssertionError("eager fallback")
            ):
                out, _ = attention._compute_attention(*inputs, **kwargs)
        else:
            out, _ = attention._compute_attention(*inputs, **kwargs)
        results.append((out, torch.autograd.grad(out.square().sum(), inputs)))
    torch.testing.assert_close(results[0][0], results[1][0], atol=2e-5, rtol=2e-5)
    for actual, expected in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("kind", ["padding", "causal", "per_head"])
def test_additive_mask_retains_broadcast_storage(kind):
    q = torch.empty(2, 4, 8, 16)
    kwargs = {}
    if kind == "padding":
        kwargs["padding_mask"] = torch.zeros(2, 8, dtype=torch.bool)
        expected_shape = (2, 1, 1, 8)
    elif kind == "causal":
        kwargs["is_causal"] = True
        expected_shape = (1, 1, 8, 8)
    else:
        kwargs["attention_mask"] = torch.zeros(1, 4, 8, 8, dtype=torch.bool)
        expected_shape = (1, 4, 8, 8)
    blocked = build_attention_mask(query=q, key_length=8, **kwargs)
    additive = to_additive_mask(blocked, dtype=q.dtype)
    assert additive.shape == expected_shape
    torch.testing.assert_close(additive.expand_as(blocked).isneginf(), blocked)


def test_native_registered_causal_skips_dense_mask():
    attention = MultiAttention(
        AttentionConfig(
            shape=AttentionShapeConfig(d_model=64, n_heads=4, dropout=0),
            variant=AttentionVariantConfig(backend="flex_attention"),
        )
    ).eval()
    spec = ATTENTION_BACKENDS.get("flex_attention")
    from dataclasses import replace

    from torch.nn.functional import scaled_dot_product_attention

    def runner(q, k, v, *, attention_mask, causal, **kwargs):
        assert attention_mask is None
        assert causal
        return scaled_dot_product_attention(q, k, v, is_causal=causal)

    replacement = replace(
        spec,
        runner=runner,
        devices=("cpu",),
        available=True,
        mask_builder=lambda **kwargs: pytest.fail("dense mask allocated"),
    )
    q = torch.randn(2, 4, 8, 16)
    with patch.dict(ATTENTION_BACKENDS._specs, flex_attention=replacement):
        actual, _ = attention._compute_attention(q, q, q, None, None, True, False)
    expected = scaled_dot_product_attention(q, q, q, is_causal=True)
    torch.testing.assert_close(actual, expected)


def test_flash_rectangular_causality_uses_upper_left_alignment():
    q, k, v = [torch.randn(2, h, t, 16) for h, t in [(4, 3), (2, 8), (2, 8)]]
    actual = _flash_attention_runner(q, k, v, causal=True)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True
    )
    torch.testing.assert_close(actual, expected)


def test_auto_preserves_cached_dispatch_policy():
    attention = MultiAttention(
        AttentionConfig(
            shape=AttentionShapeConfig(d_model=64, n_heads=4, dropout=0),
            variant=AttentionVariantConfig(backend="auto"),
        )
    ).eval()
    q = torch.randn(2, 4, 1, 16)
    with patch(
        "foreblocks.nn.attention.execution.dispatch.F.scaled_dot_product_attention",
        side_effect=AssertionError("auto cached policy changed"),
    ):
        attention._compute_attention(
            q,
            q,
            q,
            None,
            None,
            True,
            False,
            q_start_pos=torch.zeros(2, dtype=torch.long),
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_eager_fp16_large_dot_products_preserve_relative_scores(device):
    torch.manual_seed(491)
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    attention = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(d_model=16, n_heads=1, dropout=0),
                variant=AttentionVariantConfig(backend="eager"),
            )
        )
        .to(device)
        .eval()
    )
    q = torch.full((1, 1, 1, 16), 80.0, device=device, dtype=torch.float16)
    k = q.expand(-1, -1, 2, -1).clone()
    k[:, :, 1, 0] += 0.0625
    v = torch.randn_like(k)
    results = []
    for dtype, amp in (
        (torch.float32, False),
        (torch.float16, True),
        (torch.float32, True),
    ):
        inputs = [t.to(dtype).requires_grad_() for t in (q, k, v)]
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            out, weights = attention._compute_attention(
                *inputs,
                attn_mask=None,
                key_padding_mask=None,
                is_causal=False,
                need_weights=True,
                q_start_pos=None,
            )
        assert weights.dtype == (torch.float16 if amp else dtype)
        results.append((out, weights, *torch.autograd.grad(out.sum(), inputs)))
    for result in results[1:]:
        for ref, actual in zip(results[0], result):
            torch.testing.assert_close(actual.float(), ref, atol=0.03, rtol=0.02)


@pytest.mark.parametrize("feature", ["alibi", "multiscale", "both"])
def test_cached_positional_scores_match_full_attention_rows(feature):
    from foreblocks.nn.attention.config import (
        AttentionFeatureConfig,
        AttentionPositionConfig,
        PositionEncoding,
    )

    module = MultiAttention(
        AttentionConfig(
            shape=AttentionShapeConfig(d_model=16, n_heads=2, dropout=0),
            position=AttentionPositionConfig(
                encoding=PositionEncoding.ALIBI
                if feature != "multiscale"
                else PositionEncoding.ROPE
            ),
            features=AttentionFeatureConfig(
                multiscale_mask=feature != "alibi", multiscale_topk=2
            ),
        )
    ).eval()
    q, k, v = (torch.randn(2, 2, 17, 8) for _ in range(3))
    offsets = torch.tensor([4, 14])
    idx = offsets[:, None, None, None] + torch.arange(2)[None, None, :, None]

    def run(query, offset):
        return module._compute_attention(
            query,
            k,
            v,
            attn_mask=None,
            key_padding_mask=None,
            is_causal=True,
            need_weights=True,
            q_start_pos=offset,
        )

    full = run(q, None)
    cached = run(q.gather(2, idx.expand(-1, 2, -1, 8)), offsets)
    for actual, expected in zip(cached, full):
        torch.testing.assert_close(actual, expected.gather(2, idx.expand_as(actual)))


def test_registered_backend_preserves_score_softcap():
    from dataclasses import replace

    from foreblocks.nn.attention.config import AttentionFeatureConfig

    module = MultiAttention(
        AttentionConfig(
            shape=AttentionShapeConfig(d_model=16, n_heads=2, dropout=0),
            features=AttentionFeatureConfig(logit_softcap=0.2),
        )
    ).eval()
    q, k, v = (torch.randn(1, 2, 6, 8) for _ in range(3))

    def run():
        return module._compute_attention(
            q,
            k,
            v,
            attn_mask=None,
            key_padding_mask=None,
            is_causal=True,
            need_weights=False,
        )[0]

    expected = run()
    spec = replace(
        ATTENTION_BACKENDS.get("flex_attention"), devices=("cpu",), available=True
    )
    module.attn_implementation = "flex_attention"
    with patch.dict(ATTENTION_BACKENDS._specs, flex_attention=spec):
        torch.testing.assert_close(run(), expected)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cached", [False, True])
def test_explicit_sdpa_alibi_with_padding_and_grouped_heads(device, cached):
    from foreblocks.nn.attention.config import AttentionPositionConfig, PositionEncoding

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(221)
    module = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=64, n_heads=4, n_kv_heads=2, dropout=0
                ),
                position=AttentionPositionConfig(encoding=PositionEncoding.ALIBI),
                variant=AttentionVariantConfig(backend="sdpa"),
            )
        )
        .to(device)
        .eval()
    )
    q, k, v = [
        torch.randn(2, h, n, 16, device=device, requires_grad=True)
        for h, n in [(4, 3), (2, 9), (2, 9)]
    ]
    padding = torch.zeros(2, 9, device=device, dtype=torch.bool)
    padding[0] = True
    padding[1, 1] = True
    kwargs = dict(
        attn_mask=None,
        key_padding_mask=padding,
        is_causal=True,
        need_weights=False,
        q_start_pos=torch.tensor([3, 5], device=device) if cached else None,
    )
    with patch.object(
        module, "_repeat_kv", side_effect=AssertionError("eager fallback")
    ):
        actual = module._compute_attention(q, k, v, **kwargs)[0]
    module.attn_implementation = "eager"
    expected = module._compute_attention(q, k, v, **kwargs)[0]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, (q, k, v), grad),
        torch.autograd.grad(expected, (q, k, v), grad),
    ):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cached_alibi_low_precision_distant_visible_keys(dtype):
    from foreblocks.nn.attention.config import AttentionPositionConfig, PositionEncoding

    module = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(d_model=16, n_heads=1, dropout=0),
                position=AttentionPositionConfig(encoding=PositionEncoding.ALIBI),
                variant=AttentionVariantConfig(backend="sdpa"),
            )
        )
        .to(dtype=dtype)
        .eval()
    )
    q = torch.zeros(1, 1, 1, 16, dtype=dtype)
    k = q.expand(-1, -1, 64, -1).contiguous()
    v = (
        torch.linspace(-1, 1, 64, dtype=dtype)[None, None, :, None]
        .expand_as(k)
        .contiguous()
    )
    offset = torch.tensor([1000000])
    actual = module._compute_attention(q, k, v, None, None, True, False, offset)[0]
    module.attn_implementation = "eager"
    expected = module.float()._compute_attention(
        q.float(), k.float(), v.float(), None, None, True, False, offset
    )[0]
    torch.testing.assert_close(actual.float(), expected, atol=0.001, rtol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "dim,kv_heads,length", [(32, 4, 137), (64, 2, 2049), (128, 1, 8192)]
)
@pytest.mark.parametrize("alibi", [True, False])
def test_causal_decode_tiles_match_eager(dtype, dim, kv_heads, length, alibi):
    from foreblocks.kernels.attention.causal_decode import HAS_TRITON
    from foreblocks.nn.attention.config import AttentionPositionConfig, PositionEncoding

    if not HAS_TRITON:
        pytest.skip("requires Triton")
    torch.manual_seed(91)
    module = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=4 * dim, n_heads=4, n_kv_heads=kv_heads, dropout=0
                ),
                position=AttentionPositionConfig(
                    encoding=PositionEncoding.ALIBI if alibi else PositionEncoding.ROPE
                ),
            )
        )
        .cuda()
        .to(dtype)
        .eval()
    )
    q = torch.randn(3, 4, 1, dim, device="cuda", dtype=dtype)
    k, v = [
        torch.randn(3, length, kv_heads, dim, device="cuda", dtype=dtype).transpose(
            1, 2
        )
        for _ in range(2)
    ]
    offsets = torch.tensor([length - 1, 1, length // 2], device="cuda")
    padding = torch.ones(length, 3, device="cuda", dtype=torch.bool).T
    padding[0, ::3] = False
    padding[2, :19] = False
    with torch.inference_mode():
        with patch.object(
            module,
            "_repeat_kv",
            side_effect=AssertionError("unexpected eager fallback"),
        ):
            actual = module._compute_attention(
                q, k, v, None, padding, True, False, offsets
            )[0]
        module.attn_implementation = "eager"
        expected = module.float()._compute_attention(
            q.float(), k.float(), v.float(), None, padding, True, False, offsets
        )[0]
    torch.testing.assert_close(actual, expected.to(dtype), atol=0.002, rtol=0.005)
    assert actual[1].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("alibi", [False, True])
def test_static_cache_decode_end_to_end(alibi):
    from foreblocks.kernels.attention.causal_decode import HAS_TRITON, causal_decode
    from foreblocks.nn.attention.cache.kv import StaticKVCache
    from foreblocks.nn.attention.config import (
        AttentionCacheConfig,
        AttentionPositionConfig,
        PositionEncoding,
    )

    if not HAS_TRITON:
        pytest.skip("requires Triton")
    torch.manual_seed(77)
    model = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=128, n_heads=4, n_kv_heads=2, dropout=0
                ),
                cache=AttentionCacheConfig(use_mla=False),
                position=AttentionPositionConfig(
                    encoding=PositionEncoding.ALIBI if alibi else PositionEncoding.ROPE
                ),
            )
        )
        .cuda()
        .half()
        .eval()
    )
    x = torch.randn(2, 129, 128, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        model.attn_implementation = "eager"
        full = model(x, is_causal=True)[0]
        model.attn_implementation = "auto"
        state = {
            "static_cache": StaticKVCache(2, 2, 256, 32, device="cuda", dtype=x.dtype)
        }
        prefill = model(x[:, :128], is_causal=True, layer_state=state)[0]
        torch.testing.assert_close(prefill, full[:, :128], rtol=0.005, atol=0.002)
        with patch(
            "foreblocks.nn.attention.execution.dispatch.causal_decode",
            wraps=causal_decode,
        ) as kernel:
            last = model(x[:, 128:], is_causal=True, layer_state=state)[0]
            kernel.assert_called_once()
    torch.testing.assert_close(last, full[:, 128:], rtol=0.005, atol=0.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_split_decode_merges_tile_masses_at_large_logits():
    from foreblocks.kernels.attention.causal_decode import HAS_TRITON, causal_decode

    if not HAS_TRITON:
        pytest.skip("requires Triton")
    # All logits are identical. One tile has one visible key and the other has
    # 64. Adding log(tile_mass) to the common logit would lose that distinction.
    q = torch.full((1, 1, 1, 32), 4096.0, device="cuda", dtype=torch.float16)
    k = q.expand(1, 1, 128, 32)
    v = torch.zeros_like(k)
    v[:, :, 64:] = 1
    padding = torch.zeros(1, 128, device="cuda", dtype=torch.bool)
    padding[:, 1:64] = True
    out = causal_decode(q, k, v, torch.tensor([127], device="cuda"), None, padding, 1.0)
    torch.testing.assert_close(out, torch.full_like(out, 64 / 65), rtol=0, atol=0)


@pytest.mark.parametrize("full", [False, True])
def test_static_cache_chunk_masks_keep_past_visible_and_block_current_keys(full):
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    torch.manual_seed(18)
    model = MultiAttention(
        AttentionConfig(shape=AttentionShapeConfig(d_model=32, n_heads=2, dropout=0))
    ).eval()
    x = torch.randn(2, 7, 32)
    pair = torch.zeros(2, 1, 7, 7, dtype=torch.bool)
    pair[0, 0, 5:, 4] = True
    pad = torch.zeros(2, 7, dtype=torch.bool)
    pad[1, 5] = True
    with torch.no_grad():
        expected = model(x, attn_mask=pair, key_padding_mask=pad, is_causal=True)[0]
        state = {
            "static_cache": StaticKVCache(2, 2, 11, 16, device="cpu", dtype=x.dtype)
        }
        model(x[:, :4], layer_state=state, is_causal=True)
        if full:
            m = torch.nn.functional.pad(pair[:, :, 4:], (0, 4))
            p = torch.nn.functional.pad(pad, (0, 4))
        else:
            m = pair[:, :, 4:, 4:]
            p = pad[:, 4:]
        actual = model(
            x[:, 4:], attn_mask=m, key_padding_mask=p, is_causal=True, layer_state=state
        )[0]
    torch.testing.assert_close(actual, expected[:, 4:], atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_attention_softmax_handles_blocked_and_nonfinite_rows(dtype, monkeypatch):
    from foreblocks.kernels.attention import softmax

    if not softmax.HAS_TRITON:
        pytest.skip("requires Triton")
    scores = torch.randn(8, 127, device="cuda", dtype=dtype)
    scores[0] = -torch.inf
    scores[1, 0] = torch.nan
    scores[2, 1] = torch.inf
    scores[3, ::2] = -torch.inf
    scores[4] = -torch.inf
    scores[4, -1] = torch.nan
    with torch.inference_mode():
        actual = softmax.attention_softmax(scores, dtype)
        monkeypatch.setattr(softmax, "HAS_TRITON", False)
        expected = softmax.attention_softmax(scores, dtype)
    torch.testing.assert_close(actual, expected, equal_nan=True)
    assert torch.count_nonzero(actual[0]) == 0
