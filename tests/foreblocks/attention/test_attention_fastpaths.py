"""Cached SDPA and registered causal backends retain eager semantics."""

from contextlib import nullcontext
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


def test_masked_flash_fallback_keeps_broadcast_storage(monkeypatch):
    from foreblocks.nn.attention.execution.backends import _flash_attention_runner

    torch.manual_seed(7)
    q = torch.randn(2, 4, 13, 8, requires_grad=True)
    kv = torch.randn(2, 2, 17, 8, requires_grad=True)
    padding = torch.rand(2, 1, 1, 17) > 0.5
    blocked = padding.expand(2, 4, 13, 17)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    expected = sdpa(q, kv, kv, attn_mask=~blocked, enable_gqa=True)

    def check_mask(*args, attn_mask, **kwargs):
        assert attn_mask.shape == (2, 1, 1, 17)
        return sdpa(*args, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", check_mask)
    actual = _flash_attention_runner(q, kv, kv, attention_mask=blocked)
    torch.testing.assert_close(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), (q, kv)),
        torch.autograd.grad(expected.sum(), (q, kv)),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("latent", [False, True])
def test_paused_dynamic_cache_matches_independent_rows_and_gradients(device, latent):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(52)
    model = (
        MultiAttention(
            AttentionConfig.from_legacy_kwargs(
                d_model=16,
                n_heads=4,
                n_kv_heads=2,
                dropout=0,
                use_mla=latent,
                use_paged_cache=False,
                pos_encoding_type="rope",
                attn_implementation="sdpa",
            )
        )
        .to(device)
        .eval()
    )
    x = torch.randn(2, 6, 16, device=device, requires_grad=True)
    state = {}
    model(x[:, :2], is_causal=True, layer_state=state)
    state["cache_update_mask"] = torch.tensor([True, False], device=device)
    model(x[:, 2:4], is_causal=True, layer_state=state)
    del state["cache_update_mask"]
    actual = model(x[:, 4:], is_causal=True, layer_state=state)[0]
    reference = torch.cat(
        [model(seq, is_causal=True)[0][:, -2:] for seq in (x[:1], x[1:, [0, 1, 4, 5]])]
    )
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-4)
    upstream = torch.randn_like(actual)
    grad = torch.autograd.grad(actual, x, upstream)[0]
    expected_grad = torch.autograd.grad(reference, x, upstream)[0]
    torch.testing.assert_close(grad, expected_grad, atol=1e-5, rtol=1e-4)
    assert state["dynamic_lengths"].tolist() == [6, 4]


def test_softpick_kernel_failure_appends_once(monkeypatch):
    model = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            attention_type="softpick", d_model=16, n_heads=4, dropout=0,
            use_mla=False, use_paged_cache=False,
        )
    ).eval()
    monkeypatch.setitem(model.backends, "softpick", True)

    def fail_kernel(*args, **kwargs):
        raise RuntimeError("kernel failure")

    monkeypatch.setattr(
        "foreblocks.integrations.softpick.load_parallel_softpick_attention",
        lambda: fail_kernel,
    )
    x = torch.randn(2, 5, 16)
    state, reference = {}, {}
    for chunk in (x[:, :3], x[:, 3:]):
        with (nullcontext() if state else pytest.warns(UserWarning, match="kernel failure")):
            actual = model(chunk, layer_state=state, is_causal=True)[0]
        expected = model._fallback_standard.forward(
            chunk, chunk, chunk, None, None, True, False, layer_state=reference,
        )[0]
        torch.testing.assert_close(actual, expected)
        for key in ("k", "v"):
            torch.testing.assert_close(state[key], reference[key])


@pytest.mark.parametrize("packed", [False, True])
def test_softpick_kernel_receives_grouped_heads_in_declared_layout(monkeypatch, packed):
    model = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            attention_type="softpick", d_model=16, n_heads=4, n_kv_heads=2,
            dropout=0, use_mla=False, use_paged_cache=False,
        )
    ).eval()
    monkeypatch.setitem(model.backends, "softpick", True)
    x = torch.randn(2, 3, 16)
    q, k, v, _ = model._prepare_qkv_attention(x, x, x, None)
    offsets = torch.tensor([0, 3, 6]) if packed else None
    calls = []

    def kernel(q_arg, k_arg, v_arg, *, scale, head_first, cu_seqlens=None):
        calls.append(head_first)
        assert cu_seqlens is offsets
        for arg, expected in zip((q_arg, k_arg, v_arg), (q, k, v)):
            if packed:
                expected = expected.transpose(1, 2).reshape(1, 6, expected.size(1), 4)
            torch.testing.assert_close(arg, expected)
        return q_arg

    monkeypatch.setattr(
        "foreblocks.integrations.softpick.load_parallel_softpick_attention",
        lambda: kernel,
    )
    actual = model(x, is_causal=True, cu_seqlens=offsets)[0]
    assert calls == [not packed]
    torch.testing.assert_close(actual, model._finalize_projected_output(q, 2, 3, query=x))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("variant", ["standard", "softpick"])
@pytest.mark.parametrize("cross_rows", [False, True])
def test_packed_attention_matches_independent_segments(device, variant, cross_rows, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type=variant, d_model=16, n_heads=4, n_kv_heads=2,
        dropout=0, use_mla=False, use_paged_cache=False,
    )).to(device).eval()
    monkeypatch.setitem(model.backends, "softpick", False)
    x = torch.randn(2, 4, 16, device=device, requires_grad=True)
    flat = x.reshape(1, 8, 16)
    offsets = [0, 2, 5, 8] if cross_rows else [0, 2, 4, 5, 8]
    with (pytest.warns(UserWarning, match="SoftPick unavailable") if variant == "softpick" else nullcontext()):
        out, weights, _ = model(
            x, is_causal=True, cu_seqlens=torch.tensor(offsets, device=device),
            need_weights=True,
        )
    expected = torch.cat([
        model._fallback_standard.forward(
            flat[:, a:b], flat[:, a:b], flat[:, a:b], None, None, True, True,
        )[0] for a, b in zip(offsets, offsets[1:])
    ], dim=1).reshape_as(x)
    torch.testing.assert_close(out, expected)
    upstream = torch.randn_like(out)
    torch.testing.assert_close(
        torch.autograd.grad(out, x, upstream)[0],
        torch.autograd.grad(expected, x, upstream)[0],
    )
    assert weights.shape[-1] == (8 if cross_rows else 4)


def test_softpick_kernel_failure_keeps_packed_sequences_isolated(monkeypatch):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="softpick", d_model=16, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False,
    )).eval()
    monkeypatch.setitem(model.backends, "softpick", True)

    def fail_kernel(*args, **kwargs):
        raise RuntimeError("packed kernel failure")

    monkeypatch.setattr("foreblocks.integrations.softpick.load_parallel_softpick_attention",
                        lambda: fail_kernel)
    x = torch.randn(1, 6, 16, requires_grad=True)
    with pytest.warns(UserWarning, match="packed kernel failure"):
        output = model(x, is_causal=True, cu_seqlens=torch.tensor([0, 3, 6]))[0]
    later = x[:, 3:]
    reference = model._fallback_standard.forward(later, later, later, None, None, True, False)[0]
    torch.testing.assert_close(output[:, 3:], reference)
    gradient = torch.autograd.grad(output[:, 3:].sum(), x)[0]
    assert torch.count_nonzero(gradient[:, :3]) == 0


@pytest.mark.parametrize("offsets", [[0, 4, 8], [0, 8], [0, 2, 4, 6, 8]])
def test_complete_packed_rows_skip_segment_mask(offsets):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=16, n_heads=4, dropout=0, use_mla=False,
        use_paged_cache=False, attn_implementation="sdpa",
    )).eval()
    x = torch.randn(2, 4, 16, requires_grad=True)
    reference_input = x.reshape(len(offsets) - 1, -1, 16)
    padding = torch.tensor([[False, True, False, False], [False, False, False, True]])
    expected = model(reference_input, is_causal=True,
                     key_padding_mask=padding.reshape(reference_input.shape[:2]))[0].reshape_as(x)
    with patch("torch.bucketize", side_effect=AssertionError("redundant packed mask")):
        actual = model(x, is_causal=True, cu_seqlens=torch.tensor(offsets), key_padding_mask=padding)[0]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0])


@pytest.mark.parametrize("causal", [True, False])
def test_native_varlen_cuda_matches_segment_outputs_and_gradients(causal):
    if not torch.cuda.is_available() or not torch.backends.cuda.is_flash_attention_available():
        pytest.skip("requires CUDA FlashAttention")
    pytest.importorskip("torch.nn.attention.varlen")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires Ampere or newer")
    torch.manual_seed(23)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=64, n_heads=4, n_kv_heads=2, dropout=0, use_mla=False,
        use_paged_cache=False, attn_implementation="sdpa",
    )).cuda().half().train()
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    offsets = torch.tensor([0, 3, 3, 12, 16], dtype=torch.int32, device="cuda")
    with patch("torch.bucketize", side_effect=AssertionError("dense packed fallback")):
        actual = model(x, is_causal=causal, cu_seqlens=offsets)[0]
    flat = x.reshape(1, 16, 64)
    expected = torch.cat([model(flat[:, a:b], is_causal=causal)[0]
                          for a, b in [(0, 3), (3, 12), (12, 16)]], dim=1).reshape_as(x)
    torch.testing.assert_close(actual, expected, rtol=0.004, atol=0.001)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0],
                               rtol=0.006, atol=0.002)


@pytest.mark.parametrize("segments", [256, 257, 1024])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_packed_layout_validates_both_sides_of_host_cutoff(segments, device):
    from foreblocks.nn.attention.preparation.masking import packed_layout

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Include empty segments and use a noncontiguous offsets view.
    storage = torch.zeros(2 * (segments + 1), device=device, dtype=torch.int32)
    offsets = storage[::2]
    offsets[-3:] = torch.tensor([2, 4, 8], device=device)
    assert packed_layout(offsets, 2, 4) == (4, True)
    offsets[-2] = 5
    assert packed_layout(offsets, 2, 4) == (3, False)
    offsets[-3] = 6
    with pytest.raises(ValueError, match="nondecreasing"):
        packed_layout(offsets, 2, 4)


@pytest.mark.parametrize("variant", ["sliding_window", "dilated_sliding_window", "dilated_window", "nsa", "prob_sparse", "moba", "sype", "softpick"])
def test_sparse_attention_query_head_gate_receives_query(variant):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type=variant, d_model=16, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False, use_gated_attention=True,
        gated_attn_mode="query_head",
    )).eval()
    x = torch.randn(2, 12, 16)
    out = model(x, is_causal=True)[0]
    weight_grad, = torch.autograd.grad(out.sum(), model.gate_proj.weight)
    assert out.shape == x.shape
    assert torch.isfinite(weight_grad).all() and weight_grad.abs().sum() > 0


@pytest.mark.parametrize("variant", ["sliding_window", "dilated_sliding_window", "nsa", "prob_sparse"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("need_weights", [False, True])
def test_sparse_attention_resumed_row_excludes_unused_keys(variant, device, need_weights):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(63)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type=variant, d_model=16, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False, window_size=16,
    )).to(device).eval()
    x = torch.randn(2, 5, 16, device=device, requires_grad=True)
    state = {}
    model(x[:, :2], layer_state=state)
    state["cache_update_mask"] = torch.tensor([True, False], device=device)
    model(x[:, 2:4], layer_state=state)
    del state["cache_update_mask"]
    actual = model(x[:, 4:], layer_state=state, need_weights=need_weights)[0][1:]
    expected = model(x[1:, [0, 1, 4]], need_weights=need_weights)[0][:, -1:]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0])


def test_causal_nsa_preserves_prefix_with_grouped_heads_and_partial_blocks():
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="nsa", d_model=16, n_heads=4, n_kv_heads=2, nsa_block_size=4,
        dropout=0, use_mla=False, use_paged_cache=False,
    )).eval()
    x = torch.randn(2, 10, 16, requires_grad=True)
    full = model(x, is_causal=True)[0]
    prefix = model(x[:, :6], is_causal=True)[0]
    torch.testing.assert_close(full[:, :6], prefix)
    grad = torch.autograd.grad(full[:, :6].sum(), x)[0]
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[:, 6:]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("topk", [1, 2, 16])
def test_moba_resumed_rows_route_by_absolute_position(device, topk):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(68)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="moba", d_model=32, n_heads=4, n_kv_heads=2,
        dropout=0, use_mla=False, use_paged_cache=False, moba_block_size=3, moba_topk=topk,
    )).to(device).eval()
    x = torch.randn(2, 13, 32, device=device, requires_grad=True)
    state = {}
    model(x[:, :7], layer_state=state, is_causal=True, need_weights=True)
    state["cache_update_mask"] = torch.tensor([True, False], device=device)
    model(x[:, 7:10], layer_state=state, is_causal=True, need_weights=True)
    del state["cache_update_mask"]
    actual, weights, _ = model(x[:, 10:], layer_state=state, is_causal=True, need_weights=True)
    expected = []
    for i, seq in enumerate([x[:1], x[1:, [0, 1, 2, 3, 4, 5, 6, 10, 11, 12]]]):
        out, ref_weights, _ = model(seq, is_causal=True, need_weights=True)
        expected.append(out[:, -3:])
        torch.testing.assert_close(weights[i, :, :, :seq.size(1)], ref_weights[0, :, -3:])
        assert not weights[i, :, :, seq.size(1):].any()
        if topk == 1:
            last_block = (seq.size(1) - 1) // 3 * 3
            assert not weights[i, :, -1, :last_block].any()
    expected = torch.cat(expected)
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(expected, x, upstream)[0])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_long_probsparse_prefix_and_cached_decode_match(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="prob_sparse", d_model=32, n_heads=4, n_kv_heads=2, dropout=0,
        use_mla=False, use_paged_cache=False,
    )).to(device).eval()
    x = torch.randn(2, 128, 32, device=device, requires_grad=True)
    full = model(x, is_causal=True)[0]
    state = {}
    prefix = model(x[:, :99], layer_state=state, is_causal=True)[0]
    resumed = model(x[:, 99:], layer_state=state, is_causal=True)[0]
    torch.testing.assert_close(torch.cat((prefix, resumed), 1), full, atol=2e-6, rtol=1e-5)
    grad = torch.autograd.grad(full[:, :99].sum(), x)[0]
    assert torch.count_nonzero(grad[:, 99:]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_long_probsparse_padding_and_returned_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="prob_sparse", d_model=32, n_heads=4, n_kv_heads=2,
        dropout=0, use_mla=False, use_paged_cache=False,
    )).to(device).eval()
    x = torch.randn(2, 128, 32, device=device, requires_grad=True)
    pad = torch.zeros(2, 128, dtype=torch.bool, device=device)
    pad[0, ::3] = True
    pad[1] = True
    output, weights, _ = model(x, key_padding_mask=pad, need_weights=True)
    _, _, v, _ = model._prepare_qkv_attention(x, x, x, None)
    expected = model._finalize_projected_output(weights @ model._repeat_kv(v), 2, 128, query=x)
    torch.testing.assert_close(output, expected, atol=2e-6, rtol=1e-5)
    assert torch.count_nonzero(weights.masked_select(pad[:, None, None])) == 0
    assert torch.isfinite(torch.autograd.grad(output.sum(), x)[0]).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("variant", ["standard", "sliding_window", "dilated_sliding_window"])
def test_paged_resume_excludes_unpopulated_keys(device, latent, variant):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(123)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type=variant, d_model=16, n_heads=4, dropout=0, use_mla=latent,
        use_paged_cache=True, window_size=16,
    )).to(device).eval()
    x = torch.randn(2, 5, 16, device=device)
    state = {}
    with torch.no_grad():
        model(x[:, :2], layer_state=state)
        state["cache_update_mask"] = torch.tensor([True, False], device=device)
        model(x[:, 2:4], layer_state=state)
        del state["cache_update_mask"]
        actual, weights, _ = model(x[:, 4:], layer_state=state, need_weights=True)
        ref = model(x[1:, [0, 1, 4]], need_weights=True)[0][:, -1:]
    torch.testing.assert_close(actual[1:], ref)
    assert torch.count_nonzero(weights[1, :, :, 3:]) == 0


@pytest.mark.parametrize("need_weights", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_paged_causal_chunk_masks_preserve_history(device, need_weights):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=32, n_heads=4, n_kv_heads=2, dropout=0, use_mla=False, use_paged_cache=True,
    )).to(device).eval()
    x = torch.randn(2, 7, 32, device=device)
    chunk_mask = torch.eye(2, device=device, dtype=torch.bool)
    padding = torch.tensor([[False, True], [False, False]], device=device)
    with torch.no_grad():
        state = {}
        model(x[:, :5], layer_state=state, is_causal=True)
        actual = model(x[:, 5:], layer_state=state, is_causal=True,
                       attn_mask=chunk_mask, key_padding_mask=padding, need_weights=need_weights)[0]
        mask = torch.zeros(7, 7, device=device, dtype=torch.bool)
        mask[5:, 5:] = chunk_mask
        expected = model(x, is_causal=True, attn_mask=mask,
                         key_padding_mask=torch.nn.functional.pad(padding, (5, 0)),
                         need_weights=need_weights)[0]
    torch.testing.assert_close(actual, expected[:, 5:], atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("need_weights", [False, True])
@pytest.mark.parametrize("mask_name", ["attn_mask", "key_padding_mask"])
@pytest.mark.parametrize("latent", [False, True])
def test_rejected_paged_masks_preserve_history_on_retry(need_weights, mask_name, latent):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=16, n_heads=4, dropout=0, use_mla=latent, use_paged_cache=True,
    )).eval()
    x = torch.randn(2, 5, 16)
    state, clean = {}, {}
    with torch.no_grad():
        for history in (state, clean):
            model(x[:, :3], layer_state=history, is_causal=True)
        cache = state["paged_cache"]
        pages = [list(row) for row in cache.block_table]
        mask = torch.ones(3, 5, dtype=torch.bool)
        with pytest.raises(ValueError):
            model(x[:, 3:], layer_state=state, is_causal=True, need_weights=need_weights,
                  **{mask_name: mask})
        assert cache.seq_len.tolist() == cache.logical_seq_len.tolist() == [3, 3]
        assert cache.block_table == pages
        actual = model(x[:, 3:], layer_state=state, is_causal=True, need_weights=need_weights)
        expected = model(x[:, 3:], layer_state=clean, is_causal=True, need_weights=need_weights)
        torch.testing.assert_close(actual[0], expected[0])
        if need_weights:
            torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("variant", ["sliding_window", "dilated_sliding_window", "nsa", "moba", "prob_sparse"])
def test_sparse_rejected_mask_retry_matches_clean_decode(paged, variant):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type=variant, d_model=16, n_heads=4, dropout=0, use_mla=False,
        use_paged_cache=paged,
    )).eval()
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        state, reference = {}, {}
        for history in (state, reference):
            model(x[:, :4], layer_state=history, is_causal=True)
        for mask in (torch.zeros(3, 6), torch.zeros(2, 7)):
            with pytest.raises(ValueError):
                model(x[:, 4:], layer_state=state, is_causal=True, key_padding_mask=mask)
        local = torch.tensor([[True, False], [False, True]])
        actual = model(x[:, 4:], layer_state=state, is_causal=True, key_padding_mask=local)[0]
        expected = model(x[:, 4:], layer_state=reference, is_causal=True,
                         key_padding_mask=torch.nn.functional.pad(local, (4, 0)))[0]
        torch.testing.assert_close(actual, expected)
        if paged:
            assert state["paged_cache"].seq_len.tolist() == [6, 6]
        else:
            assert state["k"].size(-2) == 6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("encoding", ["rope", "alibi"])
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
@pytest.mark.parametrize("variant", [
    "standard", "sliding_window", "dilated_sliding_window", "nsa", "moba", "prob_sparse",
])
def test_noncontiguous_static_overwrites_match_separate_queries(device, encoding, backend, variant):
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=16, n_heads=4, dropout=0, use_mla=False, use_paged_cache=False,
        pos_encoding_type=encoding, attn_implementation=backend, attention_type=variant,
        window_size=2, nsa_block_size=2, moba_block_size=2, moba_topk=2,
    )).to(device).eval()
    x = torch.randn(2, 7, 16, device=device)
    positions = torch.tensor([[1, 4], [0, 3]], device=device)
    with torch.no_grad():
        batch, serial = [
            {"static_cache": StaticKVCache(2, 4, 8, 4, device=device, dtype=x.dtype)}
            for _ in range(2)
        ]
        for state in (batch, serial):
            model(x[:, :5], is_causal=True, layer_state=state)
        batch["cache_position"] = positions
        actual = model(x[:, 5:], is_causal=True, layer_state=batch)[0]
        reference = []
        for i in range(2):
            serial["cache_position"] = positions[:, i:i+1]
            reference.append(model(x[:, 5+i:6+i], is_causal=True, layer_state=serial)[0])
    torch.testing.assert_close(actual, torch.cat(reference, 1), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(batch["static_cache"].keys, serial["static_cache"].keys)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_static_cache_holes_remain_invisible_after_restore_and_beam_selection(device):
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=16, n_heads=4, dropout=0, use_mla=False, use_paged_cache=False,
    )).to(device).eval()
    cache = StaticKVCache(2, 4, 8, 4, device=device, dtype=torch.float32)
    positions = torch.tensor([[0, 4], [1, 3]], device=device)
    x = torch.randn(2, 2, 16, device=device)
    with torch.no_grad():
        _, weights, _ = model(x, layer_state={"static_cache": cache, "cache_position": positions},
                              is_causal=True, need_weights=True)
        expected = torch.zeros_like(cache.occupied).scatter_(1, positions, True)
        torch.testing.assert_close(cache.occupied, expected)
        assert not weights.masked_select(~expected[:, None, None]).any()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        snapshot = cache.state_dict()
        beams = torch.tensor([1, 0, 1], device=device)
        restored = StaticKVCache.from_state_dict(snapshot, device=device).reorder_cache(beams)
        torch.testing.assert_close(restored.occupied, expected[beams])
        restored.truncate_rows(torch.tensor([2, 3, 4], device=device))
        restored.crop(3)
        assert not restored.occupied[:, 3:].any()
        restored.reset()
        assert not restored.occupied.any()
        legacy = {key: val for key, val in snapshot.items() if key != "occupied"}
        legacy_cache = StaticKVCache.from_state_dict(legacy, device=device)
        torch.testing.assert_close(legacy_cache.occupied, torch.arange(8, device=device) < cache.lengths[:, None])
