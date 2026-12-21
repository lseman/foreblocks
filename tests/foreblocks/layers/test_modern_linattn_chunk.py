"""Regression tests for the ModernLinearAttention chunk-parallel backends.

Each backend's chunk-parallel mode must match its exact sequential recurrent
mode (same weights). This pins the property that previously regressed:
  - DeltaNet chunk path used the wrong intra-chunk term + left-padding (fixed).
  - GLA was already correct; this guards against future drift.

Run in float64 for a tight (1e-9) tolerance. CPU-only is fine.
"""
import io
import unittest

import torch

from foreblocks.nn.embeddings.rotary import apply_rotary_emb
from foreblocks.nn.attention.algorithms.linear import (
    DeltaNetBackend,
    GatedDeltaNetBackend,
    GLABackend,
    KimiAttentionBackend,
    ModernLinearAttention,
    RDABackend,
)


def _assert_backend_rope_matches_reference(backend, Lq=7, Lk=5):
    torch.manual_seed(123)
    backend = backend.double().eval()
    q = torch.randn(2, backend.n_heads, Lq, backend.d_head, dtype=torch.float64)
    k = torch.randn(2, backend.n_heads, Lk, backend.d_head, dtype=torch.float64)

    with torch.no_grad():
        q_rot, k_rot = backend._apply_rope(q, k)
        rotary = backend._rotary_emb
        q_ref = apply_rotary_emb(
            q.transpose(1, 2),
            rotary._cos_cached[:Lq],
            rotary._sin_cached[:Lq],
        ).transpose(1, 2)
        k_ref = apply_rotary_emb(
            k.transpose(1, 2),
            rotary._cos_cached[:Lk],
            rotary._sin_cached[:Lk],
        ).transpose(1, 2)

    torch.testing.assert_close(q_rot, q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_rot, k_ref, atol=0.0, rtol=0.0)


def _chunk_vs_recurrent(backend, T, chunk_size, d_model=32, n_heads=4):
    """Build a backend, run chunk vs recurrent on identical weights, return outputs."""
    torch.manual_seed(0)
    chunk = ModernLinearAttention(
        d_model, n_heads, dropout=0.0, backend=backend,
        mode="chunk", chunk_size=chunk_size,
    ).double().eval()
    recur = ModernLinearAttention(
        d_model, n_heads, dropout=0.0, backend=backend,
        mode="recurrent", chunk_size=chunk_size,
    ).double().eval()
    recur.load_state_dict(chunk.state_dict())

    x = torch.randn(2, T, d_model, dtype=torch.float64)
    with torch.no_grad():
        y_chunk, _, _ = chunk(x, x, x, is_causal=True)
        y_recur, _, _ = recur(x, x, x, is_causal=True)
    return y_chunk, y_recur


class TestDeltaNetChunkMatchesRecurrent(unittest.TestCase):
    # DeltaNet's WY solve (torch.linalg.solve_triangular) runs in float32
    # internally, so the achievable chunk-vs-recurrent agreement is ~1e-7, not
    # full float64. 1e-6 still catches the ~O(1) bugs this test guards against.
    TOL = 1e-6

    def test_divisible_length(self):
        yc, yr = _chunk_vs_recurrent("deltanet", T=48, chunk_size=16)
        self.assertLess((yc - yr).abs().max().item(), self.TOL)

    def test_ragged_last_chunk(self):
        # T not a multiple of chunk_size -> padding path (previously broken)
        yc, yr = _chunk_vs_recurrent("deltanet", T=50, chunk_size=16)
        self.assertLess((yc - yr).abs().max().item(), self.TOL)

    def test_single_chunk(self):
        # chunk_size == 1: WY matrix is trivial, isolates the readout convention
        yc, yr = _chunk_vs_recurrent("deltanet", T=8, chunk_size=1)
        self.assertLess((yc - yr).abs().max().item(), self.TOL)

    def test_multi_chunk_padded(self):
        yc, yr = _chunk_vs_recurrent("deltanet", T=200, chunk_size=64)
        self.assertLess((yc - yr).abs().max().item(), self.TOL)

    def test_no_future_leak(self):
        torch.manual_seed(0)
        m = ModernLinearAttention(
            32, 4, dropout=0.0, backend="deltanet", mode="chunk", chunk_size=16
        ).double().eval()
        x = torch.randn(2, 50, 32, dtype=torch.float64)
        x2 = x.clone()
        x2[:, -1] += 10.0  # perturb only the last token
        with torch.no_grad():
            o1, _, _ = m(x, x, x, is_causal=True)
            o2, _, _ = m(x2, x2, x2, is_causal=True)
        self.assertLess((o1[:, :-1] - o2[:, :-1]).abs().max().item(), 1e-12)


class TestGLAChunkMatchesRecurrent(unittest.TestCase):
    def test_divisible_length(self):
        yc, yr = _chunk_vs_recurrent("gla", T=48, chunk_size=16)
        self.assertLess((yc - yr).abs().max().item(), 1e-9)

    def test_ragged_last_chunk(self):
        yc, yr = _chunk_vs_recurrent("gla", T=50, chunk_size=16)
        self.assertLess((yc - yr).abs().max().item(), 1e-9)

    def test_multi_chunk(self):
        yc, yr = _chunk_vs_recurrent("gla", T=128, chunk_size=32)
        self.assertLess((yc - yr).abs().max().item(), 1e-9)


class TestModernLinearAttentionRoPE(unittest.TestCase):
    def test_rda_rope_matches_rotary_reference(self):
        _assert_backend_rope_matches_reference(
            RDABackend(32, 4, dropout=0.0, pos_encoding_type="rope")
        )

    def test_gla_rope_matches_rotary_reference(self):
        _assert_backend_rope_matches_reference(
            GLABackend(32, 4, dropout=0.0, pos_encoding_type="rope")
        )

    def test_router_threads_pos_encoding_type_to_backend(self):
        for backend_name in ("rda", "gla", "deltanet", "gated_delta", "kimi"):
            attn = ModernLinearAttention(
                32, 4, dropout=0.0, backend=backend_name, pos_encoding_type="rope"
            )
            self.assertEqual(attn.impl.pos_encoding_type, "rope")


class TestModernLinearAttentionGatedDeltaWrapper(unittest.TestCase):
    def test_gated_delta_backend_aliases_forward(self):
        torch.manual_seed(0)
        x = torch.randn(2, 12, 32)

        for backend_name in ("gated_delta", "gated_deltanet"):
            attn = ModernLinearAttention(
                32,
                4,
                dropout=0.0,
                backend=backend_name,
                chunk_size=8,
                use_short_conv=False,
            ).eval()
            out, weights, state = attn(x, x, x, is_causal=True)

            self.assertEqual(out.shape, x.shape)
            self.assertIsNone(weights)
            self.assertIsNone(state)
            self.assertEqual(attn.state_key, "gdn_state")

    def test_gated_delta_uses_shared_backend_knobs(self):
        chunk = ModernLinearAttention(
            32,
            4,
            dropout=0.0,
            backend="gated_delta",
            mode="chunk",
            chunk_size=8,
            conv_size=3,
            state="legacy",
        )
        recurrent = ModernLinearAttention(
            32,
            4,
            dropout=0.0,
            backend="gated_delta",
            mode="recurrent",
            chunk_size=8,
            conv_size=3,
            state="mamba2",
        )

        self.assertEqual(chunk.impl.chunk_size, 8)
        self.assertEqual(recurrent.impl.chunk_size, 0)
        self.assertFalse(chunk.impl.use_mamba_gate)
        self.assertTrue(recurrent.impl.use_mamba_gate)
        self.assertEqual(chunk.impl.q_conv.conv.kernel_size, (3,))


class TestModernLinearAttentionKimiWrapper(unittest.TestCase):
    def test_kimi_backend_forward(self):
        torch.manual_seed(0)
        x = torch.randn(2, 12, 32)
        attn = ModernLinearAttention(
            32,
            4,
            dropout=0.0,
            backend="kimi",
            chunk_size=8,
            use_short_conv=False,
        ).eval()
        out, weights, state = attn(x, x, x, is_causal=True)

        self.assertEqual(out.shape, x.shape)
        self.assertIsNone(weights)
        self.assertEqual(set(state), {"S"})
        self.assertEqual(attn.state_key, "S")

    def test_kimi_uses_shared_backend_knobs(self):
        chunk = ModernLinearAttention(
            32,
            4,
            dropout=0.0,
            backend="kimi",
            mode="chunk",
            chunk_size=8,
            conv_size=3,
            d_key=6,
            d_val=10,
            safe_updates=False,
        )
        recurrent = ModernLinearAttention(
            32,
            4,
            dropout=0.0,
            backend="kimi",
            mode="recurrent",
            chunk_size=8,
            use_short_conv=False,
        )

        self.assertEqual(chunk.impl.kda.chunk_size, 8)
        self.assertEqual(recurrent.impl.kda.chunk_size, 0)
        self.assertFalse(chunk.impl.kda.safe_updates)
        self.assertEqual(chunk.impl.kda.dk, 6)
        self.assertEqual(chunk.impl.kda.dv, 10)
        self.assertEqual(chunk.impl.kda.q_conv1d.conv.kernel_size, (3,))
        self.assertFalse(recurrent.impl.kda.use_short_conv)


if __name__ == "__main__":
    unittest.main()

def test_rda_feature_maps_support_full_module_checkpoints():
    x = torch.randn(2, 5, 16)
    for name in ("elu", "tanh", "relu", "silu", "leaky_relu", "cos_cos", "rff"):
        model = RDABackend(16, 4, 0.0, feature_map=name).eval()
        expected = model(x, x, x)[0]
        checkpoint = io.BytesIO()
        torch.save(model, checkpoint)
        checkpoint.seek(0)
        restored = torch.load(checkpoint, weights_only=False)
        torch.testing.assert_close(restored(x, x, x)[0], expected)


def test_noncausal_rda_accumulation_under_autocast():
    backend = RDABackend(8, 1, 0.0)
    with torch.no_grad():
        for parameter in backend.parameters():
            parameter.copy_(torch.eye(8))
    x = torch.full((1, 256, 8), 32.0)
    expected = backend(x, x, x)[0]
    with torch.autocast("cpu", dtype=torch.float16):
        actual = backend(x, x, x)[0]
    torch.testing.assert_close(actual.float(), expected, atol=1e-3, rtol=1e-3)


def test_empty_rda_chunk_preserves_decode_state():
    backend = RDABackend(8, 2, 0.0)
    x = torch.randn(2, 3, 8)
    state = {}
    backend(x, x, x, is_causal=True, layer_state=state)
    before = state.copy()
    empty = x[:, :0]
    out, _, after = backend(empty, empty, empty, is_causal=True, layer_state=state)
    assert out.shape == empty.shape
    assert after is state
    assert all(after[key] is value for key, value in before.items())


def test_causal_rda_fallback_autocast_and_streaming(monkeypatch):
    from foreblocks.nn.attention.algorithms.linear import rda

    monkeypatch.setattr(rda, "chunked_causal_linear_attn", None)
    backend = RDABackend(8, 1, 0.0)
    with torch.no_grad():
        for parameter in backend.parameters():
            parameter.copy_(torch.eye(8))
    x = torch.full((1, 256, 8), 32.0)
    state = {}
    with torch.autocast("cpu", dtype=torch.float16):
        full = backend(x, x, x, is_causal=True)[0]
        chunks = [
            backend(t, t, t, is_causal=True, layer_state=state)[0]
            for t in x.split(128, dim=1)
        ]
    torch.testing.assert_close(full.float(), x)
    torch.testing.assert_close(torch.cat(chunks, dim=1), full)
    for key in ("k_sum", "kv_sum"):
        assert state[key].untyped_storage().nbytes() == state[key].numel() * 4


def test_invalid_head_dimensions_raise_configuration_errors():
    import pytest

    for backend in ("rda", "gla", "deltanet", "gated_delta", "gdn2", "pgdn", "kimi"):
        for width, heads in ((8, 0), (0, 2), (-4, 2), (4, -2), (2, 4), (7, 2)):
            with pytest.raises(ValueError, match="divisible"):
                ModernLinearAttention(width, heads, backend=backend)


def test_scalar_value_gated_delta_can_learn_and_restore_legacy_gate():
    torch.manual_seed(72)
    x = torch.randn(2, 5, 8)
    for backend in ("gated_delta", "gdn2"):
        model = ModernLinearAttention(8, 1, dropout=0, backend=backend, d_key=3, d_val=1)
        out = model(x, x, x, is_causal=True)[0]
        assert out.count_nonzero() > 0
        old = model.state_dict()
        old["impl.g_down.weight"] = torch.empty(0, 8)
        old["impl.g_up.weight"] = torch.empty(1, 0)
        model.load_state_dict(old)
        restored = model(x, x, x, is_causal=True)[0]
        torch.testing.assert_close(model.impl._output_gate(x), torch.zeros(2, 1, 5, 1))
        assert torch.isfinite(restored).all()
        restored.sum().backward()
        assert model.impl.g_up.weight.grad.abs().sum() > 0


def test_explicit_projection_widths_must_be_positive():
    import pytest

    for backend in ("gated_delta", "gdn2", "pgdn", "kimi"):
        for name in ("d_key", "d_val"):
            for width in (0, -1):
                with pytest.raises(ValueError, match="d_key and d_val"):
                    ModernLinearAttention(8, 2, backend=backend, **{name: width})

    with pytest.raises(ValueError, match="expand_v"):
        ModernLinearAttention(8, 2, backend="kimi", expand_v=0.1)
    model = ModernLinearAttention(8, 2, backend="kimi", expand_v=0.1, d_val=3)
    assert model.impl.kda.dv == 3


def test_rda_honors_chunk_size_in_full_and_streaming_scans(monkeypatch):
    from foreblocks.nn.attention.algorithms.linear import rda

    scan = rda.chunked_causal_linear_attn
    sizes = []

    def record(*args, **kwargs):
        sizes.append(kwargs["chunk_size"])
        return scan(*args, **kwargs)

    monkeypatch.setattr(rda, "chunked_causal_linear_attn", record)
    x = torch.randn(1, 7, 8)
    for mode, expected in (("chunk", 3), ("recurrent", 1)):
        model = ModernLinearAttention(8, 2, dropout=0, backend="rda", mode=mode, chunk_size=3)
        full = model(x, x, x, is_causal=True)[0]
        state = {}
        parts = [
            model(t, t, t, is_causal=True, layer_state=state)[0]
            for t in x.split(4, dim=1)
        ]
        assert sizes == [expected] * 3
        sizes.clear()
        torch.testing.assert_close(torch.cat(parts, 1), full)


def test_gla_decode_rejects_broadcast_state_and_accepts_empty_chunk():
    import pytest

    for mode in ("chunk", "recurrent"):
        model = GLABackend(8, 2, 0.0, mode=mode)
        x = torch.randn(1, 3, 8)
        state = {}
        model(x, x, x, layer_state=state)
        previous = state.copy()
        larger = x.expand(2, -1, -1)
        with pytest.raises(ValueError, match="gla_S"):
            model(larger, larger, larger, layer_state=state)
        empty = x[:, :0]
        y, _, state = model(empty, empty, empty, layer_state=state)
        assert y.shape == empty.shape
        assert state["gla_S"] is previous["gla_S"]
        assert state["gla_position"] == previous["gla_position"]


def test_zero_fp16_tokens_match_explicit_unpadded_mask():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    for backend in (GLABackend, DeltaNetBackend):
        for mode in ("chunk", "recurrent"):
            model = backend(8, 2, 0.0, mode=mode).cuda().half()
            x = torch.zeros(1, 3, 8, device="cuda", dtype=torch.float16, requires_grad=True)
            mask = torch.zeros(1, 3, device="cuda", dtype=torch.bool)
            y = model(x, x, x)[0]
            expected = model(x, x, x, key_padding_mask=mask)[0]
            torch.testing.assert_close(y, expected)
            y.sum().backward()
            assert torch.isfinite(x.grad).all()
            assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_deltanet_failed_decode_can_retry_with_original_history():
    import pytest
    from unittest.mock import patch

    model = DeltaNetBackend(8, 2, 0.0)
    x = torch.randn(2, 4, 8)
    _, _, state = model(x, x, x)
    expected = model(x, x, x, layer_state=state.copy())[0]
    original = state["deltanet_S"]
    histories = state["deltanet_conv"].copy()
    state["deltanet_S"] = original[:1]
    with pytest.raises(ValueError, match="deltanet_S"):
        model(x, x, x, layer_state=state)
    state["deltanet_S"] = original
    with patch.object(model.out_proj, "forward", side_effect=RuntimeError("projection failed")):
        with pytest.raises(RuntimeError, match="projection failed"):
            model(x, x, x, layer_state=state)
    assert state["deltanet_S"] is original
    assert all(state["deltanet_conv"][key] is value for key, value in histories.items())
    torch.testing.assert_close(model(x, x, x, layer_state=state)[0], expected)


def test_kimi_decode_rejects_reshaped_state_and_can_retry_failed_chunk():
    import pytest
    from unittest.mock import patch

    model = KimiAttentionBackend(8, 2, 0.0, d_key=3, d_val=5)
    x = torch.randn(1, 4, 8)
    _, _, state = model(x, x, x)
    expected = model(x, x, x, layer_state=state.copy())[0]
    original = state["S"]
    state["S"] = original.transpose(-1, -2)
    with pytest.raises(ValueError, match="shape"):
        model(x, x, x, layer_state=state)
    state["S"] = original
    history = state["kimi_conv"].copy()
    with patch.object(model.kda.o_proj, "forward", side_effect=RuntimeError("projection failed")):
        with pytest.raises(RuntimeError, match="projection failed"):
            model(x, x, x, layer_state=state)
    assert state["S"] is original
    assert all(state["kimi_conv"][key] is tensor for key, tensor in history.items())
    torch.testing.assert_close(model(x, x, x, layer_state=state)[0], expected)


def test_gated_delta_retry_after_output_projection_failure():
    import pytest
    from unittest.mock import patch

    x = torch.randn(2, 5, 8)
    for backend, prefix in (("gated_delta", "gdn"), ("gdn2", "gdn2")):
        model = ModernLinearAttention(8, 2, backend=backend, dropout=0, use_short_conv=True)
        state = {}
        model(x, x, x, layer_state=state)
        expected = model(x, x, x, layer_state=state.copy())[0]
        history = state[prefix + "_conv"].copy()
        original = state[prefix + "_state"]
        with patch.object(model.impl.o_proj, "forward", side_effect=RuntimeError("output failed")):
            with pytest.raises(RuntimeError, match="output failed"):
                model(x, x, x, layer_state=state)
        assert state[prefix + "_state"] is original
        assert all(state[prefix + "_conv"][key] is tensor for key, tensor in history.items())
        torch.testing.assert_close(model(x, x, x, layer_state=state)[0], expected)


def test_empty_deltanet_chunk_preserves_stream_continuation():
    for mode in ("chunk", "recurrent"):
        model = DeltaNetBackend(8, 2, 0.0, mode=mode)
        x = torch.randn(2, 5, 8)
        empty = x[:, :0]
        state = {}
        y, _, returned = model(empty, empty, empty, layer_state=state)
        assert returned is state and not state
        assert y.shape == empty.shape
        prefix = x[:, :2]
        model(prefix, prefix, prefix, layer_state=state)
        before = state.copy()
        model(empty, empty, empty, layer_state=state)
        assert all(state[k] is v for k, v in before.items())
        suffix = x[:, 2:]
        actual = model(suffix, suffix, suffix, layer_state=state)[0]
        torch.testing.assert_close(actual, model(x, x, x)[0][:, 2:])


def test_linear_backends_reject_transposed_batch_and_time():
    import pytest

    q = torch.randn(2, 3, 8)
    swapped = q.transpose(0, 1)
    for backend in ("rda", "gla", "deltanet"):
        model = ModernLinearAttention(8, 2, dropout=0, backend=backend)
        for key, value in ((swapped, q), (q, swapped), (swapped, swapped)):
            state = {}
            with pytest.raises(ValueError):
                model(q, key, value, is_causal=True, layer_state=state)
            assert not state
    memory = torch.randn(2, 5, 8)
    rda = ModernLinearAttention(8, 2, backend="rda")
    assert rda(q, memory, memory)[0].shape == q.shape


def test_delta_cross_attention_preserves_batch_and_empty_query_length():
    import pytest
    from foreblocks.nn.attention.algorithms.linear.gated_common import DeltaCrossAttention

    model = DeltaCrossAttention(8, 2, 0.0, 0.5)
    q = torch.randn(2, 3, 8)
    k = torch.randn(2, 5, 8)
    with pytest.raises(ValueError, match="query batch"):
        model(q[:1], k, k)
    with pytest.raises(ValueError, match="keys and values"):
        model(q, k, k[:, :1])
    assert model(q[:, :0], k, k)[0].shape == (2, 0, 8)


def test_delta_cross_attention_failed_read_preserves_previous_memory(monkeypatch):
    import pytest
    from foreblocks.nn.attention.algorithms.linear.gated_common import DeltaCrossAttention
    from foreblocks.nn.transformer.runtime.state import AttentionCacheState

    model = DeltaCrossAttention(8, 2, 0.0, 0.5).eval()
    cache = AttentionCacheState()
    q = torch.randn(2, 3, 8)
    old = torch.randn(2, 5, 8)
    new = torch.randn_like(old)
    with torch.no_grad():
        expected = model(q, old, old, layer_state=cache)[0]
        original = cache._delta_memory
        with pytest.raises(ValueError, match="query batch"):
            model(q[:1], new, new, layer_state=cache)
        assert cache._delta_memory is original

        def unexpected_summary(*args):
            pytest.fail("retry should reuse the original encoder memory")

        monkeypatch.setattr(model, "_summarize_memory", unexpected_summary)
        torch.testing.assert_close(model(q, old, old, layer_state=cache)[0], expected)


def test_cross_attention_cache_releases_memory_on_clear_and_checkpoint():
    import copy
    import weakref
    from foreblocks.nn.attention.algorithms.linear.gated_common import DeltaCrossAttention
    from foreblocks.nn.transformer.runtime.state import AttentionCacheState

    cache = AttentionCacheState(step=2)
    model = DeltaCrossAttention(8, 2, 0.0, 0.5).eval()
    q = torch.randn(1, 2, 8)
    memory = torch.randn(1, 7, 8)
    ref = weakref.ref(memory)
    with torch.no_grad():
        model(q, memory, memory, layer_state=cache)
    del memory
    assert ref() is not None
    stream = io.BytesIO()
    torch.save(cache, stream)
    stream.seek(0)
    for restored in (copy.deepcopy(cache), torch.load(stream, weights_only=False)):
        assert restored == {"step": 2}
        assert not hasattr(restored, "_delta_memory")
    cache.clear()
    assert not cache
    assert ref() is None


def test_gated_cross_attention_uses_memory_views_sharing_query_storage():
    memory = torch.randn(2, 7, 8)
    q = memory[:, :3]
    for backend in ("gated_delta", "gdn2"):
        model = ModernLinearAttention(8, 2, backend=backend, dropout=0)
        actual = model(q, memory, memory)[0]
        expected = model(q, memory.clone(), memory.clone())[0]
        torch.testing.assert_close(actual, expected)
        values = torch.randn_like(q)
        torch.testing.assert_close(model(q, q, values)[0], model(q, q.clone(), values)[0])
