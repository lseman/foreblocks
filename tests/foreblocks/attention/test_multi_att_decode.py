import unittest

import torch

from foreblocks.nn.attention.config import AttentionConfig
from foreblocks.nn.attention.multihead import MultiAttention


class TestMultiAttentionIncrementalDecode(unittest.TestCase):
    """Incremental (KV-cached) decode must match the full-sequence forward.

    Covers both cache paths (paged + dense fallback) and MLA/RoPE combos.
    The dense fallback (use_paged_cache=False, used by Oryx) previously
    ignored q_start_pos and produced a wrong causal mask over cached history.
    """

    def _decode_matches_full(self, *, paged, mla, rope, T=16, prefill=0, query_gate=False):
        torch.manual_seed(0)
        m = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=64,
            n_heads=8,
            dropout=0.0,
            use_mla=mla,
            pos_encoding_type="rope" if rope else "sinusoidal",
            use_paged_cache=paged,
            use_gated_attention=query_gate,
            gated_attn_mode="query_head" if query_gate else "per_head",
        )).eval()
        x = torch.randn(2, T, 64)
        with torch.no_grad():
            full, _, _ = m(x, x, x, is_causal=True)
            ls: dict = {}
            outs = []
            start = 0
            if prefill > 0:
                o, _, ls = m(
                    x[:, :prefill], x[:, :prefill], x[:, :prefill],
                    is_causal=True, layer_state=ls,
                )
                outs.append(o)
                start = prefill
            for t in range(start, T):
                xt = x[:, t : t + 1]
                o, _, ls = m(xt, xt, xt, is_causal=True, layer_state=ls)
                outs.append(o)
            inc = torch.cat(outs, dim=1)
        return (inc - full).abs().max().item()

    def test_query_gate_cached_decode_matches_full(self):
        for paged in (False, True):
            err = self._decode_matches_full(
                paged=paged, mla=False, rope=True, prefill=4, query_gate=True
            )
            self.assertLess(err, 1e-5)

    def test_query_gate_scales_heads_before_projection(self):
        torch.manual_seed(11)
        cfg = AttentionConfig.from_legacy_kwargs(
            d_model=16, n_heads=4, dropout=0.0,
            use_gated_attention=True, gated_attn_mode="query_head",
        )
        model = MultiAttention(cfg).eval()
        x = torch.randn(2, 5, 16)
        before_projection = []
        handle = model.out_proj.register_forward_pre_hook(
            lambda module, args: before_projection.append(args[0])
        )
        model.use_gated_attention = False
        model(x)
        handle.remove()
        model.use_gated_attention = True
        actual = model(x)[0]
        gates = model.gate_proj(x).sigmoid().repeat_interleave(4, dim=-1)
        expected = model.out_proj(before_projection[0] * gates)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertGreater(model.gate_proj.weight.grad.abs().sum().item(), 0)

    def test_paged_all_combos(self):
        for mla in (False, True):
            for rope in (False, True):
                err = self._decode_matches_full(paged=True, mla=mla, rope=rope)
                self.assertLess(err, 1e-5, f"paged mla={mla} rope={rope}: {err}")

    def test_dense_fallback_all_combos(self):
        for mla in (False, True):
            for rope in (False, True):
                err = self._decode_matches_full(paged=False, mla=mla, rope=rope)
                self.assertLess(err, 1e-5, f"dense mla={mla} rope={rope}: {err}")

    def test_dense_chunked_prefill_then_steps(self):
        err = self._decode_matches_full(
            paged=False, mla=True, rope=True, T=16, prefill=5
        )
        self.assertLess(err, 1e-5)

    def test_oryx_attention_decode(self):
        from foreblocks.models.baselines.oryx import OryxMixerBlock

        torch.manual_seed(0)
        b = OryxMixerBlock(
            d_model=32, n_heads=4, dropout=0.0, attention_type="standard",
            linear_mode="gdn", use_short_conv=False, gate=True, norm_type="rms",
        ).eval()
        x = torch.randn(2, 12, 32)
        with torch.no_grad():
            full, _ = b(x, mode="attention")
            ls: dict = {}
            outs = []
            for t in range(12):
                o, ls = b(x[:, t : t + 1], mode="attention", layer_state=ls)
                outs.append(o)
            inc = torch.cat(outs, dim=1)
        self.assertLess((inc - full).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()


class TestCausalMaskNonZeroQStartPos(unittest.TestCase):
    """Verify causal mask is correctly applied when q_start_pos > 0.

    These tests ensure that during incremental decode:
    - The query only attends to positions ≤ its own position (causal)
    - Padded sequences are handled correctly with q_start_pos
    - Chunked prefill + decode preserves correct attention
    """

    def test_causal_mask_decode_matches_full(self):
        """Each incremental decode step must produce identical output to full
        sequence forward, verifying the causal mask is correct."""
        for paged in (False, True):
            for mla in (False, True):
                torch.manual_seed(0)
                m = MultiAttention(AttentionConfig.from_legacy_kwargs(
                    d_model=64, n_heads=8, dropout=0.0,
                    use_mla=mla,
                    pos_encoding_type="rope",
                    use_paged_cache=paged,
                )).eval()
                x = torch.randn(3, 20, 64)
                with torch.no_grad():
                    full, _, _ = m(x, x, x, is_causal=True)
                    ls: dict = {}
                    outs = []
                    for t in range(20):
                        xt = x[:, t : t + 1]
                        o, _, ls = m(xt, xt, xt, is_causal=True, layer_state=ls)
                        outs.append(o)
                    inc = torch.cat(outs, dim=1)
                err = (inc - full).abs().max().item()
                self.assertLess(
                    err, 1e-5,
                    f"causal mask fail paged={paged} mla={mla}: {err}"
                )

    def test_causal_mask_with_padded_sequences(self):
        """With key_padding_mask, queries should not attend to padded positions
        even when q_start_pos > 0."""
        torch.manual_seed(42)
        m = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=64, n_heads=8, dropout=0.0,
            use_mla=False,
            pos_encoding_type="sinusoidal",
            use_paged_cache=False,
        )).eval()

        # Batch with different lengths: seq0=5 tokens, seq1=3 tokens (padded to 5)
        seq_len_0, seq_len_1 = 5, 3
        max_len = max(seq_len_0, seq_len_1)

        x = torch.randn(2, max_len, 64)
        key_padding_mask = torch.zeros(2, max_len, dtype=torch.bool)
        key_padding_mask[0, seq_len_0:] = True
        key_padding_mask[1, seq_len_1:] = True

        with torch.no_grad():
            full, _, _ = m(x, x, x, is_causal=True, key_padding_mask=key_padding_mask)

            ls: dict = {}
            outs = []
            for t in range(max_len):
                xt = x[:, t : t + 1]
                kpm = key_padding_mask[:, : t + 1] if t > 0 else key_padding_mask[:, :1]
                o, _, ls = m(
                    xt, xt, xt,
                    is_causal=True,
                    layer_state=ls,
                    key_padding_mask=kpm,
                )
                outs.append(o)
            inc = torch.cat(outs, dim=1)

        err = (inc - full).abs().max().item()
        self.assertLess(err, 1e-5, f"padded seq causal mask: {err}")

    def test_chunked_prefill_decode_consistency(self):
        """Chunked prefill + single-token decode must match full forward.

        This specifically tests q_start_pos > 0 from the very first decode step,
        which was the scenario that exposed the MLA get_current_length bug.
        """
        for chunk_size in (2, 4, 7):
            for mla in (False, True):
                for rope in (False, True):
                    torch.manual_seed(0)
                    m = MultiAttention(AttentionConfig.from_legacy_kwargs(
                        d_model=64, n_heads=8, dropout=0.0,
                        use_mla=mla,
                        pos_encoding_type="rope" if rope else "sinusoidal",
                        use_paged_cache=False,
                    )).eval()
                    x = torch.randn(2, 16, 64)
                    with torch.no_grad():
                        full, _, _ = m(x, x, x, is_causal=True)
                        ls: dict = {}
                        outs = []

                        # Prefill in chunks
                        for start in range(0, 16, chunk_size):
                            end = min(start + chunk_size, 16)
                            chunk = x[:, start:end]
                            o, _, ls = m(
                                chunk, chunk, chunk,
                                is_causal=True, layer_state=ls,
                            )
                            outs.append(o)

                        inc = torch.cat(outs, dim=1)
                    err = (inc - full).abs().max().item()
                    self.assertLess(
                        err, 1e-5,
                        f"chunked prefill {chunk_size} mla={mla} rope={rope}: {err}"
                    )

    def test_q_start_pos_values_correct(self):
        """Verify q_start_pos advances correctly during decode.

        Each decode step's q_start_pos should equal the number of tokens
        already in the cache, ensuring the causal mask and RoPE use correct
        absolute positions.
        """
        torch.manual_seed(0)
        m = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=64, n_heads=8, dropout=0.0,
            use_mla=True,
            pos_encoding_type="sinusoidal",
            use_paged_cache=False,
        )).eval()

        captured_q_start_pos = []
        orig_compute = m._compute_attention
        def traced_compute(q, k, v, attn_mask, key_padding_mask, is_causal, need_weights, q_start_pos):
            # Only capture decode steps (when q.shape[2] == 1)
            if q.shape[2] == 1:
                captured_q_start_pos.append(q_start_pos.clone() if q_start_pos is not None else None)
            return orig_compute(q, k, v, attn_mask, key_padding_mask, is_causal, need_weights, q_start_pos)
        m._compute_attention = traced_compute

        x = torch.randn(2, 8, 64)
        with torch.no_grad():
            ls = {}
            for t in range(8):
                xt = x[:, t:t+1]
                m(xt, xt, xt, is_causal=True, layer_state=ls)

        # Check q_start_pos values
        expected = [torch.tensor([0, 0]), torch.tensor([1, 1]), torch.tensor([2, 2]),
                     torch.tensor([3, 3]), torch.tensor([4, 4]), torch.tensor([5, 5]),
                     torch.tensor([6, 6]), torch.tensor([7, 7])]
        for i, (actual, exp) in enumerate(zip(captured_q_start_pos, expected)):
            self.assertTrue(
                torch.equal(actual, exp),
                f"Step {i}: q_start_pos={actual}, expected={exp}"
            )


def test_returned_attention_weights_handle_fully_padded_sample():
    cfg = AttentionConfig.from_legacy_kwargs(d_model=8, n_heads=2, dropout=0.0)
    model = MultiAttention(cfg).eval()
    x = torch.randn(2, 3, 8, requires_grad=True)
    padding = torch.tensor([[True] * 3, [False] * 3])
    output, weights, _ = model(x, key_padding_mask=padding, need_weights=True)
    assert weights[0].count_nonzero() == 0
    reference = model(x[1:], need_weights=True)[0]
    torch.testing.assert_close(output[1:], reference)
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_mla_cache_attention_features_match_projected_reference():
    from foreblocks.nn.attention.config import (
        AttentionFeatureConfig,
        AttentionCacheConfig,
        AttentionPositionConfig,
        AttentionShapeConfig,
        PositionEncoding,
    )

    for encoding in (PositionEncoding.ROPE, PositionEncoding.ALIBI):
        torch.manual_seed(221)
        model = MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=32, n_heads=4, n_kv_heads=2, dropout=0
                ),
                cache=AttentionCacheConfig(use_mla=True, block_size=4, max_blocks=12),
                position=AttentionPositionConfig(encoding=encoding),
                features=AttentionFeatureConfig(
                    qk_norm=True,
                    learned_temperature=True,
                    logit_softcap=0.4,
                    subquery_norm=True,
                ),
            )
        ).eval()
        x = torch.randn(2, 9, 32)
        with torch.no_grad():
            q, k, v, _, _, _ = model._prepare_qkv_with_provider(x, x, x, None)
            out, _ = model._compute_attention(q, k, v, None, None, True, False)
            reference = model._finalize_projected_output(out, 2, 9, query=x)
            torch.testing.assert_close(model(x, is_causal=True)[0], reference)
            for paged in (False, True):
                for weights in (False, True):
                    model.use_paged_cache = paged
                    state = {}
                    chunks = [
                        model(
                            t, is_causal=True, need_weights=weights, layer_state=state
                        )[0]
                        for t in x.split([5, 4], dim=1)
                    ]
                    torch.testing.assert_close(
                        torch.cat(chunks, dim=1), reference, rtol=1e-4, atol=1e-5
                    )
                    if paged:
                        assert state["paged_cache"].use_latent_cache
                    else:
                        assert "kv_latent" in state


def test_paged_masked_training_matches_full_gradients():
    torch.manual_seed(32)
    model = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            dropout=0,
            use_paged_cache=True,
            use_mla=True,
            cache_block_size=4,
            max_cache_blocks=8,
            use_learned_temp=True,
            logit_softcap=0.5,
        )
    ).train()
    x = torch.randn(2, 9, 16, requires_grad=True)
    padding = torch.zeros(2, 9, dtype=torch.bool)
    padding[0] = True
    padding[1, :4] = True
    ref = model(x, is_causal=True, key_padding_mask=padding)[0]
    out = model(x, is_causal=True, key_padding_mask=padding, layer_state={})[0]
    torch.testing.assert_close(out, ref)
    params = (x, model.q_proj.weight, model.kv_down_proj.weight, model.k_up_proj.weight)
    grad = torch.randn_like(ref)
    for a, b in zip(
        torch.autograd.grad(out, params, grad), torch.autograd.grad(ref, params, grad)
    ):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-5)


def test_paged_dropout_preserves_softmax_denominator():
    from foreblocks.nn.attention.cache.decode_stream import paged_stream_decode_standard
    from foreblocks.nn.attention.cache.paged import PagedKVCache

    cache = PagedKVCache(
        batch_size=1,
        n_kv_heads=1,
        head_dim=4,
        block_size=4,
        max_blocks=2,
        device="cpu",
        dtype=torch.float32,
    )
    k, v = [torch.randn(1, 4, 4) for _ in range(2)]
    cache.append_step(k, v, 0)
    q = torch.randn(1, 1, 1, 4)
    torch.manual_seed(991)
    result = paged_stream_decode_standard(
        q, cache, 1, 0.5, 0.5, True, True, torch.tensor([3])
    )
    torch.manual_seed(991)
    weights = torch.nn.functional.dropout(
        (q[0] @ k.transpose(-2, -1) * 0.5).softmax(-1), p=0.5
    )
    torch.testing.assert_close(result[0], weights @ v)


def test_custom_latent_key_transform_survives_incremental_cache():
    torch.manual_seed(127)
    for paged in (False, True):
        model = MultiAttention(
            AttentionConfig.from_legacy_kwargs(
                d_model=16,
                n_heads=2,
                n_kv_heads=1,
                dropout=0,
                use_paged_cache=paged,
                use_mla=True,
                cache_block_size=4,
            )
        ).eval()
        model.register_position_transform("key_sign", lambda q, k, ctx: (q, -k))
        x = torch.randn(2, 9, 16)
        with torch.no_grad():
            q, k, v, _, _, _ = model._prepare_qkv_with_provider(x, x, x, None)
            out, _ = model._compute_attention(q, k, v, None, None, True, False)
            expected = model._finalize_projected_output(out, 2, 9, query=x)
            state = {}
            chunks = [
                model(t, is_causal=True, layer_state=state)[0]
                for t in x.split([3, 2, 4], 1)
            ]
        torch.testing.assert_close(torch.cat(chunks, 1), expected)
        if paged:
            assert not state["paged_cache"].use_latent_cache


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
def test_paged_eval_with_training_dropout_dispatches_transformed_scores(monkeypatch):
    import pytest

    pytest.importorskip("triton")
    from foreblocks.nn.attention.config import (
        AttentionCacheConfig,
        AttentionFeatureConfig,
        AttentionPositionConfig,
        AttentionShapeConfig,
        PositionEncoding,
    )

    torch.manual_seed(83)
    model = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=64, n_heads=4, n_kv_heads=2, dropout=0.2
                ),
                cache=AttentionCacheConfig(
                    use_mla=False, use_paged_cache=True, block_size=16, max_blocks=8
                ),
                position=AttentionPositionConfig(encoding=PositionEncoding.ALIBI),
                features=AttentionFeatureConfig(
                    learned_temperature=True, logit_softcap=0.6
                ),
            )
        )
        .cuda()
        .eval()
    )

    def unexpected_fallback(**kwargs):
        pytest.fail("eligible paged inference fell back to streaming")

    monkeypatch.setattr(model, "_paged_stream_decode", unexpected_fallback)
    x = torch.randn(2, 23, 64, device="cuda")
    with torch.inference_mode():
        model.temperature.copy_(
            torch.linspace(0.7, 1.3, 4, device="cuda").reshape_as(model.temperature)
        )
        reference = model(x, is_causal=True)[0]
        state = {}
        chunks = [
            model(t, is_causal=True, layer_state=state)[0]
            for t in x.split([17, 5, 1], 1)
        ]
    assert "paged_cache" in state
    torch.testing.assert_close(torch.cat(chunks, 1), reference, atol=2e-5, rtol=1e-4)
