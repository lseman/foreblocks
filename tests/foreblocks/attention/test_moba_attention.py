import unittest

import torch

from foreblocks.nn.attention.config import AttentionConfig
from foreblocks.nn.attention.multihead import MultiAttention
from foreblocks.nn.attention.variants import moba as moba_module


class TestMoBAAttention(unittest.TestCase):
    def test_single_block_matches_standard_attention(self):
        torch.manual_seed(0)
        base = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            dropout=0.0,
            attention_type="standard",
            use_mla=False,
            chunk_size=64,
        )).eval()
        moba = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            dropout=0.0,
            attention_type="moba",
            use_mla=False,
            chunk_size=64,
            moba_topk=4,
        )).eval()
        moba.load_state_dict(base.state_dict(), strict=False)

        x = torch.randn(2, 16, 32)
        with torch.no_grad():
            out_std, _, _ = base(x, x, x, is_causal=True)
            out_moba, _, _ = moba(x, x, x, is_causal=True)

        self.assertLess((out_std - out_moba).abs().max().item(), 1e-5)

    def test_causal_output_ignores_future_tokens(self):
        torch.manual_seed(0)
        moba = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            dropout=0.0,
            attention_type="moba",
            use_mla=False,
            chunk_size=4,
            moba_topk=2,
        )).eval()

        x1 = torch.randn(2, 12, 32)
        x2 = x1.clone()
        x2[:, 8:] = torch.randn_like(x2[:, 8:])

        with torch.no_grad():
            out1, _, _ = moba(x1, x1, x1, is_causal=True)
            out2, _, _ = moba(x2, x2, x2, is_causal=True)

        self.assertLess((out1[:, :8] - out2[:, :8]).abs().max().item(), 1e-5)

    def test_dense_equivalent_topk_matches_standard_attention(self):
        torch.manual_seed(0)
        base = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            dropout=0.0,
            attention_type="standard",
            use_mla=False,
            chunk_size=4,
        )).eval()
        moba = MultiAttention(AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            dropout=0.0,
            attention_type="moba",
            use_mla=False,
            chunk_size=4,
            moba_topk=4,
        )).eval()
        moba.load_state_dict(base.state_dict(), strict=False)

        x = torch.randn(2, 12, 32)
        with torch.no_grad():
            out_std, _, _ = base(x, x, x, is_causal=True)
            out_moba, _, _ = moba(x, x, x, is_causal=True)

        self.assertLess((out_std - out_moba).abs().max().item(), 1e-5)

    def test_flash_backend_path_uses_varlen_ops(self):
        torch.manual_seed(0)
        call_count = {"value": 0}

        def fake_flash_forward(**kwargs):
            call_count["value"] += 1
            q = kwargs["q"]
            lse = torch.zeros(
                q.size(1), q.size(0), device=q.device, dtype=torch.float32
            )
            return q + 0.25, lse, None, None

        original_resolve = moba_module._resolve_flash_varlen_ops
        original_can_use = moba_module.MoBAAttentionImpl._can_use_flash_moba
        original_ops = moba_module._FLASH_MOBA_OPS
        try:
            moba_module._FLASH_MOBA_OPS = None
            moba_module._resolve_flash_varlen_ops = lambda: (
                fake_flash_forward,
                object(),
            )
            moba_module.MoBAAttentionImpl._can_use_flash_moba = (
                lambda self, q, k, v, attn_mask, key_padding_mask, is_causal, need_weights: (
                    True
                )
            )

            moba = MultiAttention(AttentionConfig.from_legacy_kwargs(
                d_model=32,
                n_heads=4,
                dropout=0.0,
                attention_type="moba",
                use_mla=False,
                chunk_size=4,
                moba_topk=2,
            )).eval()
            x = torch.randn(2, 12, 32)
            with torch.no_grad():
                out, _, _ = moba(x, x, x, is_causal=True)

            self.assertEqual(tuple(out.shape), (2, 12, 32))
            self.assertGreaterEqual(call_count["value"], 4)
        finally:
            moba_module._resolve_flash_varlen_ops = original_resolve
            moba_module.MoBAAttentionImpl._can_use_flash_moba = original_can_use
            moba_module._FLASH_MOBA_OPS = original_ops


if __name__ == "__main__":
    unittest.main()


def test_masked_key_cannot_change_remote_block_selection():
    torch.manual_seed(178)
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="moba", d_model=32, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False, moba_block_size=3, moba_topk=2,
    )).eval()
    q, k, v = torch.randn(3, 1, 12, 32)
    mask = torch.zeros(12, 12, dtype=torch.bool)
    mask[-1, 0] = True
    changed = k.clone()
    changed[:, 0] *= 200
    expected = model(q, k, v, attn_mask=mask, is_causal=True, need_weights=True)
    actual = model(q, changed, v, attn_mask=mask, is_causal=True, need_weights=True)
    torch.testing.assert_close(actual[0][:, -1], expected[0][:, -1])
    torch.testing.assert_close(actual[1][:, :, -1], expected[1][:, :, -1])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
def test_eval_moba_preserves_cuda_gradients(monkeypatch):
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="moba", d_model=32, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False, moba_block_size=3, moba_topk=2,
    )).cuda().half()
    x = torch.randn(2, 12, 32, device="cuda", dtype=torch.float16, requires_grad=True)
    parameters = tuple(model.parameters())
    reference = model.train()(x, x, x, is_causal=True)[0]
    expected = torch.autograd.grad(reference.sum(), (x, *parameters), allow_unused=True)
    attempts = []
    monkeypatch.setattr(moba_module, "_resolve_flash_varlen_ops", lambda: (object(), None))
    monkeypatch.setattr(moba_module.MoBAAttentionImpl, "_flash_moba_attention",
                        lambda *args, **kwargs: attempts.append(True))
    output = model.eval()(x, x, x, is_causal=True)[0]
    actual = torch.autograd.grad(output.sum(), (x, *parameters), allow_unused=True)
    assert not attempts
    torch.testing.assert_close(output, reference)
    for gradient, baseline in zip(actual, expected):
        torch.testing.assert_close(gradient, baseline)


def test_half_precision_block_pooling_handles_large_sums_and_partial_block():
    impl = moba_module.MoBAAttentionImpl(None)
    keys = torch.tensor([20000, 20000, 20000, 20000, 30000, float("nan")],
                        dtype=torch.float16).reshape(1, 1, 6, 1)
    padding = torch.tensor([[False, False, False, False, False, True]])
    pooled, valid = impl._pool_block_keys(keys, padding, block_size=4)
    torch.testing.assert_close(pooled.flatten(), torch.tensor([20000., 30000.]))
    assert valid.all()


def test_missing_flash_backend_warns_once_and_preserves_output(monkeypatch):
    import warnings

    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="moba", d_model=32, n_heads=4, dropout=0,
        use_mla=False, use_paged_cache=False, moba_block_size=3, moba_topk=2,
    )).eval()
    x = torch.randn(1, 10, 32)
    monkeypatch.setattr(moba_module, "_FLASH_MOBA_OPS", (None, None))
    monkeypatch.setattr(moba_module, "_FLASH_MOBA_WARNED", False)
    monkeypatch.setattr(moba_module.MoBAAttentionImpl, "_can_use_flash_moba",
                        lambda *args: True)
    with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = model(x, x, x, is_causal=True)[0]
        second = model(x, x, x, is_causal=True)[0]
    messages = [str(w.message) for w in caught if "MoBA flash" in str(w.message)]
    assert len(messages) == 1 and "unavailable" in messages[0]
    torch.testing.assert_close(first, second)


def test_double_precision_moba_routes_to_higher_scoring_remote_block():
    model = MultiAttention(AttentionConfig.from_legacy_kwargs(
        attention_type="moba", d_model=8, n_heads=1, dropout=0,
        use_mla=False, moba_block_size=1, moba_topk=2,
    )).double().eval()
    impl = moba_module.MoBAAttentionImpl(model)
    q = torch.ones(1, 1, 3, 8, dtype=torch.float64)
    for best in (0, 1):
        k = q.clone()
        k[:, :, best] += 1e-10
        for mask in (None, torch.zeros(3, 3, dtype=torch.bool)):
            _, weights = impl._reference_moba_attention(q, k, q, mask, None, True, True)
            assert weights[0, 0, -1, best] > 0
            assert weights[0, 0, -1, 1 - best] == 0
