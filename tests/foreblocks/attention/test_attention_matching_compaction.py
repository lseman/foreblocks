import pytest
import torch

from foreblocks.nn.attention.config import AttentionConfig
from foreblocks.nn.attention.multihead import MultiAttention
from foreblocks.nn.transformer import TransformerEncoderLayer


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_multiattention_attention_matching_compacts_cache(dropout):
    attn = MultiAttention(AttentionConfig.from_legacy_kwargs(
        d_model=32,
        n_heads=4,
        dropout=dropout,
        attention_type="standard",
        use_mla=False,
        use_attention_matching_compaction=True,
        attention_matching_trigger_len=8,
        attention_matching_min_keep=4,
        attention_matching_keep_ratio=0.5,
    ))
    attn.eval()

    layer_state = {}
    attn(torch.randn(1, 8, 32), torch.randn(1, 8, 32), torch.randn(1, 8, 32), is_causal=True, layer_state=layer_state)
    out, _, layer_state = attn(
        torch.randn(1, 1, 32),
        torch.randn(1, 1, 32),
        torch.randn(1, 1, 32),
        is_causal=True,
        layer_state=layer_state,
    )

    cache = layer_state["paged_cache"]
    assert out.shape == (1, 1, 32)
    assert cache.get_seq_len(0) < cache.get_logical_seq_len(0)
    assert cache.get_logical_seq_len(0) == 9
    positions = cache.gather_positions_for_seq(0)
    beta = cache.gather_beta_for_seq(0)
    assert positions.numel() == cache.get_seq_len(0)
    assert beta.shape == (cache.Hkv, cache.get_seq_len(0))
    assert torch.all(positions[:-1] <= positions[1:])


def test_transformer_encoder_attention_matching_runs():
    layer = TransformerEncoderLayer(
        d_model=32,
        n_heads=4,
        ff_dim=64,
        dropout=0.0,
        attention_options={
            "attention_matching": True,
            "matching_trigger_len": 8,
            "matching_min_keep": 4,
            "matching_keep_ratio": 0.5,
        },
    )
    layer.eval()

    out, _ = layer(torch.randn(1, 10, 32))
    assert out.shape == (1, 10, 32)
    assert layer._attn_backends["standard"].use_mla is False


def test_compacting_prefill_matches_full_causal_outputs():
    torch.manual_seed(39)
    model = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            dropout=0,
            use_mla=False,
            use_attention_matching_compaction=True,
            attention_matching_trigger_len=6,
            attention_matching_min_keep=3,
            attention_matching_query_budget=2,
        )
    ).eval()
    x = torch.randn(2, 13, 32)
    with torch.inference_mode():
        reference = model(x, is_causal=True)[0]
        state = {}
        actual = model(x, is_causal=True, layer_state=state)[0]
    assert state["paged_cache"].get_seq_len(0) < x.size(1)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)


def test_repeated_compaction_preserves_mass_and_inactive_row():
    from foreblocks.nn.attention.cache.compaction import AttentionMatchingCompactor
    from foreblocks.nn.attention.cache.paged import PagedKVCache

    cache = PagedKVCache(2, 2, 4, block_size=4, max_blocks=8, dtype=torch.float16)
    compactor = AttentionMatchingCompactor(min_keep=2, trigger_len=3, keep_ratio=0.5)
    torch.manual_seed(31)
    values = torch.randn(2, 2, 8, 4).half()
    cache.append(torch.ones_like(values), values)
    q = torch.ones(2, 4, 1, 4).half()
    for _ in range(2):
        compactor.compact_batch(
            cache,
            q,
            torch.tensor([7, 7]),
            2,
            0.5,
            1,
            update_mask=torch.tensor([True, False]),
        )
        beta = cache.gather_beta_for_seq(0).float()
        _, retained_values = cache.gather_kv_for_seq(0)
        torch.testing.assert_close(
            beta.exp().sum(1), torch.full((2,), 8.0), atol=0.01, rtol=0
        )
        estimate = (beta.softmax(-1).unsqueeze(-1) * retained_values.float()).sum(1)
        torch.testing.assert_close(
            estimate, values[0].float().mean(1), atol=0.001, rtol=0
        )
    assert cache.get_seq_len(0) == 2
    torch.testing.assert_close(cache.gather_kv_for_seq(1)[1], values[1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
))])
def test_compactor_selects_tokens_by_transformed_attention_mass(device):
    torch.manual_seed(841)
    model = (
        MultiAttention(
            AttentionConfig.from_legacy_kwargs(
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                dropout=0,
                use_mla=False,
                pos_encoding_type="alibi",
                logit_softcap=0.02,
                use_attention_matching_compaction=True,
                attention_matching_trigger_len=6,
                attention_matching_min_keep=3,
                attention_matching_keep_ratio=0.25,
                attention_matching_query_budget=2,
            )
        )
        .to(device)
        .eval()
    )
    x = torch.randn(2, 16, 32, device=device)
    with torch.inference_mode():
        _, weights, _ = model(x, is_causal=True, need_weights=True)
        state = {}
        model(x, is_causal=True, layer_state=state)
    for b in range(2):
        mass = weights[b, ..., -2:, :].reshape(-1, 16).sum(0)
        expected = mass.topk(4).indices.sort().values
        torch.testing.assert_close(
            state["paged_cache"].gather_positions_for_seq(b), expected
        )
