"""Decoder attention shape and diagnostic contracts."""

import pytest
import torch

from foreblocks.nn.attention.layer import AttentionLayer


@pytest.mark.parametrize("training", [True, False])
def test_dot_and_mha_share_context_but_only_dot_reports_eval_weights(training):
    torch.manual_seed(7)
    dot = AttentionLayer(16, method="dot", nhead=4, n_kv_heads=2, dropout=0).train(
        training
    )
    mha = AttentionLayer(16, method="mha", nhead=4, n_kv_heads=2, dropout=0).train(
        training
    )
    mha.load_state_dict(dot.state_dict())
    query = torch.randn(2, 16)
    memory = torch.randn(2, 5, 16)
    padding = torch.tensor([[False] * 3 + [True] * 2, [True] * 5])

    actual, weights = dot(query, memory, key_padding_mask=padding)
    expected, mha_weights = mha(query, memory, key_padding_mask=padding)
    torch.testing.assert_close(actual, expected)
    assert mha_weights is None
    if training:
        assert weights is None
    else:
        torch.testing.assert_close(weights.sum(-1), torch.tensor([1.0, 0.0]))


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"nhead": 0}, "nhead"),
        ({"n_kv_heads": 0}, "n_kv_heads"),
        ({"n_kv_heads": 3}, "n_kv_heads"),
        ({"method": "multiscale", "num_scales": 0}, "num_scales"),
    ],
)
def test_invalid_decoder_dimensions(kwargs, field):
    with pytest.raises(ValueError, match=field):
        AttentionLayer(16, **kwargs)


@pytest.mark.parametrize(
    "error", ["batch size exceeded", "invalid seed", "invalid shape"]
)
def test_sdpa_retries_only_known_backend_errors(monkeypatch, error):
    layer = AttentionLayer(8, nhead=2).eval()
    q = torch.ones(1, 2, 1, 4)
    mask = torch.ones(1, 2, 1, 1, dtype=torch.bool)
    calls = []

    def attention(q, k, v, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError(error)
        return v

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", attention)
    if error == "invalid shape":
        with pytest.raises(RuntimeError, match=error):
            layer._run_sdpa(q, q, q, mask, False)
        assert len(calls) == 1
    else:
        assert layer._run_sdpa(q, q, q, mask, False) is q
        assert len(calls) == 2
        for options in calls:
            assert options["attn_mask"] is mask
            assert options["dropout_p"] == 0
            assert not options["enable_gqa"]
