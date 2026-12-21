import pytest
import torch

from foreblocks.nn.attention.cache import KVCacheProtocol
from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.config import (
    AttentionConfig,
)
from foreblocks.nn.attention.execution.backends import (
    ATTENTION_BACKENDS,
    register_attention_backend,
)
from foreblocks.nn.attention.multihead import MultiAttention
from foreblocks.nn.attention.preparation.masking import build_attention_mask
from foreblocks.nn.routing.gateskip import BudgetScheduler
from foreblocks.nn.routing.mod import MoDBudgetScheduler
from foreblocks.nn.transformer import (
    GenerationConfig,
    TransformerConfig,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from foreblocks.nn.transformer.decoder import TransformerDecoder
from foreblocks.nn.transformer.layers.decoder import TransformerDecoderLayer
from foreblocks.nn.transformer.runtime.outputs import (
    TransformerDecoderOutput,
    TransformerEncoderOutput,
)
from foreblocks.nn.transformer.runtime.residual_state import (
    AttentionResidualState,
    append_attention_residual_update,
    init_attention_residual_state,
)
from foreblocks.nn.transformer.runtime.routing import (
    scatter_mixture_of_depths_output,
)
from foreblocks.nn.transformer.runtime.state import (
    AttentionCacheState,
    DecoderLayerState,
    DecoderState,
)


def _optimizer_param_ids(optimizer: torch.optim.Optimizer) -> set[int]:
    return {id(param) for group in optimizer.param_groups for param in group["params"]}


def test_decoder_state_coerce_is_the_single_mapping_boundary():
    state = DecoderState.coerce(
        {"layers": [{"self_attn": {"cache_position": torch.tensor([2])}}]},
        num_layers=1,
    )

    assert isinstance(state, DecoderState)
    assert isinstance(state.layers[0], DecoderLayerState)
    assert isinstance(state.layers[0].self_attention, AttentionCacheState)
    assert DecoderState.coerce(None, num_layers=1) is None


def test_attention_residual_state_uses_typed_mutable_storage():
    initial = torch.ones(1, 2, 3)
    state = init_attention_residual_state(initial, "full", block_size=2)

    append_attention_residual_update(state, 2 * initial)

    assert isinstance(state, AttentionResidualState)
    torch.testing.assert_close(state.current, 3 * initial)
    assert len(state.history) == 2


@pytest.mark.parametrize("use_expert_choice", [True, False])
def test_vectorized_mod_scatter_matches_rowwise_reference(use_expert_choice):
    torch.manual_seed(9)
    x_base = torch.randn(3, 6, 4)
    indices = torch.tensor([[4, 1, 0], [3, 5, 2], [1, 0, 4]])
    slot_mask = torch.tensor(
        [[True, True, False], [False, False, False], [True, False, True]]
    )
    x_routed_in = torch.randn(3, 3, 4)
    x_routed_out = torch.randn(3, 3, 4)
    logits = torch.randn(3, 3)
    expected = x_base.clone()
    for batch_idx in range(expected.size(0)):
        valid = slot_mask[batch_idx]
        token_idx = indices[batch_idx, valid]
        if use_expert_choice:
            expected[batch_idx, token_idx] = x_routed_out[batch_idx, valid]
        else:
            delta = x_routed_out[batch_idx, valid] - x_routed_in[batch_idx, valid]
            scale = torch.sigmoid(logits[batch_idx, valid]).unsqueeze(-1)
            expected[batch_idx, token_idx] = (
                x_base[batch_idx, token_idx] + scale * delta
            )

    actual = scatter_mixture_of_depths_output(
        x_base,
        x_routed_in,
        x_routed_out,
        indices,
        slot_mask,
        logits,
        use_expert_choice=use_expert_choice,
    )

    torch.testing.assert_close(actual, expected)


def test_transformer_schedulers_do_not_step_during_eval():
    gate_scheduler = BudgetScheduler(b_start=1.0, b_end=0.5, total_steps=10)

    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        residual="gateskip",
        gate_budget=0.8,
    )
    model.gate_scheduler = gate_scheduler

    x = torch.randn(2, 6, 2)

    model.eval()
    with torch.no_grad():
        _ = model(x)

    assert gate_scheduler._step == 0


def test_transformer_gate_scheduler_steps_during_training():
    gate_scheduler = BudgetScheduler(b_start=1.0, b_end=0.5, total_steps=10)

    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
    )
    model.gate_scheduler = gate_scheduler

    x = torch.randn(2, 6, 2)

    model.train()
    _ = model(x)

    assert gate_scheduler._step == 1


def test_transformer_mod_scheduler_steps_only_during_training():
    mod_scheduler = MoDBudgetScheduler(num_layers=1, total_steps=10)

    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        residual="mod",
        mod_scheduler=mod_scheduler,
    )

    x = torch.randn(2, 6, 2)

    model.eval()
    with torch.no_grad():
        _ = model(x)
    assert mod_scheduler._step == 0

    model.train()
    _ = model(x)
    assert mod_scheduler._step == 1


@pytest.mark.parametrize("role", ["encoder", "decoder"])
def test_mod_routing_preserves_sequence_length(role):
    # Routed tokens must be scattered back; skipped tokens pass through.
    common = dict(
        d_model=8,
        n_heads=2,
        num_layers=3,
        ff_dim=16,
        residual="mod",
        mod_scheduler=MoDBudgetScheduler(num_layers=3, start_keep=0.5, end_keep=0.5),
    )
    x = torch.randn(2, 16, 2)
    if role == "encoder":
        model = TransformerEncoder(input_size=2, patching="none", **common)
        out = model(x, output_hidden_states=True)
    else:
        model = TransformerDecoder(input_size=2, output_size=8, **common)
        out = model(x, torch.randn(2, 5, 8), output_hidden_states=True)

    assert out.last_hidden_state.shape == (2, 16, 8)
    assert all(state.shape[1] == 16 for state in out.hidden_states)


@pytest.mark.parametrize("role", ["encoder", "decoder"])
def test_mod_with_every_token_routed_matches_the_dense_stack(role):
    # Each routed layer must see the previous layer's output, not the input.
    common = dict(input_size=2, d_model=8, n_heads=2, num_layers=3, dropout=0.0)
    if role == "encoder":
        cls, common["patching"] = TransformerEncoder, "none"
        inputs = (torch.randn(2, 6, 2),)
    else:
        cls, common["output_size"] = TransformerDecoder, 8
        inputs = (torch.randn(2, 6, 2), torch.randn(2, 4, 8))
    routed = cls(
        **common, residual="mod", mod_scheduler=MoDBudgetScheduler(3, 1.0, 1.0)
    ).eval()
    dense = cls(**common).eval()
    unexpected = dense.load_state_dict(
        routed.state_dict(), strict=False
    ).unexpected_keys
    assert all(key.startswith("mod_routers.") for key in unexpected)
    with torch.no_grad():
        torch.testing.assert_close(
            routed(*inputs).last_hidden_state, dense(*inputs).last_hidden_state
        )


def test_transformer_attention_params_are_optimizer_visible_before_forward():
    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before_param_count = len(list(model.parameters()))

    _ = model(torch.randn(2, 6, 2))

    assert len(list(model.parameters())) == before_param_count
    assert {id(p) for p in model.parameters()} <= _optimizer_param_ids(optimizer)


def test_shared_hybrid_attention_materializes_configured_backends():
    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=2,
        ff_dim=16,
        attention="linear",
        attention_pattern="hybrid",
        share_layers=True,
        patching="none",
    )
    layer = model.shared_layer

    assert layer is not None
    assert layer._attn_backends.get("linear") is not None
    assert layer._attn_backends.get("standard") is not None

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    assert {id(p) for p in model.parameters()} <= _optimizer_param_ids(optimizer)

    for backend in ("linear", "standard"):
        layer.set_layer_attention_type(backend)
        weight = next(p for p in layer._self_attn().parameters() if p.ndim == 2)
        before = weight.detach().clone()
        optimizer.zero_grad()
        output, _ = layer(torch.randn(2, 6, 8))
        output.square().mean().backward()
        assert weight.grad is not None and weight.grad.abs().sum() > 0
        optimizer.step()
        assert not torch.equal(weight, before)


@pytest.mark.parametrize(
    "options",
    [
        {"routing_mode": "expert_choice", "expert_choice_tokens_per_expert": 1},
        {"moe_capacity_pruning": True, "moe_capacity_factor": 0.25},
    ],
)
def test_causal_moe_decoder_preserves_prefix(options):
    torch.manual_seed(32)
    layer = TransformerDecoderLayer(
        d_model=16,
        n_heads=2,
        dropout=0.0,
        moe_experts=2,
        moe_top_k=1,
        moe_options=options,
    ).eval()
    assert layer.feed_forward.block.routing_mode == "token_choice"
    assert not layer.feed_forward.block.moe_capacity_pruning
    x = torch.randn(2, 12, 16)
    altered = x.clone()
    altered[:, 6:] = torch.randn_like(altered[:, 6:]) * 5
    memory = torch.randn_like(x)
    with torch.no_grad():
        expected = layer(x, memory)[0]
        actual = layer(altered, memory)[0]
    torch.testing.assert_close(actual[:, :6], expected[:, :6])


def test_standalone_encoder_layer_materializes_selected_attention():
    layer = TransformerEncoderLayer(
        d_model=8,
        n_heads=2,
        ff_dim=16,
        attention="linear",
    )

    assert layer._attn_backends.get("linear") is not None
    assert layer._attn_backends.get("standard") is None


def test_sdpa_backend_matches_eager_with_gqa_and_padding():
    common = dict(
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
        dropout=0.0,
        attention_type="standard",
        pos_encoding_type="sinusoidal",
        use_mla=False,
        use_paged_cache=False,
    )
    eager = MultiAttention(
        AttentionConfig.from_legacy_kwargs(**common, attn_implementation="eager")
    ).eval()
    sdpa = MultiAttention(
        AttentionConfig.from_legacy_kwargs(**common, attn_implementation="sdpa")
    ).eval()
    sdpa.load_state_dict(eager.state_dict())
    x = torch.randn(2, 6, 16)
    padding = torch.tensor([[False, False, False, False, True, True], [False] * 6])

    eager_out, _, _ = eager(x, key_padding_mask=padding, is_causal=True)
    sdpa_out, _, _ = sdpa(x, key_padding_mask=padding, is_causal=True)

    torch.testing.assert_close(sdpa_out, eager_out, rtol=1e-5, atol=1e-6)


def test_sinusoidal_encoder_respects_disabled_dropout_in_training():
    model = TransformerEncoder(
        input_size=2, d_model=8, n_heads=2, num_layers=1, ff_dim=16,
        patching="none", position="sinusoidal", dropout=0.0,
    ).train()
    inputs = torch.randn(2, 5, 2)
    first = model(inputs, return_dict=True).last_hidden_state
    second = model(inputs, return_dict=True).last_hidden_state
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_encoder_structured_output_and_hidden_states():
    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=2,
        ff_dim=16,
        patching="none",
    ).eval()
    result = model(
        torch.randn(2, 5, 2),
        output_hidden_states=True,
        return_dict=True,
    )
    assert isinstance(result, TransformerEncoderOutput)
    assert result.last_hidden_state.shape == (2, 5, 8)
    assert result.hidden_states is not None
    assert len(result.hidden_states) == 3


def test_encoder_propagates_padding_mask_to_moe_router():
    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        moe_experts=4,
        moe_top_k=2,
    ).eval()
    padding = torch.tensor([[False, False, True, True], [False, True, False, True]])
    result = model(
        torch.randn(2, 4, 2),
        src_key_padding_mask=padding,
        return_dict=True,
    )
    layer = model.layers[0]
    state = layer.feed_forward.block.last_routing_state
    assert isinstance(result, TransformerEncoderOutput)
    assert state is not None
    assert state.logits.size(0) == int((~padding).sum())


def test_decoder_structured_output_carries_incremental_state():
    decoder = TransformerDecoder(
        input_size=2,
        output_size=3,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
    ).eval()
    result = decoder(
        torch.randn(2, 3, 2),
        torch.randn(2, 4, 8),
        incremental_state={},
        return_incremental_state=True,
        output_hidden_states=True,
        return_dict=True,
    )
    assert isinstance(result, TransformerDecoderOutput)
    assert result.last_hidden_state.shape == (2, 3, 3)
    assert result.hidden_states is not None
    assert len(result.hidden_states) == 2
    assert result.past_key_values is not None
    assert len(result.past_key_values["layers"]) == 1


def test_depth_scaled_initialization_targets_residual_outputs():
    model = TransformerEncoder(
        input_size=16,
        d_model=64,
        n_heads=4,
        num_layers=4,
        ff_dim=128,
        patching="none",
        init_std=0.04,
        depth_scaled_init=True,
    )
    layer = model.layers[0]
    attention = layer._attn_backends.get("standard")
    expected = 0.04 / (2.0 * 4) ** 0.5
    assert attention is not None
    assert attention.q_proj.weight.std().item() == pytest.approx(0.04, rel=0.15)
    assert attention.out_proj[2].weight.std().item() == pytest.approx(
        expected, rel=0.15
    )


def test_decoder_specific_modules_use_transformer_initialization():
    decoder = TransformerDecoder(
        input_size=2,
        output_size=3,
        d_model=64,
        n_heads=4,
        num_layers=1,
        ff_dim=128,
        patching="none",
        time_encoding=True,
        init_std=0.03,
    )

    assert decoder.output_projection.weight.std().item() == pytest.approx(0.03, rel=0.2)
    assert torch.count_nonzero(decoder.output_projection.bias) == 0


def test_encoder_channel_patch_modules_use_transformer_initialization():
    encoder = TransformerEncoder(
        input_size=3,
        d_model=64,
        n_heads=4,
        num_layers=1,
        ff_dim=128,
        patching="channel",
        patch_len=8,
        init_std=0.03,
    )

    assert encoder.channel_patch_embed.weight.std().item() == pytest.approx(
        0.03, rel=0.2
    )
    assert encoder.channel_fuse.weight.std().item() == pytest.approx(0.03, rel=0.2)
    assert torch.count_nonzero(encoder.channel_patch_embed.bias) == 0
    assert torch.count_nonzero(encoder.channel_fuse.bias) == 0


def test_transformer_config_rejects_invalid_settings_early():
    with pytest.raises(ValueError, match="variate_attention is incompatible"):
        TransformerConfig(variate_attention=True, residual="gateskip")
    with pytest.raises(ValueError, match="residual must be one of"):
        TransformerConfig(residual="gateksip")
    with pytest.raises(ValueError, match="unknown attention 'hybrid_linear'"):
        TransformerConfig(attention="hybrid_linear")
    with pytest.raises(ValueError, match="unknown attention_options: qk_nrom"):
        TransformerConfig(attention_options={"qk_nrom": True})
    with pytest.raises(TypeError, match="use_gateskip"):
        TransformerConfig(use_gateskip=True)


def test_incremental_decoder_returns_typed_mapping_compatible_state():
    decoder = TransformerDecoder(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        dropout=0.0,
    ).eval()
    result = decoder(
        torch.randn(1, 2, 2),
        torch.randn(1, 3, 8),
        incremental_state={},
        return_incremental_state=True,
        return_dict=True,
    )
    assert isinstance(result.past_key_values, DecoderState)
    assert result.past_key_values.layers[0].self_attention is not None


def test_static_cache_incremental_decode_matches_full_decode_last_token():
    torch.manual_seed(7)
    decoder = TransformerDecoder(
        input_size=2,
        output_size=3,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        kv_cache="static",
        max_seq_len=8,
        dropout=0.0,
    ).eval()
    memory = torch.randn(1, 4, 8)
    prefix = torch.randn(1, 3, 2)
    next_token = torch.randn(1, 1, 2)

    full = decoder(torch.cat([prefix, next_token], dim=1), memory)
    first = decoder(
        prefix,
        memory,
        return_incremental_state=True,
        return_dict=True,
    )
    second = decoder(
        next_token,
        memory,
        incremental_state=first.past_key_values,
        return_incremental_state=True,
        return_dict=True,
    )

    cache = second.past_key_values["layers"][0]["self_attn"]["static_cache"]
    assert cache.is_compileable
    assert cache.get_seq_length() == 4
    torch.testing.assert_close(
        second.last_hidden_state[:, -1],
        full.last_hidden_state[:, -1],
        rtol=1e-4,
        atol=1e-5,
    )


def test_structured_output_collects_router_states():
    model = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=2,
        ff_dim=16,
        patching="none",
        moe_experts=4,
        moe_top_k=2,
    ).eval()
    result = model(torch.randn(1, 4, 2), return_dict=True)
    assert result.router_states is not None
    assert len(result.router_states) == 2


def test_static_cache_update_is_fullgraph_compileable():
    cache = StaticKVCache(1, 2, 8, 4, device="cpu", dtype=torch.float32)

    def update_cache(k, v):
        cached_k, cached_v = cache.update(k, v)
        return cached_k + cached_v

    compiled = torch.compile(update_cache, backend="eager", fullgraph=True)
    x = torch.randn(1, 2, 1, 4)
    result = compiled(x, x)
    assert result.shape == (1, 2, 8, 4)
    assert cache.get_seq_length() == 1


def test_standard_attention_dispatches_prefill_and_decode(monkeypatch):
    attention = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            d_model=8,
            n_heads=2,
            dropout=0.0,
            use_mla=False,
            use_paged_cache=True,
        )
    ).eval()
    calls = {"prefill": 0, "decode": 0}
    original_prefill = attention.impl.prefill
    original_decode = attention.impl.decode

    def prefill(*args, **kwargs):
        calls["prefill"] += 1
        return original_prefill(*args, **kwargs)

    def decode(*args, **kwargs):
        calls["decode"] += 1
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(attention.impl, "prefill", prefill)
    monkeypatch.setattr(attention.impl, "decode", decode)
    x = torch.randn(1, 2, 8)
    attention(x, is_causal=True)
    static = StaticKVCache(1, 2, 4, 4, device="cpu", dtype=x.dtype)
    attention(x[:, :1], is_causal=True, layer_state={"static_cache": static})
    assert calls == {"prefill": 1, "decode": 1}


def test_structured_outputs_capture_attention_weights_on_request():
    encoder = TransformerEncoder(
        input_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        dropout=0.0,
    ).eval()
    result = encoder(
        torch.randn(1, 4, 2),
        output_attentions=True,
        return_dict=True,
    )
    assert result.attentions is not None
    assert result.attentions[0].shape == (1, 2, 4, 4)


def test_static_cache_supports_per_sequence_cache_positions():
    cache = StaticKVCache(2, 1, 6, 2, device="cpu", dtype=torch.float32)
    values = torch.arange(8, dtype=torch.float32).view(2, 1, 2, 2)
    cache.update(values, values, torch.tensor([[0, 1], [2, 3]]))
    assert cache.get_seq_lengths().tolist() == [2, 4]
    torch.testing.assert_close(cache.keys[1, :, 2:4], values[1])


def test_cache_aware_mask_uses_explicit_query_positions():
    q = torch.zeros(2, 1, 1, 4)
    mask = build_attention_mask(
        query=q,
        key_length=5,
        is_causal=True,
        cache_position=torch.tensor([[1], [3]]),
        key_lengths=torch.tensor([2, 4]),
    )
    assert mask[:, 0, 0].tolist() == [
        [False, False, True, True, True],
        [False, False, False, False, True],
    ]


def test_custom_attention_backend_registry_executes_runner():
    calls = []

    def runner(q, k, v, **kwargs):
        calls.append(kwargs["attention_mask"])
        return torch.zeros_like(q)

    register_attention_backend(
        "test_backend", runner, mask_builder=build_attention_mask
    )
    attention = MultiAttention(
        AttentionConfig.from_legacy_kwargs(
            d_model=8, n_heads=2, dropout=0.0, attn_implementation="test_backend"
        )
    ).eval()
    output, _, _ = attention(torch.randn(1, 2, 8), is_causal=True)
    assert output.shape == (1, 2, 8)
    assert calls[0].shape == (1, 2, 2, 2)


def test_decoder_generate_reuses_static_cache():
    decoder = TransformerDecoder(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        kv_cache="static",
        max_seq_len=8,
        dropout=0.0,
    ).eval()
    generated = decoder.generate(
        torch.randn(1, 2, 2), torch.randn(1, 3, 8), 3, return_dict=True
    )
    assert generated.sequences.shape == (1, 3, 2)
    cache = generated.past_key_values["layers"][0]["self_attn"]["static_cache"]
    assert cache.get_seq_length() == 4


def test_static_cache_selectively_advances_batch_rows():
    cache = StaticKVCache(2, 1, 5, 2, device="cpu", dtype=torch.float32)
    first = torch.ones(2, 1, 1, 2)
    cache.update(first, first)
    before = cache.keys[1].clone()
    second = torch.full_like(first, 2.0)
    cache.update(second, second, update_mask=torch.tensor([True, False]))
    assert cache.get_seq_lengths().tolist() == [2, 1]
    torch.testing.assert_close(cache.keys[1], before)


def test_static_cache_conforms_to_public_protocol():
    cache = StaticKVCache(1, 1, 4, 2, device="cpu", dtype=torch.float32)
    assert isinstance(cache, KVCacheProtocol)


def test_attention_backend_exposes_capabilities():
    sdpa = ATTENTION_BACKENDS.get("sdpa")
    assert sdpa.supports("gqa")
    assert not sdpa.supports("attention_weights")
    assert sdpa.supports_compile


def test_decoder_prefill_and_decode_entry_points():
    decoder = TransformerDecoder(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        kv_cache="static",
        max_seq_len=8,
        dropout=0.0,
    ).eval()
    memory = torch.randn(2, 3, 8)
    prefix = torch.randn(2, 2, 2)
    _, state = decoder.prefill(prefix, memory)
    output, state = decoder.decode(
        torch.randn(2, 1, 2),
        memory,
        state,
        cache_update_mask=torch.tensor([True, False]),
    )
    cache = state["layers"][0]["self_attn"]["static_cache"]
    assert output.shape == (2, 1, 2)
    assert cache.get_seq_lengths().tolist() == [3, 2]
    assert callable(decoder.compile_prefill(backend="eager"))
    assert callable(decoder.compile_decode(backend="eager"))


def _small_static_decoder(cache_kind="static"):
    return TransformerDecoder(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        kv_cache=cache_kind,
        max_seq_len=12,
        dropout=0.0,
    ).eval()


def test_decoder_cache_snapshot_and_resume():
    decoder = _small_static_decoder()
    memory = torch.randn(1, 3, 8)
    _, state = decoder.prefill(torch.randn(1, 2, 2), memory)
    restored = decoder.load_cache_state_dict(decoder.offload_cache(state))
    cache = restored["layers"][0]["self_attn"]["static_cache"]
    assert cache.get_seq_length() == 2
    output, restored = decoder.decode(torch.randn(1, 1, 2), memory, restored)
    assert output.shape == (1, 1, 2)
    assert cache.get_seq_length() == 3


def test_speculative_decode_rolls_back_rejected_suffix():
    decoder = _small_static_decoder()
    memory = torch.randn(1, 3, 8)
    _, state = decoder.prefill(torch.randn(1, 2, 2), memory)
    output, state, accepted = decoder.speculative_decode(
        torch.randn(1, 3, 2),
        memory,
        state,
        verifier_fn=lambda output, draft: 1,
    )
    cache = state["layers"][0]["self_attn"]["static_cache"]
    assert accepted == 1
    assert output.shape[1] == 1
    assert cache.get_seq_length() == 3


def test_generic_beam_search_reorders_static_cache():
    decoder = _small_static_decoder()

    def proposals(prediction, step):
        base = prediction[:, 0]
        values = torch.stack([base, base + 0.1], dim=1)
        scores = prediction.new_tensor([0.0, -0.5]).expand(base.size(0), -1)
        return values, scores

    sequences, scores, state = decoder.beam_search(
        torch.randn(1, 2, 2), torch.randn(1, 3, 8), 2, 2, proposals
    )
    assert sequences.shape == (1, 2, 2)
    assert scores.shape == (1,)
    cache = state["layers"][0]["self_attn"]["static_cache"]
    assert cache.keys.size(0) == 2


def test_layers_read_every_setting_from_the_config():
    config = TransformerConfig(
        d_model=8,
        n_heads=2,
        num_layers=1,
        norm_eps=1e-6,
        frequency_modes=7,
        swiglu=False,
        residual="gateskip",
        gate_aux_weight=0.25,
        init_std=0.01,
    )
    model = TransformerEncoder(config)
    layer = model._get_layer(0)

    assert model.config is config
    assert layer.config is config
    assert layer.config.attention_config().variant.frequency_modes == 7
    assert layer.gate_attn is not None and layer.mhc_conn_attn is None
    assert type(layer.feed_forward.block).__name__ == "_StandardFeedForwardBlock"


@pytest.mark.parametrize("residual", ["mhc", "attention"])
def test_checkpointing_rejects_stateful_residual_policies(residual):
    with pytest.raises(ValueError, match="gradient_checkpointing is incompatible"):
        TransformerConfig(
            d_model=8,
            n_heads=2,
            num_layers=1,
            gradient_checkpointing=True,
            residual=residual,
        )


def test_generation_config_is_separate_from_decoder_config():
    config = TransformerConfig(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
    )
    decoder = TransformerDecoder(config).eval()
    result = decoder.generate(
        torch.randn(1, 1, 2),
        torch.randn(1, 3, 8),
        generation_config=GenerationConfig(max_new_tokens=2),
    )

    assert result.sequences.shape == (1, 2, 2)


@pytest.mark.parametrize("accepted", [0, 1, 3])
@pytest.mark.parametrize("cache_kind", ["static", "paged", "dynamic"])
@torch.no_grad()
def test_speculative_decode_preserves_per_sequence_lengths_and_continuation(
    accepted, cache_kind
):
    decoder = _small_static_decoder(cache_kind)
    memory = torch.randn(2, 3, 8)
    _, state = decoder.forward_one_step(torch.randn(2, 2, 2), memory)
    _, state = decoder.decode(
        torch.randn(2, 1, 2),
        memory,
        state,
        cache_update_mask=torch.tensor([True, False]),
    )
    start_decoded_length = state.decoded_length
    reference = decoder.load_cache_state_dict(decoder.offload_cache(state))
    draft = torch.randn(2, 3, 2)
    if accepted:
        _, reference = decoder.forward_multi_step(
            draft[:, :accepted], memory, reference
        )
    _, state, actual_accepted = decoder.speculative_decode(
        draft,
        memory,
        state,
        verifier_fn=lambda output, tokens: accepted,
    )
    assert actual_accepted == accepted
    if cache_kind != "dynamic":
        assert state.layers[0].self_attention.cache.get_seq_lengths().tolist() == [
            3 + accepted,
            2 + accepted,
        ]
    assert state.decoded_length == start_decoded_length + accepted
    next_token = torch.randn(2, 1, 2)
    actual, _ = decoder.decode(next_token, memory, state)
    expected, _ = decoder.decode(next_token, memory, reference)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("backend", ["standard", "linear"])
def test_decoder_implicit_causality_matches_explicit_mask(backend, monkeypatch):
    torch.manual_seed(44)
    model = (
        TransformerDecoder(
            input_size=8,
            output_size=8,
            d_model=16,
            n_heads=2,
            num_layers=1,
            ff_dim=32,
            dropout=0,
            attention=backend,
            patching="none",
        )
        .double()
        .eval()
    )
    x = torch.randn(2, 17, 8, dtype=torch.float64, requires_grad=True)
    memory = torch.randn(2, 7, 16, dtype=x.dtype, requires_grad=True)
    mask = torch.ones(17, 17, dtype=torch.bool).triu(1)
    ref = model(x, memory, tgt_mask=mask).last_hidden_state

    def unexpected_mask(*args, **kwargs):
        pytest.fail("decoder allocated an implicit causal mask")

    monkeypatch.setattr(model, "_generate_causal_mask", unexpected_mask)
    actual = model(x, memory).last_hidden_state
    torch.testing.assert_close(actual, ref)
    upstream = torch.randn_like(ref)
    for a, b in zip(
        torch.autograd.grad(actual, (x, memory), upstream),
        torch.autograd.grad(ref, (x, memory), upstream),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("name", ["gdn2", "gated_deltanet2"])
def test_gdn2_transformer_training_and_cached_decode(name):
    torch.manual_seed(85)
    settings = dict(
        input_size=2,
        d_model=16,
        n_heads=2,
        num_layers=1,
        ff_dim=32,
        dropout=0,
        patching="none",
        attention=name,
        position="rope",
        rope_scaling="linear",
        rope_scaling_factor=2,
    )
    encoder = TransformerEncoder(**settings)
    decoder = TransformerDecoder(**settings, output_size=3, informer=False)
    x = torch.randn(2, 8, 2)
    memory = encoder(x).last_hidden_state
    full = decoder(x, memory).last_hidden_state
    full.square().mean().backward()
    for model in (encoder, decoder):
        backend = model.layers[0]._self_attn()
        for projection in (backend.b_proj, backend.w_proj):
            assert torch.isfinite(projection.weight.grad).all()
            assert projection.weight.grad.abs().max() > 0
    decoder.eval()
    with torch.no_grad():
        prefix = decoder(x[:, :5], memory, return_incremental_state=True)
        suffix = decoder(
            x[:, 5:],
            memory,
            incremental_state=prefix.past_key_values,
            return_incremental_state=True,
        )
    torch.testing.assert_close(
        suffix.last_hidden_state, full[:, 5:], atol=1e-5, rtol=1e-4
    )
    assert suffix.past_key_values["layers"][0]["self_attn"]["gdn2_position"] == 8


@pytest.mark.parametrize(
    ("backend", "state_key"), [("gdn2", "gdn2_state"), ("gated_delta", "gdn_state")]
)
def test_gated_delta_bfloat16_decoder_retains_float_memory(backend, state_key):
    torch.manual_seed(29)
    decoder = (
        TransformerDecoder(
            input_size=2,
            output_size=3,
            d_model=16,
            n_heads=2,
            num_layers=1,
            ff_dim=32,
            dropout=0,
            patching="none",
            attention=backend,
            informer=False,
        )
        .to(torch.bfloat16)
        .eval()
    )
    x = torch.randn(2, 80, 2, dtype=torch.bfloat16)
    memory = torch.randn(2, 7, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        full = decoder(x, memory, return_incremental_state=True)
        state = None
        parts = []
        for part in x.split([65, 8, 6, 1], dim=1):
            result = decoder(
                part, memory, incremental_state=state, return_incremental_state=True
            )
            state = result.past_key_values
            parts.append(result.last_hidden_state)
        cached = state["layers"][0]["self_attn"][state_key]
        expected = full.past_key_values["layers"][0]["self_attn"][state_key]
    assert cached.dtype == expected.dtype == torch.float32
    torch.testing.assert_close(cached, expected, atol=2e-4, rtol=2e-3)
    torch.testing.assert_close(
        torch.cat(parts, dim=1), full.last_hidden_state, atol=0.016, rtol=0.016
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("cache", ["dynamic", "static", "paged"])
@pytest.mark.parametrize("chunk", [1, 2])
def test_cached_decoder_preserves_explicit_history_mask(device, cache, chunk):
    torch.manual_seed(41)
    model = (
        TransformerDecoder(
            input_size=8,
            output_size=8,
            d_model=16,
            n_heads=2,
            num_layers=1,
            ff_dim=32,
            dropout=0,
            patching="none",
            informer=False,
            kv_cache=cache,
            max_seq_len=12,
        )
        .to(device)
        .eval()
    )
    x = torch.randn(2, 5, 8, device=device)
    memory = torch.randn(2, 3, 16, device=device)
    mask = torch.zeros(2, 5, 5, dtype=torch.bool, device=device)
    mask[0, -chunk:, :2] = True
    mask[1, -chunk:, 1:3] = True
    with torch.no_grad():
        expected = model(x, memory, tgt_mask=mask).last_hidden_state[:, -chunk:]
        prefix = model(x[:, :-chunk], memory, return_incremental_state=True)
        actual = model(
            x[:, -chunk:],
            memory,
            incremental_state=prefix.past_key_values,
            tgt_mask=mask[:, -chunk:],
        ).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("cache_kind", ["static", "paged", "dynamic"])
def test_resumed_row_uses_its_own_learnable_position(cache_kind):
    torch.manual_seed(23)
    decoder = TransformerDecoder(
        input_size=2,
        output_size=2,
        d_model=8,
        n_heads=2,
        num_layers=1,
        ff_dim=16,
        patching="none",
        informer=False,
        kv_cache=cache_kind,
        position="learnable",
        max_seq_len=8,
        dropout=0.0,
    ).eval()
    x = torch.randn(2, 5, 2)
    memory = torch.randn(2, 3, 8)
    with torch.no_grad():
        _, state = decoder.prefill(x[:, :2], memory)
        assert state.decoded_length == 2
        _, state = decoder.decode(
            x[:, 2:4], memory, state, cache_update_mask=torch.tensor([True, False])
        )
        assert state.decoded_length == 4
        row = state.layers[0].self_attention
        lengths = row.cache.get_seq_lengths() if row.cache is not None else row["dynamic_lengths"]
        assert lengths.tolist() == [4, 2]
        actual, state = decoder.decode(x[:, 4:], memory, state)
        assert state.decoded_length == 5
        for b, seq in enumerate((x[0:1], x[1:2, [0, 1, 4]])):
            expected = decoder(seq, memory[b : b + 1]).last_hidden_state
            torch.testing.assert_close(
                actual[b : b + 1], expected[:, -1:], atol=1e-6, rtol=1e-5
            )


def test_learnable_positions_train_after_inference_prefill():
    from foreblocks.nn.embeddings.learnable_positional_encoding import (
        LearnablePositionalEncoding,
    )

    encoder = LearnablePositionalEncoding(
        8, max_len=12, dropout=0, use_layer_norm=False
    )
    x = torch.zeros(2, 4, 8)
    with torch.inference_mode():
        encoder(x)
    encoder(x).sum().backward()
    torch.testing.assert_close(
        encoder.pe.grad[:4], torch.full_like(encoder.pe[:4], 2) * encoder.scale
    )
    assert encoder.pe.grad[4:].count_nonzero() == 0


@pytest.mark.parametrize("accepted", [0, 1, 3])
@pytest.mark.parametrize("backend", ["gdn2", "gated_delta"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_speculative_recurrent_continuation(backend, accepted, device):
    torch.manual_seed(18)
    model = (
        TransformerDecoder(
            input_size=8,
            output_size=8,
            d_model=16,
            n_heads=2,
            num_layers=1,
            ff_dim=32,
            dropout=0,
            attention=backend,
            patching="none",
            informer=False,
        )
        .to(device)
        .eval()
    )
    x = torch.randn(2, 7, 8, device=device)
    memory = torch.randn(2, 3, 16, device=device)
    _, state = model.prefill(x[:, :3], memory)
    ref = model.load_cache_state_dict(model.offload_cache(state))
    draft = x[:, 3:6]
    mask = torch.tensor([[False, True, False], [False, False, True]], device=device)
    output, state, count = model.speculative_decode(
        draft, memory, state, verifier_fn=lambda *_: accepted, tgt_key_padding_mask=mask
    )
    assert count == accepted and state.decoded_length == 3 + accepted
    if accepted:
        expected, ref = model.decode(
            draft[:, :accepted], memory, ref, tgt_key_padding_mask=mask[:, :accepted]
        )
        torch.testing.assert_close(output, expected)
    actual, _ = model.decode(x[:, 6:], memory, state)
    expected, _ = model.decode(x[:, 6:], memory, ref)
    torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_rejected_speculative_overwrite_leaves_original_slots_intact():
    torch.manual_seed(8)
    model = _small_static_decoder()
    x, memory = torch.randn(1, 5, 2), torch.randn(1, 2, 8)
    _, state = model.prefill(x[:, :3], memory)
    cache = state.layers[0].self_attention.cache
    keys = cache.keys.clone()
    values = cache.values.clone()
    _, restored, count = model.speculative_decode(
        x[:, 3:],
        memory,
        dict(state),
        cache_position=torch.tensor([0, 1]),
        verifier_fn=lambda *_: 0,
    )
    assert count == 0
    assert restored.decoded_length == 3
    torch.testing.assert_close(cache.keys, keys)
    torch.testing.assert_close(cache.values, values)


@pytest.mark.parametrize("cache_kind", ["static", "paged", "dynamic"])
@torch.no_grad()
def test_failed_speculative_verifier_allows_retry(cache_kind):
    model = _small_static_decoder(cache_kind)
    x, memory = torch.randn(1, 5, 2), torch.randn(1, 2, 8)
    _, state = model.prefill(x[:, :2], memory)
    ref = model.load_cache_state_dict(model.offload_cache(state))

    def fail(*_):
        raise RuntimeError("verifier failed")

    with pytest.raises(RuntimeError, match="verifier failed"):
        model.speculative_decode(x[:, 2:], memory, state, verifier_fn=fail)
    assert state.decoded_length == ref.decoded_length
    actual, _ = model.decode(x[:, 2:], memory, state)
    expected, _ = model.decode(x[:, 2:], memory, ref)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "backend", ["gdn2", "gated_delta", "linear", "pgdn", "gla", "deltanet", "kimi"]
)
@torch.no_grad()
def test_inactive_recurrent_row_resumes_independently(backend):
    torch.manual_seed(53)
    model = TransformerDecoder(
        input_size=8,
        output_size=8,
        d_model=16,
        n_heads=2,
        num_layers=1,
        ff_dim=32,
        dropout=0,
        attention=backend,
        patching="none",
        informer=False,
    ).eval()
    x, memory = torch.randn(2, 6, 8), torch.randn(2, 3, 16)
    _, state = model.prefill(x[:, :2], memory)
    _, state = model.decode(
        x[:, 2:4], memory, state, cache_update_mask=torch.tensor([True, False])
    )
    actual, _ = model.decode(x[:, 4:], memory, state)
    for row, seq in enumerate((x[:1], x[1:, [0, 1, 4, 5]])):
        expected = model(seq, memory[row : row + 1]).last_hidden_state[:, -2:]
        torch.testing.assert_close(
            actual[row : row + 1], expected, rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("cache_kind", ["static", "dynamic"])
@torch.no_grad()
def test_recurrent_learned_positions_follow_active_rows(cache_kind):
    torch.manual_seed(81)
    model = TransformerDecoder(
        input_size=8,
        output_size=8,
        d_model=16,
        n_heads=2,
        num_layers=1,
        ff_dim=32,
        dropout=0,
        attention="gdn2",
        patching="none",
        position="learnable",
        kv_cache=cache_kind,
        informer=False,
    ).eval()
    x, memory = torch.randn(2, 5, 8), torch.randn(2, 3, 16)
    _, state = model.prefill(x[:, :2], memory)
    _, state = model.decode(
        x[:, 2:4], memory, state, cache_update_mask=torch.tensor([True, False])
    )
    assert state["row_position_offsets"].tolist() == [4, 2]
    actual, _ = model.decode(x[:, 4:], memory, state)
    for b, seq in enumerate((x[:1], x[1:, [0, 1, 4]])):
        reference = model(seq, memory[b : b + 1]).last_hidden_state[:, -1:]
        torch.testing.assert_close(actual[b : b + 1], reference, atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_dynamic_beam_reorder_preserves_paused_history_after_snapshot():
    torch.manual_seed(62)
    model = _small_static_decoder("dynamic")
    x, memory = torch.randn(2, 5, 2), torch.randn(2, 3, 8)
    _, state = model.prefill(x[:, :2], memory)
    _, state = model.decode(x[:, 2:4], memory, state, cache_update_mask=torch.tensor([True, False]))
    state = model.load_cache_state_dict(model.offload_cache(state))
    parents = torch.tensor([1, 0, 1])
    state = model.reorder_incremental_state(state, parents)
    assert state.layers[0].self_attention["dynamic_lengths"].tolist() == [2, 4, 2]
    tokens = torch.randn(3, 1, 2)
    actual, state = model.decode(tokens, memory[parents], state)
    for beam, parent in enumerate(parents.tolist()):
        length = 4 if parent == 0 else 2
        seq = torch.cat((x[parent:parent+1, :length], tokens[beam:beam+1]), dim=1)
        expected = model(seq, memory[parent:parent+1]).last_hidden_state[:, -1:]
        torch.testing.assert_close(actual[beam:beam+1], expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("encoding", ["learnable", "sinusoidal", "rope"])
@torch.no_grad()
def test_decoder_irregular_overwrites_match_single_steps(encoding):
    model = TransformerDecoder(
        input_size=2, output_size=2, d_model=8, n_heads=2, num_layers=2, ff_dim=16,
        patching="none", informer=False, kv_cache="static", max_seq_len=12,
        dropout=0.0, position=encoding,
    ).eval()
    x, memory = torch.randn(2, 7, 2), torch.randn(2, 3, 8)
    _, batch = model.prefill(x[:, :5], memory)
    serial = model.load_cache_state_dict(model.offload_cache(batch))
    positions = torch.tensor([[1, 4], [0, 3]])
    actual, _ = model.decode(x[:, 5:], memory, batch, cache_position=positions)
    reference = []
    for i in range(2):
        out, serial = model.decode(x[:, 5+i:6+i], memory, serial, cache_position=positions[:, i:i+1])
        reference.append(out)
    torch.testing.assert_close(actual, torch.cat(reference, 1))


@pytest.mark.parametrize("cache_kind", ["static", "paged", "dynamic"])
@pytest.mark.parametrize("verify", [False, True])
@torch.no_grad()
def test_interrupted_speculative_draft_can_retry_between_layers(cache_kind, verify):
    model = TransformerDecoder(
        input_size=2, output_size=2, d_model=8, n_heads=2, num_layers=2, ff_dim=16,
        patching="none", informer=False, kv_cache=cache_kind, max_seq_len=12, dropout=0,
    ).eval()
    x, memory = torch.randn(2, 6, 2), torch.randn(2, 2, 8)
    _, state = model.prefill(x[:, :2], memory)
    clean = model.load_cache_state_dict(model.offload_cache(state))

    def interrupt(*_):
        raise RuntimeError("interrupted draft")

    hook = model._get_layer(1).register_forward_pre_hook(interrupt)
    try:
        with pytest.raises(RuntimeError, match="interrupted draft"):
            model.speculative_decode(x[:, 2:5], memory, state,
                                     verifier_fn=(lambda *_: 1) if verify else None)
    finally:
        hook.remove()
    assert state.decoded_length == 2
    actual, state = model.decode(x[:, 2:], memory, state)
    expected, _ = model.decode(x[:, 2:], memory, clean)
    torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_interrupted_speculative_prefix_replay_preserves_overwritten_slots():
    model = _small_static_decoder()
    x, memory = torch.randn(1, 6, 2), torch.randn(1, 2, 8)
    _, state = model.prefill(x[:, :3], memory)
    cache = state.layers[0].self_attention.cache
    original = cache.state_dict()
    calls = 0

    def interrupt_replay(*_):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted replay")

    hook = model._get_layer(0).register_forward_hook(interrupt_replay)
    try:
        with pytest.raises(RuntimeError, match="interrupted replay"):
            model.speculative_decode(x[:, 3:], memory, state, cache_position=torch.tensor([0, 1, 2]),
                                     verifier_fn=lambda *_: 1)
    finally:
        hook.remove()
    assert state.decoded_length == 3
    for key in ("keys", "values", "occupied", "lengths"):
        torch.testing.assert_close(cache.state_dict()[key], original[key], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_decoder_causal_mask_reuses_requested_dtype_across_inference_and_training(dtype):
    model = TransformerDecoder(input_size=8, output_size=8, d_model=16, n_heads=2,
                               num_layers=1, ff_dim=32, patching="none")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    with torch.inference_mode():
        cached = model._generate_causal_mask(17, device, dtype)
    short = model._generate_causal_mask(7, device, dtype)
    assert cached.dtype == dtype and short.data_ptr() == cached.data_ptr()
    assert not short.is_inference()
    torch.testing.assert_close(short, torch.full_like(short, float("-inf")).triu(1))


def test_decoder_position_offsets_preserve_shared_and_per_row_schedules():
    from foreblocks.nn.transformer.runtime.preparation import positions_from_offset

    def positions(offset, length):
        return positions_from_offset(offset, batch_size=4, length=length, device=torch.device("cpu"))

    start = torch.tensor(7)
    for offset in (7, start, start.expand(4)):
        actual = positions(offset, 3)
        torch.testing.assert_close(actual, torch.tensor([[7, 8, 9]]).expand(4, 3))
        assert actual.stride(0) == 0
    per_row = torch.tensor([1, 7, 9, 4])
    single = positions(per_row, 1)
    torch.testing.assert_close(single, per_row[:, None])
    assert single.data_ptr() == per_row.data_ptr()
    assert positions(single, 1) is single


@pytest.mark.parametrize("cache_kind", ["static", "dynamic"])
@torch.no_grad()
def test_cached_decoder_resumes_each_rows_explicit_positions(cache_kind):
    torch.manual_seed(97)
    model = TransformerDecoder(
        input_size=8, output_size=8, d_model=16, n_heads=2, num_layers=1,
        ff_dim=32, dropout=0, position="learnable", kv_cache=cache_kind,
        patching="none", informer=False,
    ).eval()
    x, memory = torch.randn(2, 4, 8), torch.randn(2, 3, 16)
    _, state = model.prefill(x[:, :2], memory, position_offset=torch.tensor([[5, 8], [3, 6]]))
    assert state["row_position_offsets"].tolist() == [9, 7]
    _, state = model.decode(x[:, 2:3], memory, state, cache_update_mask=torch.tensor([True, False]))
    assert state["row_position_offsets"].tolist() == [10, 7]
    out, _ = model.decode(x[:, 3:], memory, state)
    for row, (tokens, positions) in enumerate([([0, 1, 2, 3], [5, 8, 9, 10]), ([0, 1, 3], [3, 6, 7])]):
        ref = model(x[row:row + 1, tokens], memory[row:row + 1],
                    position_offset=torch.tensor([positions])).last_hidden_state
        torch.testing.assert_close(out[row:row + 1], ref[:, -1:], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("attention", ["standard", "gdn2"])
@torch.no_grad()
def test_speculative_partial_accept_preserves_explicit_position_ids(attention):
    torch.manual_seed(19)
    model = TransformerDecoder(
        input_size=8, output_size=8, d_model=16, n_heads=2, num_layers=1,
        ff_dim=32, dropout=0, attention=attention, position="learnable",
        kv_cache="static", patching="none", informer=False,
    ).eval()
    x, memory = torch.randn(2, 6, 8), torch.randn(2, 3, 16)
    _, state = model.prefill(x[:, :2], memory)
    ids = torch.tensor([[4, 7, 10], [6, 11, 18]])
    _, state, count = model.speculative_decode(
        x[:, 2:5], memory, state, position_offset=ids, verifier_fn=lambda *_: 2
    )
    assert count == 2
    assert state["row_position_offsets"].tolist() == [8, 12]
    actual, _ = model.decode(x[:, 5:], memory, state)
    reference = model(x[:, [0, 1, 2, 3, 5]], memory, position_offset=torch.tensor(
        [[0, 1, 4, 7, 8], [0, 1, 6, 11, 12]]
    )).last_hidden_state
    torch.testing.assert_close(actual, reference[:, -1:], atol=1e-6, rtol=1e-5)


def test_decoder_masked_memory_nan_matches_zero_for_outputs_and_gradients():
    model = _small_static_decoder()
    target = torch.randn(2, 3, 2)
    memory = torch.randn(2, 5, 8)
    padding = torch.tensor([[False, True, False, True, False], [True] * 5])

    def run(fill):
        source = memory.masked_fill(padding.unsqueeze(-1), fill).requires_grad_()
        out = model(target, source, memory_key_padding_mask=padding, return_dict=False)
        grads = torch.autograd.grad(out.square().sum(), (source, *model.parameters()),
                                    allow_unused=True)
        return out, grads

    out, grads = run(float("nan"))
    torch.testing.assert_close((out, grads), run(0))
    assert grads[0][padding].count_nonzero() == 0


def test_decoder_teacher_forcing_excludes_nan_padded_targets():
    model = _small_static_decoder()
    target = torch.randn(2, 5, 2)
    memory = torch.randn(2, 3, 8)
    padding = torch.tensor([[False, True, False, True, False], [True] * 5])

    def run(fill):
        inputs = target.masked_fill(padding.unsqueeze(-1), fill).requires_grad_()
        out = model(inputs, memory, tgt_key_padding_mask=padding, return_dict=False)
        grads = torch.autograd.grad(out.square().sum(), (inputs, *model.parameters()),
                                    allow_unused=True)
        return out, grads

    out, grads = run(float("nan"))
    torch.testing.assert_close((out, grads), run(0))
    assert grads[0][padding].count_nonzero() == 0


@pytest.mark.parametrize("kind", ["static", "dynamic", "paged"])
def test_cached_decoder_reads_target_padding_from_history_mask(kind):
    model = _small_static_decoder(kind)
    memory = torch.randn(2, 4, 8)
    prefix = torch.randn(2, 2, 2)
    chunk = torch.randn(2, 2, 2)
    mask = torch.tensor([[False, False, True, False], [False, False, False, True]])

    def run(fill):
        _, state = model.prefill(prefix, memory)
        target = chunk.masked_fill(mask[:, 2:, None], fill)
        out, _ = model.decode(target, memory, state, tgt_key_padding_mask=mask)
        return out

    with torch.inference_mode():
        torch.testing.assert_close(run(float("nan")), run(0))


@pytest.mark.parametrize("kind", ["static", "dynamic", "paged"])
def test_forward_one_step_slices_cross_attention_query_rows(kind):
    model = _small_static_decoder(kind)
    memory = torch.randn(2, 5, 8)
    target = torch.randn(2, 3, 2)
    mask = torch.zeros(2, 2, 3, 5, dtype=torch.bool)
    mask[:, :, -1, :2] = True
    mask[:, 0, -1, 3:] = True

    def run(step_mask):
        _, state = model.forward_one_step(target[:, :2], memory, memory_mask=mask[:, :, :2])
        return model.forward_one_step(target, memory, state, memory_mask=step_mask)[0]

    with torch.inference_mode():
        torch.testing.assert_close(run(mask), run(mask[:, :, -1:]))


@pytest.mark.parametrize("per_row", [False, True])
def test_forward_one_step_slices_explicit_cache_positions(per_row):
    model = _small_static_decoder()
    memory = torch.randn(2, 5, 8)
    target = torch.randn(2, 3, 2)
    positions = torch.tensor([[0, 1, 3], [1, 2, 4]]) if per_row else torch.tensor([0, 1, 3])

    def run(step_positions):
        _, state = model.forward_one_step(target[:, :2], memory, cache_position=positions[..., :2])
        out, state = model.forward_one_step(target, memory, state, cache_position=step_positions)
        cache = state.layers[0].self_attention.cache
        return out, cache.occupied.clone()

    with torch.inference_mode():
        torch.testing.assert_close(run(positions), run(positions[..., -1:]))


def test_speculative_static_replay_preserves_absolute_mask_columns():
    model = _small_static_decoder()
    memory = torch.randn(2, 5, 8)
    tokens = torch.randn(2, 6, 2)
    draft = tokens[:, 2:5]
    positions = torch.tensor([[2, 3, 4], [3, 2, 4]])
    padding = torch.tensor([[False, False, False, True], [False, True, False, False]])
    blocked = torch.zeros(3, 4, dtype=torch.bool)
    blocked[0, 0] = True
    with torch.inference_mode():
        _, state = model.prefill(tokens[:, :2], memory)
        reference = model.load_cache_state_dict(model.offload_cache(state))
        actual, state, count = model.speculative_decode(
            draft, memory, state, verifier_fn=lambda *_: 1, cache_position=positions,
            tgt_key_padding_mask=padding, tgt_mask=blocked,
        )
        expected, reference = model.decode(
            draft[:, :1], memory, reference, cache_position=positions[:, :1],
            tgt_key_padding_mask=padding, tgt_mask=blocked[:1],
        )
        assert count == 1
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.decode(tokens[:, -1:], memory, state)[0],
                                   model.decode(tokens[:, -1:], memory, reference)[0])


@pytest.mark.parametrize("kind", ["dynamic", "paged"])
def test_speculative_replay_retains_partial_history_padding(kind):
    model = _small_static_decoder(kind)
    memory = torch.randn(2, 5, 8)
    tokens = torch.randn(2, 7, 2)
    padding = torch.tensor([[False, True, False, False, True], [True, False, True, False, False]])
    with torch.inference_mode():
        _, state = model.prefill(tokens[:, :3], memory)
        reference = model.load_cache_state_dict(model.offload_cache(state))
        actual, state, count = model.speculative_decode(
            tokens[:, 3:6], memory, state, verifier_fn=lambda *_: 1,
            cache_position=torch.arange(3, 6), tgt_key_padding_mask=padding,
        )
        expected, reference = model.decode(tokens[:, 3:4], memory, reference,
                                           cache_position=torch.tensor([3]),
                                           tgt_key_padding_mask=padding[:, :4])
        assert count == 1
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(model.decode(tokens[:, -1:], memory, state)[0],
                                   model.decode(tokens[:, -1:], memory, reference)[0])


def test_speculative_paged_rollback_preserves_evicted_prefix():
    model = _small_static_decoder("paged")
    memory = torch.randn(2, 4, 8)
    tokens = torch.randn(2, 11, 2)
    with torch.inference_mode():
        _, state = model.prefill(tokens[:, :6], memory)
        state.layers[0].self_attention.cache.evict_to_window(2)
        reference = model.load_cache_state_dict(model.offload_cache(state))
        actual, state, count = model.speculative_decode(
            tokens[:, 6:10], memory, state, verifier_fn=lambda *_: 2)
        expected, reference = model.decode(tokens[:, 6:8], memory, reference)
        assert count == 2
        torch.testing.assert_close(actual, expected)
        cache = state.layers[0].self_attention.cache
        torch.testing.assert_close(cache.gather_positions_for_seq(0), torch.arange(4, 8))
        torch.testing.assert_close(model.decode(tokens[:, -1:], memory, state)[0],
                                   model.decode(tokens[:, -1:], memory, reference)[0])


def test_dynamic_beam_selection_validates_bounds_before_copying():
    model = _small_static_decoder("dynamic")
    _, state = model.prefill(torch.randn(2, 3, 2), torch.randn(2, 4, 8))
    field = "kv_latent" if "kv_latent" in state.layers[0].self_attention else "k"
    keys = state.layers[0].self_attention[field].clone()
    for invalid in ([-1], [2], [0, 9]):
        with pytest.raises(IndexError):
            model.reorder_incremental_state(state, torch.tensor(invalid))
    empty = model.reorder_incremental_state(state, torch.empty(0, dtype=torch.long))
    assert empty.layers[0].self_attention[field].size(0) == 0
    torch.testing.assert_close(state.layers[0].self_attention[field], keys)


@pytest.mark.parametrize("legacy", [True, False])
def test_recurrent_beam_selection_validates_original_and_expanded_batch(legacy):
    model = TransformerDecoder(input_size=2, output_size=2, d_model=8, n_heads=2,
                               num_layers=1, ff_dim=16, dropout=0, attention="gdn2",
                               patching="none", kv_cache="dynamic", informer=False).eval()
    _, state = model.prefill(torch.randn(2, 3, 2), torch.randn(2, 4, 8))
    if legacy:
        state.pop("batch_size")
    with pytest.raises(IndexError):
        model.reorder_incremental_state(state, torch.tensor([2]))
    expanded = model.reorder_incremental_state(state, torch.tensor([1, 0, 1]))
    assert expanded["batch_size"] == 3
    reduced = model.reorder_incremental_state(expanded, torch.tensor([2]))
    assert reduced.layers[0].self_attention["gdn2_state"].shape[0] == 1


def test_half_precision_beam_scores_accumulate_without_overflow():
    model = _small_static_decoder().half()
    initial = torch.randn(2, 2, 2).half()
    memory = torch.randn(2, 3, 8).half()

    def propose(prediction, step):
        base = prediction[:, 0]
        candidates = torch.stack((base, base + 1), dim=1)
        scores = base.new_tensor([-40000., -48000.]).expand(base.size(0), -1)
        return candidates, scores

    sequence, score, state = model.beam_search(initial, memory, 3, 2, propose)
    torch.testing.assert_close(score, torch.full((2,), -120000.))
    # The first cache row per example is its winning parent, before the final token.
    winners = model.reorder_incremental_state(state, torch.tensor([0, 2]))
    resumed, _ = model.decode(sequence[:, -1:], memory, winners)
    direct, _ = model.prefill(torch.cat((initial, sequence), dim=1), memory)
    torch.testing.assert_close(resumed, direct[:, -1:], atol=2e-3, rtol=2e-3)


def test_beam_search_traces_winning_parents_per_batch_row():
    model = _small_static_decoder()
    initial = torch.randn(2, 1, 2)
    memory = torch.randn(2, 3, 8)

    def propose(prediction, step):
        if step == 0:
            values = prediction.new_tensor([[1, 2], [3, 4]])
            scores = prediction.new_tensor([[1, 0], [1, 0]])
        else:
            values = prediction.new_tensor([[10], [11], [12], [13]]) + step
            scores = (prediction.new_tensor([[0], [4], [5], [0]]) if step == 1
                      else prediction.new_tensor([[1], [0], [1], [0]]))
        return values.unsqueeze(-1).expand(-1, -1, 2), scores

    actual, scores, _ = model.beam_search(initial, memory, 3, 2, propose)
    expected = initial.new_tensor([[2, 12, 12], [3, 13, 14]])
    torch.testing.assert_close(actual, expected.unsqueeze(-1).expand(-1, -1, 2))
    torch.testing.assert_close(scores, initial.new_tensor([5, 7]))


def test_beam_encoder_memory_reused_after_expansion(monkeypatch):
    model = _small_static_decoder()
    memory = torch.randn(2, 5, 8)
    seen = []
    forward = model.forward_one_step

    def record(target, source, **kwargs):
        seen.append(source)
        return forward(target, source, **kwargs)

    def proposals(prediction, step):
        base = prediction[:, 0]
        return torch.stack((base, base + 1), dim=1), base.new_zeros(base.size(0), 2)

    monkeypatch.setattr(model, "forward_one_step", record)
    model.beam_search(torch.randn(2, 1, 2), memory, 5, 3, proposals)
    for source, width in zip(seen, (1, 2, 3, 3, 3), strict=True):
        torch.testing.assert_close(source, memory.repeat_interleave(width, dim=0))
    assert seen[2] is seen[3] is seen[4]
