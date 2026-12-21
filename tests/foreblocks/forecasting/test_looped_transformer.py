"""Weight-shared stack recurrence and logical-depth runtime contracts."""

import json

import pytest
import torch

from foreblocks.nn import transformer as tf
from foreblocks.nn.transformer.layers.mixing import StackedMixingTransformer


def _settings(**overrides):
    settings = dict(
        input_size=2,
        output_size=2,
        d_model=16,
        n_heads=2,
        ff_dim=32,
        num_layers=2,
        dropout=0.0,
        patching="none",
    )
    return {**settings, **overrides}


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_loop_steps_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="loop_steps"):
        tf.TransformerConfig(loop_steps=value)


def test_loop_config_round_trip_and_backend_pattern():
    config = tf.TransformerConfig(
        **_settings(loop_steps=3, attention="gla", attention_pattern="hybrid")
    )
    assert config.num_layers == 2
    assert config.effective_depth == 6
    assert [config.layer_attention(i) for i in range(6)] == ["gla", "standard"] * 3
    assert config.for_layer(5).attention == "standard"
    restored = tf.TransformerConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config


def test_declarative_loop_matches_unrolled_stack_and_accumulates_gradients():
    torch.manual_seed(17)
    blocks = [
        tf.EncoderBlock(tf.GQA(2, 1), tf.SwiGLU(24)),
        tf.EncoderBlock(tf.GQA(4, 2), tf.SwiGLU(32)),
    ]
    looped = tf.TransformerEncoder(**_settings(blocks=blocks, loop_steps=3))
    unrolled = tf.TransformerEncoder(**_settings(blocks=blocks * 3))
    assert len(looped.layers) == 2
    assert looped._get_layer(0) is looped._get_layer(2)
    assert looped._get_layer(1) is looped._get_layer(5)
    assert looped.layers[0] is not looped.layers[1]
    assert sum(p.numel() for p in looped.parameters()) < sum(
        p.numel() for p in unrolled.parameters()
    )

    # Match every physical parameter/buffer to each of its independent copies.
    original = looped.state_dict()
    expanded = {}
    for name in unrolled.state_dict():
        parts = name.split(".")
        if parts[0] == "layers":
            parts[1] = str(int(parts[1]) % len(looped.layers))
        expanded[name] = original[".".join(parts)]
    unrolled.load_state_dict(expanded)

    x = torch.randn(2, 7, 2)
    out = looped(x, output_hidden_states=True)
    expected = unrolled(x, output_hidden_states=True)
    assert len(out.hidden_states) == 7
    for actual, reference in zip(out.hidden_states, expected.hidden_states):
        torch.testing.assert_close(actual, reference)

    out.last_hidden_state.square().mean().backward()
    expected.last_hidden_state.square().mean().backward()
    for slot, layer in enumerate(looped.layers):
        for name, parameter in layer.named_parameters():
            if parameter.grad is None:
                continue
            gradients = [
                dict(unrolled.layers[i].named_parameters())[name].grad
                for i in range(slot, 6, 2)
            ]
            torch.testing.assert_close(
                parameter.grad,
                torch.stack(gradients).sum(dim=0),
                atol=2e-6,
                rtol=1e-4,
            )

    restored = tf.TransformerEncoder(
        tf.TransformerConfig.from_dict(looped.config.to_dict())
    )
    restored.load_state_dict(looped.state_dict(), strict=True)
    torch.testing.assert_close(
        restored.eval()(x).last_hidden_state, out.last_hidden_state
    )


@pytest.mark.parametrize("constructor", [tf.TransformerEncoder, tf.TransformerDecoder])
def test_loop_checkpointing_preserves_gradients(constructor):
    torch.manual_seed(21)
    ordinary = constructor(**_settings(loop_steps=3, moe_experts=3, moe_top_k=1))
    checkpointed = constructor(ordinary.config, gradient_checkpointing=True)
    checkpointed.load_state_dict(ordinary.state_dict())
    inputs = (torch.randn(2, 5, 2),)
    if constructor is tf.TransformerDecoder:
        inputs += (torch.randn(2, 4, 16),)
    for model in (ordinary, checkpointed):
        torch.manual_seed(22)
        result = model(*inputs, output_hidden_states=True)
        assert len(result.hidden_states) == 7
        (result.last_hidden_state.square().mean() + result.aux_loss).backward()
    for (name, p), (_, q) in zip(
        ordinary.named_parameters(), checkpointed.named_parameters()
    ):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize(
    ("attention", "cache"),
    [("standard", "dynamic"), ("standard", "static"), ("gdn2", "auto")],
)
def test_loop_decoder_cache_has_one_state_per_execution_depth(attention, cache):
    torch.manual_seed(29)
    decoder = tf.TransformerDecoder(
        **_settings(loop_steps=3, attention=attention, kv_cache=cache)
    ).eval()
    x = torch.randn(2, 6, 2)
    memory = torch.randn(2, 5, 16)
    with torch.no_grad():
        full = decoder(x, memory).last_hidden_state
        prefix, state = decoder.forward_one_step(x[:, :5], memory)
        assert len(state.layers) == 6
        assert len({id(layer.self_attention) for layer in state.layers}) == 6
        if cache == "static":
            caches = [layer.self_attention.cache for layer in state.layers]
            assert len({id(value) for value in caches}) == 6
            assert all(value.get_seq_length() == 5 for value in caches)
        snapshot = decoder.cache_state_dict(state)
        restored = decoder.load_cache_state_dict(snapshot)
        suffix, state = decoder.decode(x[:, 5:], memory, restored)
        assert len(state.layers) == 6
        if cache == "static":
            assert all(
                layer.self_attention.cache.get_seq_length() == 6 for layer in state.layers
            )
        torch.testing.assert_close(
            torch.cat([prefix, suffix], dim=1), full, atol=1e-5, rtol=1e-4
        )


def test_loop_variate_paths_and_mod_routing():
    torch.manual_seed(30)
    model = tf.TransformerEncoder(**_settings(loop_steps=3, variate_attention=True))
    result = model(torch.randn(2, 5, 2), output_hidden_states=True)
    assert len(model.layers) == 2
    assert len(result.hidden_states) == 7
    assert result.last_hidden_state.shape == (2, 5, 16)

    stack = StackedMixingTransformer(model.config)
    output, seq_weights, var_weights = stack(torch.randn(2, 2, 5, 16))
    assert output.shape == (2, 2, 5, 16)
    assert len(seq_weights) == len(var_weights) == 6

    routed = tf.TransformerEncoder(**_settings(loop_steps=3, residual="mod"))
    result = routed(torch.randn(2, 5, 2), output_hidden_states=True)
    assert len(routed.mod_routers) == 2
    assert len(result.hidden_states) == 7


def test_loop_reuses_existing_shared_layer_checkpoint():
    torch.manual_seed(32)
    shared = tf.TransformerEncoder(**_settings(share_layers=True))
    looped = tf.TransformerEncoder(shared.config, loop_steps=2)
    looped.load_state_dict(shared.state_dict(), strict=True)
    assert looped.config.effective_depth == 4
    result = looped(torch.randn(2, 5, 2), output_hidden_states=True)
    assert len(result.hidden_states) == 5

@pytest.mark.parametrize("residual", ["mhc", "attention", "gateskip"])
def test_loop_preserves_residual_state_across_passes(residual):
    model = tf.TransformerEncoder(**_settings(loop_steps=2, residual=residual))
    result = model(torch.randn(2, 5, 2), output_hidden_states=True)
    assert result.last_hidden_state.shape == (2, 5, 16)
    assert len(result.hidden_states) == 5
    assert torch.isfinite(result.last_hidden_state).all()
    result.last_hidden_state.square().mean().backward()
    assert all(
        any(p.grad is not None for p in layer.parameters()) for layer in model.layers
    )
