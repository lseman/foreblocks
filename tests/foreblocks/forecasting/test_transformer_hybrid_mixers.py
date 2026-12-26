"""Registry compatibility and hybrid attention/state-space encoder coverage."""

import json
import subprocess
import sys
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from foreblocks.nn import transformer as tf
from foreblocks.nn.transformer.sequence_mixers import SequenceMixerAdapter


@pytest.mark.parametrize(
    "mixer",
    [
        tf.GQA(4, 2, qk_norm=True),
        tf.GatedDeltaNet(2),
        tf.GatedDeltaNet2(2, tf.RoPE()),
        tf.Mamba2(heads=2, d_state=8, chunk_size=4),
        tf.Mamba3(heads=2, d_state=8, chunk_size=4),
        tf.Raven(heads=2, slots=8, top_k=2),
        tf.AttentionMixer("sliding_window", 2, options={"window_size": 8}),
    ],
)
@pytest.mark.parametrize("ffn", [tf.SwiGLU(20), tf.DenseFFN(19), tf.MoE(tf.SwiGLU(24), 3)])
def test_component_round_trip(mixer, ffn):
    block = tf.EncoderBlock(mixer, ffn, tf.LayerNorm(), tf.MHC(2))
    restored = tf.EncoderBlock.from_dict(json.loads(json.dumps(block.to_dict())))
    assert restored == block
    config = tf.TransformerConfig(d_model=16, blocks=[block])
    assert tf.TransformerConfig.from_dict(
        json.loads(json.dumps(config.to_dict()))
    ) == config


def test_legacy_description_wire_format():
    block = tf.DecoderBlock(
        tf.GQA(4, 2), tf.MoE(tf.SwiGLU(24), 3), cross_attention=tf.GQA(2, 1)
    )
    expected = {
        "mixer": {
            "kind": "GQA", "heads": 4, "kv_heads": 2,
            "position": {"base": 10000.0}, "qk_norm": False,
        },
        "ffn": {
            "kind": "MoE", "expert": {"hidden_dim": 24}, "num_experts": 3, "top_k": 2,
        },
        "norm": {"kind": "RMSNorm", "eps": 1e-5},
        "residual": {"kind": "Residual"},
        "cross_attention": {
            "kind": "GQA", "heads": 2, "kv_heads": 1,
            "position": {"base": 10000.0}, "qk_norm": False,
        },
    }
    assert block.to_dict() == expected
    assert tf.Block.from_dict(expected) == block


def test_registry_rejects_duplicates_and_unknown_components():
    @dataclass(frozen=True)
    class Custom:
        width: int

    registry = tf.BlockComponentRegistry()
    registry.register("ffn", Custom, lambda spec: {"ff_dim": spec.width})
    assert registry.names("ffn") == ("Custom",)
    assert registry.decode("ffn", registry.encode("ffn", Custom(12))) == Custom(12)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register("ffn", Custom, lambda spec: {})
    with pytest.raises(ValueError, match="Unknown"):
        registry.decode("mixer", {"kind": "Custom", "width": 12})
    with pytest.raises(ValueError, match="Unknown"):
        tf.Block(Custom(12), tf.SwiGLU(12))


class PrefixMixer(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))

    def forward(self, x):
        return self.scale * x.cumsum(dim=1)


def test_adapter_compacts_padding_and_bidirectional_scans():
    x = torch.tensor([[[1.0], [float("nan")], [3.0]], [[9.0], [8.0], [7.0]]])
    padding = torch.tensor([[False, True, False], [True, True, True]])
    causal = SequenceMixerAdapter(PrefixMixer(), bidirectional=False)
    bidirectional = SequenceMixerAdapter(PrefixMixer(), bidirectional=True)
    torch.testing.assert_close(
        causal(x, x, x, key_padding_mask=padding)[0],
        torch.tensor([[[1.0], [0.0], [4.0]], [[0.0], [0.0], [0.0]]]),
    )
    torch.testing.assert_close(
        bidirectional(x, x, x, key_padding_mask=padding)[0],
        torch.tensor([[[2.5], [0.0], [3.5]], [[0.0], [0.0], [0.0]]]),
    )
    with pytest.raises(ValueError, match="pairwise"):
        causal(x, x, x, torch.zeros(3, 3))
    with pytest.raises(ValueError, match="boolean"):
        causal(x, x, x, key_padding_mask=padding.float())


def test_custom_mixer_and_component_registration():
    @dataclass(frozen=True)
    class Prefix:
        scale: float = 1.0

    tf.register_sequence_mixer(
        "test_prefix", lambda config, scale=1.0: PrefixMixer(scale)
    )
    tf.register_block_component(
        "mixer", Prefix,
        lambda spec: {
            "attention": "test_prefix", "n_heads": 1, "n_kv_heads": None,
            "position": "none", "mixer_options": {"scale": spec.scale},
        },
        kind="TestPrefix",
    )
    block = tf.EncoderBlock(Prefix(2.0), tf.DenseFFN(12))
    config = tf.TransformerConfig(
        d_model=8, input_size=2, blocks=[block], patching="none", dropout=0
    )
    config = tf.TransformerConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    encoder = tf.TransformerEncoder(config)
    mixer = encoder.layers[0]._self_attn().mixer
    assert isinstance(mixer, PrefixMixer)
    assert mixer.scale.item() == 2.0
    assert encoder(torch.randn(2, 6, 2)).last_hidden_state.shape == (2, 6, 8)


@pytest.mark.parametrize(
    "mixer",
    [
        tf.Mamba2(heads=2, d_state=8, chunk_size=4, use_triton_ssd=False),
        tf.Mamba3(heads=2, d_state=8, chunk_size=4, use_triton_ssd=False),
    ],
)
def test_hybrid_mamba_encoder_gradients_and_state_dict(mixer):
    config = tf.TransformerConfig(
        input_size=3, d_model=16, patching="none", dropout=0.0,
        blocks=[
            tf.Block(mixer, tf.SwiGLU(24)),
            tf.Block(tf.GQA(2, 1), tf.DenseFFN(32), tf.LayerNorm()),
            tf.Block(mixer, tf.SwiGLU(24)),
        ],
    )
    encoder = tf.TransformerEncoder(config)
    first, last = encoder.layers[0]._self_attn(), encoder.layers[2]._self_attn()
    assert isinstance(first, SequenceMixerAdapter)
    assert first.mixer is not last.mixer
    x = torch.randn(2, 8, 3)
    pad = torch.tensor([[False] * 6 + [True] * 2, [False] * 8])
    output = encoder(x, src_key_padding_mask=pad).last_hidden_state
    assert output.shape == (2, 8, 16)
    assert torch.isfinite(output).all()
    (output[~pad] - torch.randn_like(output[~pad])).square().mean().backward()
    for backend in (first, last):
        grad = backend.mixer.in_proj.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0

    restored = tf.TransformerEncoder(
        tf.TransformerConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    )
    restored.load_state_dict(encoder.state_dict(), strict=True)
    torch.testing.assert_close(
        encoder.eval()(x, src_key_padding_mask=pad).last_hidden_state,
        restored.eval()(x, src_key_padding_mask=pad).last_hidden_state,
    )


def test_flat_hybrid_mixer_options_are_layer_local():
    config = tf.TransformerConfig(
        attention="mamba2", attention_pattern="hybrid", num_layers=3, d_model=16,
        n_heads=2, mixer_options={"d_state": 8, "bidirectional": False},
    )
    assert config.for_layer(0).mixer_options["d_state"] == 8
    assert config.for_layer(2).attention == "standard"
    assert config.for_layer(2).mixer_options == {}


def test_sequence_mixer_capability_validation():
    with pytest.raises(ValueError, match="encoder-only"):
        tf.TransformerDecoder(attention="mamba2")
    with pytest.raises(ValueError, match="encoder-only"):
        tf.TransformerDecoderLayer(attention="mamba3")
    with pytest.raises(ValueError, match="encoder-only"):
        tf.TransformerDecoder(
            blocks=[
                tf.DecoderBlock(tf.Mamba2(), tf.SwiGLU(32), cross_attention=tf.GQA(2, 1))
            ]
        )
    with pytest.raises(ValueError, match="variate_attention"):
        tf.TransformerConfig(attention="mamba2", variate_attention=True)
    with pytest.raises(ValueError, match="MoD"):
        tf.TransformerConfig(attention="mamba3", residual="mod")
    with pytest.raises(ValueError, match="mixer_options"):
        tf.TransformerConfig(attention="standard", mixer_options={"d_state": 8})
    with pytest.raises(ValueError, match="invalid mixer_options"):
        tf.TransformerConfig(attention="mamba2", mixer_options={"unknown": 8})
    with pytest.raises(ValueError, match="groups"):
        tf.TransformerConfig(attention="mamba3", mixer_options={"groups": 3})
    with pytest.raises(ValueError, match="groups"):
        tf.Block(tf.Mamba3(heads=3, groups=2), tf.SwiGLU(24))
    with pytest.raises(ValueError, match="top_k"):
        tf.Block(tf.Raven(slots=4, top_k=8), tf.SwiGLU(24))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Raven uses FLA GPU kernels")
def test_hybrid_raven_encoder_cuda_backward():
    from foreblocks.integrations.fla.raven import has_fla_checkout

    if not has_fla_checkout():
        pytest.skip("Raven requires the optional FLA checkout")
    encoder = tf.TransformerEncoder(
        input_size=3, d_model=32, patching="none", dropout=0,
        blocks=[
            tf.Block(tf.Raven(heads=2, slots=16, top_k=4), tf.SwiGLU(48)),
            tf.Block(tf.GQA(2, 1), tf.DenseFFN(64)),
        ],
    ).cuda()
    x = torch.randn(2, 16, 3, device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = encoder(x).last_hidden_state
    assert output.shape == (2, 16, 32)
    assert output.isfinite().all()
    (output - torch.randn_like(output)).square().mean().backward()
    grad = encoder.layers[0]._self_attn().mixer.q_proj.weight.grad
    assert grad is not None and grad.isfinite().all()


def test_sequence_mixer_config_does_not_import_concrete_backends():
    code = """
import sys
from foreblocks.nn import transformer as tf
tf.TransformerConfig(
    blocks=[
        tf.Block(tf.Mamba2(), tf.DenseFFN(32)),
        tf.Block(tf.Mamba3(), tf.DenseFFN(32)),
        tf.Block(tf.Raven(), tf.DenseFFN(32)),
    ]
)
assert "foreblocks.nn.sequence.mamba.mamba2" not in sys.modules
assert "foreblocks.nn.sequence.mamba.mamba3" not in sys.modules
assert "foreblocks.nn.sequence.raven.blocks.raven" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA inference fast path")
@pytest.mark.parametrize("name", ["mamba2", "mamba3"])
@torch.inference_mode()
def test_batched_cuda_directions_match_separate_scans(name):
    from foreblocks.nn.transformer.sequence_mixers import build_sequence_mixer

    config = tf.TransformerConfig(
        attention=name, d_model=64, n_heads=4, mixer_options={"d_state": 16}
    )
    adapter = build_sequence_mixer(name, config).cuda().eval()
    x = torch.randn(3, 65, 64, device="cuda")
    expected = (adapter.mixer(x) + adapter.mixer(x.flip(1)).flip(1)) * 0.5
    batches = []
    adapter.mixer.register_forward_pre_hook(lambda _, args: batches.append(args[0].size(0)))
    actual = adapter(x, x, x)[0]
    assert batches == [6]
    torch.testing.assert_close(actual, expected)
