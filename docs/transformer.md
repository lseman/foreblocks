---
title: Transformer Guide
description: Transformer stack — backbones, attention variants, MoE, norms, and embeddings.
editLink: true
---


[[toc]]
# Transformer Guide

ForeBlocks ships a flexible encoder-decoder transformer stack centered on `TransformerEncoder` and `TransformerDecoder`.

The current implementation supports:

- multiple attention backends and sequence mixers, mixed across depth
- encoder patching (shared or per-channel) and variate mixing
- one residual policy per model: standard, GateSkip, mHC, Mixture-of-Depths, or Attention Residuals
- MoE feedforward blocks with multiple routers and load-balancing
- per-layer dropout schedules, gradient checkpointing, and shared-layer reuse, and looped stacks
- incremental KV-cache decoding (greedy, beam, speculative)

Related docs:

- [Documentation Overview](overview)
- [Getting Started](getting-started)
- [Custom Blocks](custom_blocks)
- **[Advanced Transformer Features](transformer-advanced)** — LLRD, per-layer dropout, GateSkip, MoD, mHC, attention variants
- **[Advanced MoE](moe-advanced)** — routers, load-balancing, expert types, production tuning
- [MoE](moe)
- [DARTS](darts)

## Building a model

Every setting is a keyword argument. Pass them directly, collect them in a
`TransformerConfig`, or both — keywords override the config:

```python
from foreblocks import TransformerDecoder, TransformerEncoder
from foreblocks.nn.transformer import TransformerConfig

encoder = TransformerEncoder(input_size=8, d_model=256, n_heads=8, num_layers=4)

config = TransformerConfig(d_model=256, n_heads=8, num_layers=4, residual="gateskip")
encoder = TransformerEncoder(config, input_size=8)
decoder = TransformerDecoder(config, input_size=1, output_size=1)
```

A config is frozen, plain data: `config.to_dict()` is JSON-serializable and
`TransformerConfig.from_dict(...)` restores it. Unknown names and invalid values
raise immediately.

Live objects are constructor arguments rather than config fields:
`pos_encoder=`, `gate_scheduler=`, `mod_scheduler=`, and `dropout_schedule=`.

## Settings

| Group | Settings |
| --- | --- |
| Shape | `input_size`, `output_size`, `d_model`, `n_heads`, `n_kv_heads`, `num_layers`, `ff_dim`, `dropout`, `activation`, `swiglu`, `max_seq_len` |
| Attention / sequence mixers | `attention`, `attention_pattern`, `attention_kernel`, `frequency_modes`, `attention_options`, `mixer_options`, `blocks` |
| Positions | `position`, `position_scale`, `rope_base`, `rope_scaling`, `rope_scaling_factor`, `time_encoding` |
| Normalization | `norm` (`rms`/`layer`), `norm_placement` (`pre`/`post`/`sandwich`), `norm_eps`, `final_norm` |
| Mixture of experts | `moe_experts` (0 = dense), `moe_top_k`, `moe_latent`, `moe_latent_dim`, `moe_latent_ff_dim`, `moe_aux_weight`, `moe_options` |
| Residual | `residual`, `gate_budget`, `gate_aux_weight`, `mhc_streams`, `mhc_sinkhorn_iters`, `mhc_collapse`, `mod_aux_weight`, `attention_residual_mode`, `attention_residual_block_size` |
| Execution | `share_layers`, `loop_steps`, `gradient_checkpointing`, `init_std`, `depth_scaled_init` |
| Encoder input | `patching`, `patch_len`, `patch_stride`, `patch_pad_end`, `channel_fuse`, `variate_attention`, `variate_fuse`, `variate_position`, `contiguous_decoding`, `quantiles` |
| Decoder | `informer`, `label_len`, `kv_cache` |

## Looped transformers

Set `loop_steps` to repeat the entire configured stack, reusing exactly the
same parameters on each pass. This is depth recurrence, not recurrence over
the time-series tokens. The default `loop_steps=1` preserves ordinary stacks
and existing architectures.

```python
from foreblocks.nn import transformer as tf

encoder = tf.TransformerEncoder(
    input_size=4, d_model=64, patching="none",
    blocks=[
        tf.EncoderBlock(tf.GQA(4, 2), tf.SwiGLU(128)),
        tf.EncoderBlock(tf.GQA(4, 2), tf.SwiGLU(256)),
    ],
    loop_steps=4,
)
assert encoder.config.num_layers == 2
assert encoder.config.effective_depth == 8
```

For flat configurations, set `num_layers=2, loop_steps=4` instead.
`share_layers=True` retains its original meaning (one module shared by all
slots); `loop_steps` repeats the whole stack regardless of that setting.
Attention patterns, explicit blocks, per-layer dropout schedules, and
Mixture-of-Depths routers repeat in the same order on each pass. The input
embedding and final normalization execute once; the intervening state flows
through every invocation without detaching gradients.

The decoder also supports fixed-depth loops: each logical depth has a
separate KV/recurrent-state slot in cached inference. The cache size and
number of hidden-state entries scale with effective depth, not physical
parameter count. Do not resume a cache with a different loop count.

Looping reduces stack parameters relative to an equally deep untied model,
but not the number of layer computations. Activation memory still grows
with depth; use `gradient_checkpointing=True` where compatible. To change
the loop count for an experiment, rebuild from the same configuration with
a different `loop_steps` and load the same model weights; no cache from
the old depth should be reused.

## Attention

`attention` names the backend of every layer. It is either a recurrent or
linear backend — `linear`, `gla`, `deltanet`, `gated_deltanet`,
`gated_delta`, `kimi` — or a softmax variant: `standard`, `sype`,
`prob_sparse`, `frequency`, `sliding_window`, `dilated_window`, `moba`, `nsa`,
`softpick`, `autocor`, `dwt`, ...

`attention_pattern` mixes that backend with standard attention across depth:

- `uniform` (default): every layer uses `attention`
- `hybrid`: every layer but the last uses `attention`
- `3to1`: three of every four layers use `attention`

```python
encoder = TransformerEncoder(
    input_size=8, d_model=256, num_layers=8,
    attention="gla", attention_pattern="3to1",
)
```

Rarely used attention settings go through `attention_options`, keyed by the
field names of `foreblocks.nn.attention.config` (`window_size`, `qk_norm`,
`logit_softcap`, `use_mla`, `attention_matching`, ...):

```python
encoder = TransformerEncoder(
    input_size=8, attention="sliding_window",
    attention_options={"window_size": 128, "qk_norm": True},
)
```

## Composable hybrid encoders

Use `EncoderBlock` (also available as `Block`) to specify the mixer, feed-forward,
normalization and residual components at each depth. Mix softmax attention,
linear attention and state-space models without changing the forecasting interface:

```python
from foreblocks.nn import transformer as tf

blocks = [
    tf.EncoderBlock(tf.Mamba2(heads=4, d_state=64), tf.SwiGLU(256)),
    tf.EncoderBlock(tf.GatedDeltaNet2(heads=4), tf.DenseFFN(256)),
    tf.EncoderBlock(tf.Mamba3(heads=4, d_state=16), tf.SwiGLU(256)),
    tf.EncoderBlock(
        tf.GQA(heads=4, kv_heads=2, qk_norm=True),
        tf.MoE(tf.SwiGLU(256), num_experts=4, top_k=2),
        norm=tf.LayerNorm(),
    ),
]

encoder = tf.TransformerEncoder(
    input_size=8, d_model=128, patching="none", blocks=blocks
)
snapshot = encoder.config.to_dict()
restored = tf.TransformerEncoder(tf.TransformerConfig.from_dict(snapshot))
restored.load_state_dict(encoder.state_dict())
```

`AttentionMixer("sliding_window", heads=4, options={"window_size": 128})`
selects an existing registered attention backend without defining another block
class. `Raven(heads=4, slots=64, top_k=16)` selects the existing optional
FLA-backed Raven mixer (supported GPU/FLA checkout required).

Mamba-2, Mamba-3 and Raven use the existing Foreblocks implementations, with
transformer-owned residual, norm and FFN sublayers. They default to a
bidirectional, shared-weight mean of forward and reverse scans, appropriate
for a full historical encoder window. Set `bidirectional=False` for
left-to-right sequence mixing (other attention layers can still be noncausal).
This is not a claim that the resulting hybrid achieves state-of-the-art
forecasting accuracy without benchmarking.

For a uniform or patterned encoder, the flat API remains available:

```python
encoder = tf.TransformerEncoder(
    input_size=8, d_model=128, n_heads=4, num_layers=4,
    attention="mamba2", attention_pattern="3to1",
    mixer_options={"d_state": 64, "bidirectional": True},
)
```

`mixer_options` is reserved for sequence mixers, not attention kernels;
explicit blocks specify their own options. Sequence mixers omit padded tokens
from scans and return zero mixer updates at those positions. Mixed batches with
padding use per-example compacted scans; the unpadded path is batched. Arbitrary
pairwise attention masks, decoder/incremental state, variate-axis mixing and
Mixture-of-Depths token routing are not supported by these adapters. The model
still carries residual streams and one residual policy across depth as before.
Explicit blocks remain independent layers.

### Register a new component

`BLOCK_COMPONENTS.names("mixer")` lists the declarative mixer descriptions;
the other categories are `ffn`, `norm` and `residual`. Register a frozen
dataclass and a translator returning that category's layer options. Registered
names are serialized as `kind`; register custom types before deserializing.
Nested dataclasses can provide a custom `decode(values)` callback.

A custom sequence mixer can also register its construction factory. The factory
receives the resolved per-layer `TransformerConfig` and `mixer_options` (except
`bidirectional`, which is handled by the adapter); it returns an `nn.Module`
mapping `[B,T,D]` to the same shape, without an outer residual connection.
For example:

```python
from dataclasses import dataclass
from torch import nn
from foreblocks.nn import transformer as tf

@dataclass(frozen=True)
class CustomMixer:
    heads: int = 1

tf.register_sequence_mixer(
    "custom_mixer", lambda config: nn.Linear(config.d_model, config.d_model)
)
tf.register_block_component(
    "mixer", CustomMixer,
    lambda spec: {
        "attention": "custom_mixer", "n_heads": spec.heads,
        "n_kv_heads": None, "position": "none",
    },
)

block = tf.EncoderBlock(CustomMixer(), tf.SwiGLU(128))
```

The linear example only illustrates the extension interface. FFN, normalization
and residual descriptions translate to the existing runtime policies; introducing
a completely new policy also requires implementing its runtime builder.

## Residual policies

Exactly one residual policy is active per model:

| `residual=` | Behavior | Settings |
| --- | --- | --- |
| `standard` | Ordinary residual connections | — |
| `gateskip` | Learned per-token gates on each sublayer update | `gate_budget`, `gate_aux_weight`, `gate_scheduler=` |
| `mhc` | Manifold-constrained hyper-connections over parallel streams | `mhc_streams`, `mhc_sinkhorn_iters`, `mhc_collapse` |
| `mod` | Mixture-of-Depths: each layer processes only routed tokens | `mod_aux_weight`, `mod_scheduler=` |
| `attention` | Attention Residuals over earlier layer outputs | `attention_residual_mode` (`full`/`block`), `attention_residual_block_size` |

`mhc` and `attention` cannot be combined with `gradient_checkpointing`; `mhc`
and `mod` do not support KV-cached decoding.

## Encoder patching

`patching` selects how the encoder tokenizes `[B, T, C]` input:

- `shared` (default): project each step, then embed patches of `patch_len` steps every `patch_stride` steps
- `channel`: embed each channel's patches and fuse channels per patch (`channel_fuse="linear"` or `"mean"`)
- `none`: one token per step

When the encoder is patched, the memory sequence length becomes the number of
patches. The decoder validates that `memory_key_padding_mask` matches the
memory length, so patched and unpatched masks cannot be mixed silently.

`variate_attention=True` keeps each channel as its own token stream and mixes
across channels in every layer; with `contiguous_decoding=True` the encoder
forecasts a whole horizon in one pass (`encoder.forecast_contiguous(...)`).

## Informer-style decoding

`informer=True` makes decoder self-attention non-causal and masks positions
after `label_len` as padding, so the decoder reads a known prefix and fills
the horizon in one pass:

```python
decoder = TransformerDecoder(
    input_size=1, output_size=1, d_model=256, n_heads=8, num_layers=4,
    informer=True, label_len=12, time_encoding=True,
)
```

The default (`informer=False`) is an ordinary causal decoder, which supports
incremental decoding through `prefill`, `decode`, `forward_one_step`, and
`generate`.

## Active-position masks

GateSkip and Mixture-of-Depths operate over active positions, passed to
`forward` as `active_mask` (`True` marks a position that participates). By
default it is derived from the caller's padding mask. The decoder's automatic
Informer horizon mask is intentionally not treated as inactivity. With
patching, the active mask is patchified too, so routing stays aligned with
patch tokens.

## Integration with `ForecastingModel`

See the [Custom Blocks Guide](custom_blocks) for wiring transformers into `ForecastingModel`.

## Transformer Tuner

`foreblocks.tuning.TransformerTuner` recommends patch lengths, attention, and
preprocessing from series characteristics:

- **Lempel-Ziv complexity** analysis for sequence structure
- **Continuous Wavelet Transform (CWT) energy** features for frequency domain analysis
