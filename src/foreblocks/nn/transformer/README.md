# foreblocks.nn.transformer

Modular transformer encoder/decoder stack: pluggable attention backends
(standard, linear, GLA, DeltaNet, GatedDeltaNet, SyPE, ...), GateSkip residual
gating, manifold hyper-connections (mHC), attention-residual accumulation,
Mixture-of-Depths routing, patch tokenization, and incremental KV-cache
decoding (greedy / beam / speculative).

```python
from foreblocks.nn.transformer import TransformerDecoder, TransformerEncoder

encoder = TransformerEncoder(input_size=4, d_model=64, n_heads=4, num_layers=2)
decoder = TransformerDecoder(encoder.config, input_size=2, output_size=2)
memory = encoder(x).last_hidden_state
forecast = decoder(tgt, memory).last_hidden_state
```

## Compose an encoder from blocks

Each block describes one layer. Reusing a description creates independent
parameters at each depth. For example, this encoder alternates two recurrent
mixers with a grouped-query attention layer that routes tokens to experts.

```python
from foreblocks.nn import transformer as tf

local = tf.EncoderBlock(
    mixer=tf.GatedDeltaNet(heads=4),
    ffn=tf.SwiGLU(hidden_dim=256),
)
global_block = tf.EncoderBlock(
    mixer=tf.GQA(heads=8, kv_heads=2, position=tf.RoPE(), qk_norm=True),
    ffn=tf.MoE(expert=tf.SwiGLU(hidden_dim=512), num_experts=8, top_k=2),
    norm=tf.RMSNorm(),
    residual=tf.Residual(),
)
encoder = tf.TransformerEncoder(
    input_size=5, d_model=128, patching="none",
    blocks=[local, local, global_block] * 2,
)
```

`hidden_dim` is the actual SwiGLU projection width. The list sets layer count
and order within one pass. Set `loop_steps` to repeat that stack with tied weights. Each block owns its mixer, FFN, normalization and residual choices.
Stack options such as dropout and checkpointing apply across layers. Final
normalization uses the last block's norm. Use the same residual layout
throughout a stack: `Residual()`, `MHC(streams=4)` or `AttnRes()`.

Save the architecture with `encoder.config.to_dict()` and weights with
`encoder.state_dict()`. Rebuild with `TransformerConfig.from_dict(...)`
before loading the weights. The earlier `Block` name is an alias for `EncoderBlock`.

## Connect an encoder and decoder

A decoder block has a causal target mixer and a separate cross-attention
module that reads encoder memory. The two can have different head counts.

```python
import torch
from foreblocks.nn import transformer as tf

encoder = tf.TransformerEncoder(
    input_size=5, d_model=64, patching="none",
    blocks=[tf.EncoderBlock(tf.GQA(4, 2), tf.SwiGLU(128))],
)
decoder = tf.TransformerDecoder(
    input_size=1, output_size=1, d_model=64,
    blocks=[tf.DecoderBlock(
        mixer=tf.GatedDeltaNet(heads=4),
        cross_attention=tf.GQA(heads=8, kv_heads=2),
        ffn=tf.SwiGLU(128),
    )],
)
model = tf.EncoderDecoder(encoder, decoder, target_len=12)
history = torch.randn(3, 96, 5)
forecast = model.eval()(history)  # [3, 12, 1]
```

During training, `model(history, targets)` supports teacher forcing. The
connector projects the history prompt into decoder input space, encodes the
history once, and feeds each prediction or previous target into the next step.
A learned projection connects stacks with different model widths. For direct
control over decoder inputs, call `decoder(prefix, encoder(history).last_hidden_state)`.

## Directory structure

```text
transformer/
├── __init__.py                  # Lazy public exports
├── config/
│   ├── __init__.py              # Public settings, normalization and serialization
│   ├── validation.py            # Block, mixer, role and execution compatibility
│   └── attention.py             # Flat settings to grouped AttentionConfig
├── validation.py                # Compatibility exports for config.validation
├── attention_config.py          # Compatibility exports for config.attention
├── blocks/
│   ├── __init__.py              # EncoderBlock, DecoderBlock and serialization
│   ├── specs.py                 # Immutable mixer, FFN, norm and residual descriptions
│   └── options.py               # Built-in registrations and layer settings
├── component_registry.py        # Serialization and construction of block components
├── sequence_mixers/
│   ├── __init__.py              # Mixer registration, validation and construction
│   ├── builtins.py              # Lazy Mamba2, Mamba3 and Raven factories
│   └── adapter.py               # Padding, bidirectional scans and CUDA batching
├── base.py                      # BaseTransformer: stack construction and shared forward steps
├── encoder.py                   # TransformerEncoder: encoder stack and forecasting
├── decoder.py                   # TransformerDecoder: decoder stack and incremental interface
├── layers/                      # Individual layers; no dependency on model stacks
│   ├── base.py                  # BaseTransformerLayer: FFN/MoE and residual-policy modules
│   ├── encoder.py               # TransformerEncoderLayer: self-attention and FFN
│   ├── decoder.py               # TransformerDecoderLayer: self/cross-attention and FFN
│   ├── mixing.py                # MixingTransformer: sequence-then-variate attention for [B,V,N,D]
│   └── axis_attention.py        # Sequence/variate attention reshaping and masks
├── attention_backends.py        # Lazy attention backend selection and materialization
└── runtime/                     # Execution helpers without concrete stack imports
    ├── execution.py             # Sublayer normalization and residual execution
    ├── checkpointing.py         # Stack layer invocation and checkpoint replay
    ├── forward.py               # Per-layer execution, LayerResult, and StackTrace
    ├── preparation.py           # Encoder inputs, patch masks, decoder call state
    ├── contiguous.py            # Masked-horizon preparation, projection, and quantile loss
    ├── decoding.py              # GenerationEngine, beam search, speculative decoding
    ├── routing.py               # Mixture-of-Depths gather/scatter helpers
    ├── mtp.py                   # MTP target validation and horizon alignment
    ├── cache.py                 # DecoderCacheManager
    ├── contracts.py             # DecoderOwner protocol
    ├── state.py                 # Typed incremental decoder state
    ├── residual_state.py        # Attention-residual accumulation state
    └── outputs.py               # Structured outputs and decoder output assembly
```

To trace a Mamba3 encoder layer, start with its description in
[blocks/specs.py](blocks/specs.py). [blocks/options.py](blocks/options.py)
translates the description into layer settings. The selected
[factory](sequence_mixers/builtins.py) constructs the
[Mamba3 block](../sequence/mamba/mamba3.py) and the
[adapter](sequence_mixers/adapter.py) handles padding and scan direction.
Custom mixers enter through `register_sequence_mixer`.

The stack modules (`base.py`, `encoder.py`, `decoder.py`) compose individual
`layers/` and call `runtime/` helpers. Layers depend on the config, attention
backends, and runtime execution, without importing the concrete model stacks.
Runtime helpers use protocols when they need a stack collaborator. Layer-level
residual execution does not import stack-level checkpoint replay. Preparation
functions normalize inputs and cache coordinates without executing layers;
`forward.py` collects results, and `outputs.py` assembles public outputs. Former
helper imports from `runtime.forward` and checkpointing imports from
`runtime.execution` remain available for compatibility. Reusable
neural modules live in sibling packages such as `foreblocks.nn.attention`,
`foreblocks.nn.embeddings`, `foreblocks.nn.residual`, and `foreblocks.nn.routing`.

Keep per-layer construction and forward behavior in `layers/`; keep layer-stack
orchestration, input/output adaptation, and public model methods in the stack
modules. Tensor preparation, cache handling, and generation algorithms belong in
`runtime/`. The package and `layers/` expose classes lazily, so importing a
layer does not load an encoder or decoder stack. Backend specifications store
implementation paths and resolve classes only when building the selected
backend; configuration validation does not import those implementations.

## Configuration

`TransformerConfig` is one frozen dataclass of flat, typed settings — there
are no nested config objects to build. Every module accepts a config, keyword
overrides, or both; keywords are applied over the config with
`dataclasses.replace`, and the original config is never mutated:

```python
from foreblocks.nn.transformer import TransformerConfig, TransformerEncoder

encoder = TransformerEncoder(input_size=4, d_model=64, residual="mhc")

config = TransformerConfig(
    d_model=64, n_heads=4, attention="gla", attention_pattern="hybrid"
)
encoder = TransformerEncoder(config, input_size=4)
assert TransformerEncoder(config).config is config
```

| Group | Settings |
| --- | --- |
| Shape | `input_size`, `output_size`, `d_model`, `n_heads`, `n_kv_heads`, `num_layers`, `ff_dim`, `dropout`, `activation`, `swiglu`, `max_seq_len` |
| Attention | `attention`, `attention_pattern`, `attention_kernel`, `frequency_modes`, `attention_options` |
| Positions | `position`, `position_scale`, `rope_base`, `rope_scaling`, `rope_scaling_factor`, `rope_original_context_length`, `time_encoding` |
| Normalization | `norm`, `norm_placement`, `norm_eps`, `final_norm` |
| Mixture of experts | `moe_experts` (0 = dense), `moe_top_k`, `moe_latent`, `moe_latent_dim`, `moe_latent_ff_dim`, `moe_aux_weight`, `moe_options` |
| Residual | `residual`, `gate_*`, `mhc_*`, `mod_aux_weight`, `attention_residual_*` |
| Execution | `share_layers`, `loop_steps`, `gradient_checkpointing`, `init_std`, `depth_scaled_init` |
| Encoder input | `patching`, `patch_len`, `patch_stride`, `patch_pad_end`, `channel_fuse`, `variate_*`, `contiguous_decoding`, `quantiles` |
| Decoder | `informer`, `label_len`, `kv_cache` |

Set `cross_attention="gated_delta"` or `cross_attention="gdn2"` on a decoder
or a `DecoderBlock` to read encoder memory using uniform delta writes. The
write rate is 0.5 or 1.0, respectively. Each query reads the same memory
summary. Use `memory_key_padding_mask` to exclude encoder tokens. During incremental evaluation with gradients disabled, the layer reuses the
summary while the encoder memory, padding mask, projection weights, and
autocast dtype are unchanged. Inputs created in `torch.inference_mode()`
have no mutation counter, so the layer recomputes their summary. Training,
cache reordering, and cache restoration also recompute it.

All seven linear backends use the configured RoPE base and scaling when
`position="rope"`. Earlier versions ignored rotary positions in DeltaNet,
gated DeltaNet, and Kimi. Use `position="none"` on those layers to retain
their earlier behavior. Rebuild streaming caches after changing positions.
Earlier RDA, GLA, and PGDN layers used base 10000 and unscaled frequencies.

Select `attention="gdn2"` (alias `gated_deltanet2`) for causal self-attention
with separate channel-wise erase and write gates. In a declarative block, use
`GatedDeltaNet2(heads=4, position=RoPE())` for the same mixer with rotary
positions, or omit `position` for its native recurrence. Decoder state carries the
recurrent matrix, short-convolution history, and valid-token RoPE positions.
GDN2 and GatedDeltaNet store their recurrent matrices in FP32 for FP16 and BF16 activations. This
uses four bytes per state element and preserves small decays across decoder
calls. Existing half-precision states are promoted when read.
Previously the standalone GDN2 backend ignored its RoPE setting. To reproduce
that behavior for existing checkpoints, select `pos_encoding_type="none"`.

For rotary self-attention, set `xpos_scale_base` to a positive value (for example, 512) to enable XPos query and key scaling. The default is `None`.

For YaRN, set `rope_original_context_length` to the pretraining context length
(default 4096). `rope_scaling_factor` controls the extension factor. The
implementation uses the frequency blend in equations 17–20 and the logarithmic
attention scale in the [YaRN paper](https://arxiv.org/html/2309.00071v2).
The `ntk` option uses a fixed scale throughout cached decoding.

**Checkpoint compatibility.** For scaling factors above one, older Foreblocks
checkpoints configured with `ntk` used linear interpolation. Select `linear`
to reproduce that behavior. Older `yarn` configurations used static NTK
frequencies. Select `ntk` to reproduce that frequency schedule.

Settings that only some backends use go through two validated mappings:
`attention_options` (fields of `foreblocks.nn.attention.config`, e.g.
`window_size`, `qk_norm`, `use_mla`) and `moe_options` (arguments of
`FeedForwardBlock`, e.g. `num_shared`, `router_type`). Unknown names raise.
Causal decoder layers always use dropless token-choice MoE routing so future
tokens cannot displace earlier expert assignments. Encoders and noncausal
Informer decoders honor the configured routing and capacity options.

For standard attention, set `attention_options={"gated_attention": True,
"gated_attention_mode": "query_head"}` to compute a sigmoid gate per query
token and head before the output projection. For MoE, set
`moe_options={"router_type": "token_conditioned_auxiliary", "router_aux_num_aux": 4}`
to mix learned auxiliary tokens according to each input and project the sum
of the input and its mixture to expert logits. A single auxiliary token adds
a learned offset to the linear router.

For routers with bias balancing, `moe_router_bias_min_usage` is a fraction of
assignments (default 0.01), capped at the uniform share per routed expert.
Below that floor, the upward bias adjustment grows linearly to twice the
usual step at zero usage. Setting the floor to zero disables the extra boost.

Validation happens when the config is built: invalid values, unknown names,
and incompatible combinations (for example `variate_attention` with a
non-standard residual, or `gradient_checkpointing` with `residual="mhc"`) raise
immediately. `validate_for("encoder" | "decoder")` adds role checks.

Derived views keep one source of truth:

- `config.attention_config(cross=False)` builds the nested `AttentionConfig`
  consumed by `foreblocks.nn.attention` (shape, cache, position, variant,
  features).
- `config.layer_attention(index)` and `config.for_layer(index, dropout=...)`
  resolve the per-depth backend of `attention_pattern` and a scheduled
  dropout. Stacks build each layer from `config.for_layer(index)`, so
  `layer.config` records the layer's effective settings.

`config.to_dict()` / `TransformerConfig.from_dict()` round-trip through JSON,
and configs pickle as plain data.

Modules read settings from `self.config`; nothing is copied onto the module.
Live collaborators are stack constructor arguments, never config fields:
`pos_encoder=`, `gate_scheduler=` (GateSkip budget annealing),
`mod_scheduler=` (Mixture-of-Depths keep rates), and `dropout_schedule=`
(per-layer dropout). A shared layer requires a constant dropout schedule.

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

### Residual policies

`residual` selects exactly one policy, and layers only build that policy's
modules: `gateskip` adds `gate_*` modules, `mhc` adds `mhc_conn_*` hyper
connections, `attention` adds `*_input_residual` modules, and `mod` adds
per-depth routers on the stack.

### Auxiliary losses

Structured encoder and decoder outputs expose differentiable `aux_loss` tensors.
Include them in the training objective, for example
`loss = prediction_loss + output.aux_loss`. MoE and GateSkip terms are collected
per executed layer invocation (including shared layers), averaged over executed
depths, and scaled by `moe_aux_weight`; the depth-router term is scaled by
`mod_aux_weight` and added separately. Checkpointing returns the auxiliary loss
with the hidden states so its gradients survive recomputation.

## Multivariate mixing

Set `variate_attention=True` to preserve input channels as `[B, V, N, D]`
inside the encoder. Each layer attends over the `N` sequence positions
independently per variate, then over the `V` variates independently per
sequence position. The default `variate_fuse="linear"` restores the usual
`[B, N, D]` encoder output; use `"mean"` or `"none"` for masked averaging or
an unfused `[B, V, N, D]` output. Variate attention is always non-causal and
uses no position encoding unless `variate_position=True`.

```python
model = TransformerEncoder(input_size=num_variates, variate_attention=True)
output = model(values).last_hidden_state  # values [B,N,V] -> output [B,N,D]
```

`MixingTransformer` is the lower-level layer for callers that already own
`[B, V, N, D]` tensors.

### Single-pass contiguous decoding

Enable `contiguous_decoding=True` with non-overlapping patches. The forecast
path appends learned missing-value tokens for the complete horizon and runs the
bidirectional encoder/mixing stack once. Targets and past-only covariates are
hidden over the horizon; past-future covariates remain visible.

```python
model = TransformerEncoder(
    input_size=num_targets + num_past_only + num_known_future,
    variate_attention=True,
    contiguous_decoding=True,
    patch_len=32,
    patch_stride=32,
)
quantile_forecast = model.forecast_contiguous(
    target,  # [B, context, targets]
    horizon=128,
    past_only_covariates=past,  # [B, context, past-only]
    past_future_covariates=known,  # [B, context + horizon, known-future]
)  # [B, horizon, targets, len(quantiles)]
```

`contiguous_quantile_loss` computes pinball loss for the configured quantiles.

## Naming convention

These conventions are enforced package-wide. If you're adding a new
`prepare_*`/`*Owner`/`*Strategy` symbol, match the existing one instead of
inventing a fourth variant.

**`Prepared*` dataclasses** — the return type of a public `prepare_*`
function is always named `Prepared<Thing>` (`PreparedEncoderInput`,
`PreparedDecoderState`). If a helper's result isn't worth a dataclass (it's
private, or genuinely just one tensor), don't force-fit `Prepared*` — name it
for what it returns instead. `build_decoder_mtp_targets` in `runtime/mtp.py`,
for example, constructs a bare target tensor rather than a preparation
dataclass.

**`*Owner` Protocols** — every `Protocol` describing "the object a free
function or strategy method is handed as its first argument / `self`" ends
in `Owner` (`LazyAttentionOwner`, `ExecutionOwner`, `LayerInvokeOwner`,
`StackOwner`, `EncoderPreparationOwner`, `DecoderOwner`, `RoutingOwner`,
`MHCConnectionOwner`). This applies uniformly whether the protocol describes a
`self`-type consumed by a mixin method or an external collaborator held by
reference (e.g. `GenerationEngine.decoder: DecoderOwner`). Don't introduce
`*Protocol` or bare interface names for this role.

**`*Strategy` vs `*Mixin` vs `*Cfg`/`*Config`** — three distinct roles, not
synonyms:
- **`*Strategy`**: a composed object, held as an attribute, with behavior
  methods (`ModelLayerInvokeStrategy.run_encoder_layer`,
  `LayerExecutionStrategy.run_block`). Use when the caller needs to hold a
  reference and call into it repeatedly, or when the behavior varies by a
  runtime flag captured in the object (e.g. `use_checkpoint`, `use_mhc`).
- **`*Mixin`**: behavior inherited directly into a layer class
  (`ResidualBlockMixin`, `MHCExecutionMixin`, `LazyAttentionBackendMixin`).
  Use when the methods need direct access to the layer's own attributes via
  `self`, rather than through an `Owner` protocol passed as an argument.
- **`*Cfg`/`*Config`**: plain data, no behavior (`ResidualRunCfg`,
  `TransformerConfig`, `GenerationConfig`). Beyond validation, a config only
  derives values from its own fields (`attention_config`, `for_layer`).

There is no `*Policy` class anywhere in this package — don't add one. The
`residual` setting names a residual policy, but it is a config value, not a
class.

**Verb prefixes** on functions and staticmethods:
- **`build_*`**: constructs and returns an object — an `nn.Module`
  (`build_layer_attention_backend`, `NormWrapper.build`) or an assembled data
  object (`build_decoder_output`). No side effects beyond construction.
- **`prepare_*`**: normalizes/transforms input data into a `Prepared*`
  struct. No model construction, no layer invocation.
- **`run_*`** / **`execute_*`**: performs the actual layer/sublayer
  invocation — effectful, not idempotent to call twice with the same state
  (`run_encoder_layer`, `run_decoder_layer`, `run_block`, `run_mod_layer`,
  `execute_encoder_layer`, `execute_decoder_layer`).

**`MHC*` naming** — `MHCHyperConnection` (`foreblocks.nn.residual.hyper_connections`)
is the concrete learnable module. `MHCConnectionOwner` (`runtime/execution.py`)
is the `Protocol` it satisfies. `MHCExecutionMixin` (`runtime/execution.py`) is
the mixin that drives one through a layer's forward pass. Keep the three-way
split — module vs. protocol vs. execution mixin.

**Encoder/decoder structure.** Both stacks run their layers through
`BaseTransformer._run_layer_stack` and return per-layer `LayerResult`s from
`execute_encoder_layer` / `execute_decoder_layer`. The decoder has state the
encoder doesn't (KV cache, incremental decoding), so `DecoderState`,
`DecoderCacheManager`, and `build_decoder_output` have no encoder counterpart;
only add one if the encoder grows a matching need.

## Dense SwiGLU execution and benchmarks

Dense CUDA FFNs use native linear projections and the existing Triton SwiGLU
gate, avoiding per-forward transposes/copies of all three weight matrices and
a CUDA offsets allocation for a single GEMM group. Parameter names, shapes,
and checkpoint layout are unchanged. Autocast and specialized FP16 accumulation
or shared-weight settings retain the grouped execution path. MoE continues to
use its existing grouped kernels.

Run from the repository root:

```sh
PYTHONPATH=src python benchmarks/attention/bench_transformer.py
PYTHONPATH=src python benchmarks/attention/bench_transformer.py --model decoder --sizes 128:128 256:512
```

The baseline restores the previous grouped dense FFN implementation with
identical weights. The benchmark checks full-stack outputs and parameter
gradients, warms each model, alternates timing order across four rounds, and
reports individual round medians and peak extra CUDA memory. Add `--profile`
for GPU operator timings. Training measurements include gradient clearing,
forward, loss, and backward; they exclude optimizer updates and data transfer.

The benchmark requires finite, nonzero Q/K/V and FFN gradients in both models
and compares unscaled parameter gradients. Explicit FP16 runs use a fixed
loss scale of 1024; no optimizer update or unscaling pass is timed. Both models
include the corrected RoPE and residual-add autograd paths. Earlier backward
timings that used detached attention/residual outputs are withdrawn.

On RTX 5090, PyTorch 2.14.0+cu130, FP16, batch 4, two layers, dropout 0,
representative width 256 / sequence length 512 measurements were:

| Stack | Workload | Grouped FFN | Dense FFN + Triton gate | Speedup |
| --- | --- | ---: | ---: | ---: |
| Encoder | Inference | 0.760 ms | 0.542 ms | 1.40x |
| Encoder | Forward/backward | 2.451 ms | 1.963 ms | 1.25x |
| Decoder | Inference | 1.159 ms | 0.910 ms | 1.27x |
| Decoder | Forward/backward | 3.440 ms | 2.859 ms | 1.20x |

Across encoder width/length pairs 128/128, 256/512, and 512/1024, inference
speedups ranged from 1.11x to 1.40x and forward/backward from 1.15x to 1.25x.
At width 512 / length 1024, peak extra forward/backward allocation decreased
from 241.19 MiB to 233.88 MiB. These are steady-state measurements for explicit
FP16 models, not AMP training or cached generation. Raw samples and environment
details are in `benchmarks/attention/results/transformer_dense_swiglu_rtx5090.json`.

### Training kernel contracts

Triton RoPE propagates input gradients with the transposed rotation kernel.
Both BHTD and BTHD layouts, partial rotary dimensions, interleaved dimensions,
conjugate mode, separate Q/K tables, and per-batch offsets retain their input
gradients. Cosine/sine caches are fixed; trainable caches are rejected. In-place
RoPE supports nonleaf tensors and rejects leaves (including leaf views) before
modifying them. RoPE caches created in inference mode are rebuilt before a
gradient-enabled forward, including evaluation with gradients.

The zero-dropout Triton residual-add path passes gradients to both inputs.
Small FP16/BF16 RMSNorm fallbacks accumulate in FP32 to avoid intermediate
overflow in forward and backward. CUDA transformer tests compare against
differentiable RoPE and residual-add reference paths and explicitly require
nonzero attention-projection gradients. The native RoPE path also preserves
projection strides, avoiding layout copies before SDPA.

### Frozen-checkpoint context extension on ETTh1

A one-layer, 32-dimensional Transformer encoder trained on 96 hourly observations
predicts the next 24 oil temperatures as corrections to the previous day's values.
At evaluation, each of three frozen checkpoints uses identical forecast origins
for every history length and scaling method. Validation at the training length
selects the checkpoint. The longer runs use 192 hours and a scaling factor of two.

| History | RoPE scaling | Standard MSE | GDN2 MSE | Standard latency (ms) | GDN2 latency (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 96 | None | 0.05918 | 0.08017 | 0.306 | 1.062 |
| 192 | None | 0.05929 | 0.08143 | 0.306 | 1.186 |
| 192 | Linear | 0.05927 | 0.10393 | 0.306 | 1.182 |
| 192 | Static NTK | 0.05932 | 0.08477 | 0.307 | 1.188 |
| 192 | YaRN | 0.05930 | 0.10359 | 0.306 | 1.174 |

MSE uses the training set's target variance for normalization. The previous-day
forecast alone scored 0.04582. Both encoders had their lowest mean error at the
96-hour training length. For GDN2, switching to linear or YaRN scaling at
evaluation increased the 192-hour error. This experiment uses frozen weights.

Both encoders use the same training windows, optimizer settings and model width.
The standard forecaster has 21,592 parameters and GDN2 has 17,188. Latency covers
one full FP32 forecast for 32 windows on an RTX 5090. Values are medians across
three checkpoints, each measured over 50 synchronized runs after 10 warmups.
Input preparation and host transfers are outside the timed region.

Reproduce with `PYTHONPATH=src python benchmarks/attention/forecast_rope_extension.py ETTh1.csv --attention standard`
and repeat with `--attention gdn2`.
[Standard results](../../../../benchmarks/attention/results/etth1_rope_extension.json) ·
[GDN2 results](../../../../benchmarks/attention/results/etth1_gdn2_rope_extension.json)
