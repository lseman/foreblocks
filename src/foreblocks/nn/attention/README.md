# foreblocks.nn.attention

Multi-backend attention: dense SDPA/flash/flex kernels, sparse variants
(sliding window, NSA, MoBA, ProbSparse), linear-attention backends (GLA,
DeltaNet, GatedDeltaNet, GatedDeltaNet2, PGDN, Kimi/KDA, RDA), spectral attention
(Fourier/DWT/autocorrelation), and paged/static KV caching with optional
attention-matching compaction.

## Directory structure

```text
attention/
├── __init__.py             # Lazy public exports
├── config.py, enums.py     # Grouped configuration and typed choices
├── compat.py               # Legacy configuration conversion
├── layer.py                # AttentionLayer composition interface
├── multihead.py            # MultiAttention public API and forward orchestration
├── construction/
│   ├── settings.py         # Dimensions, KV grouping, compaction and variant settings
│   └── modules.py          # Projection, position and spectral module registration
├── _linear_backends.py     # Lazy implementation paths, aliases and state keys
├── _grouped.py             # Grouped matrix products shared by eager and decoder paths
├── features.py             # Feature initialization, score/output transforms, masks
├── cache/                  # KV providers, storage, selection, decode, compaction
│   └── runtime.py          # Private cache lifecycle and compaction coordination
├── execution/              # Backend capabilities and kernel dispatch
├── preparation/            # QKV projections, positions, masks, shared pipeline
│   ├── pipeline.py         # Packed layouts and QKV preparation
│   └── position.py         # Shared rotary construction and position transforms
├── variants/               # Dense, sparse, windowed, and spectral strategies
│   └── registry.py         # Lazy factories, aliases and construction policies
└── algorithms/
    ├── linear/             # Linear-attention backends and common execution
    └── spectral/           # Autocorrelation, Fourier, and wavelet algorithms
```

`MultiAttention` registers its trainable components directly on the owner.
Construction helpers take the grouped configuration and preserve parameter
names and initialization order. To trace a forward pass, start at
`MultiAttention.forward`, follow the selected algorithm in `variants/`, then
inspect `preparation/` for tensor layout, `cache/` for KV state, or `execution/`
for kernel selection.
For a built-in variant, declare its aliases and lazy import in
[variants/registry.py](variants/registry.py). The same entry selects whether
the owner allocates QKV projections and checks optional kernel availability.
[construction/settings.py](construction/settings.py) resolves dimensions and
validates options before [construction/modules.py](construction/modules.py)
allocates weights. Keep registration order stable for seeded initialization.

Optional external adapters belong under `foreblocks.integrations`.

Package exports, built-in variant factories, and linear backend selection import
implementations on demand. Importing configs does not load `MultiAttention`,
and constructing standard attention does not load linear or spectral algorithms.
The same public import paths still resolve to the concrete implementation classes.
Backend capability discovery lives in `execution/backends.py`.

Transformer layers build these modules through
`foreblocks.nn.transformer.attention_backends`. Keep transformer stack and
layer orchestration in `transformer/`, and shared attention behavior here.

## Causal execution

Uncached forwards use a scalar zero position offset instead of creating cache
position tensors. Eligible causal SDPA calls use `is_causal=True` without a
dense additive mask. Explicit attention/padding masks retain their composition
path; cached offsets and custom score transforms retain the existing dispatch
rules. Cross-attention does not acquire a causal mask from this fast path.

Run `benchmarks/attention/bench_causal_sdpa.py` to compare eager and SDPA full
attention latency and peak temporary CUDA memory on the same model weights.
This measures attention forwards, not a full transformer training workload.

## Linear attention state and masks

Pass a mutable `layer_state={}` on the first streaming call and reuse it across
prefill chunks and decode steps. Preserve the complete returned dictionary when
one is returned: it includes short-convolution history as well as recurrent
memory. `ModernLinearAttention.reset_state(state)` clears the selected backend's
memory, convolution history, and RoPE position while preserving unrelated entries.
All seven linear backends use absolute RoPE offsets across calls. State retains its
autograd history; detach its tensors explicitly when truncating backpropagation.

Linear backends accept empty masks and redundant causal masks (boolean blocked
entries, or additive zero/negative-infinity entries). Arbitrary pairwise masks
raise `ValueError`, since the recurrent algorithms cannot represent them.
RDA supports noncausal execution; the gated/delta backends remain causal scans.

All linear backends accept boolean `key_padding_mask` tensors shaped `[B,T]`
on the input device. In causal self-attention, `True` denotes an absent step:
it produces zero output and does not write, erase, decay, or advance recurrent
memory, short-convolution history, or RoPE positions. Left padding, right
padding, interior gaps, and entirely padded sequences follow the same rule.
Masked inputs are cleared before projections so padded NaNs cannot contaminate
valid outputs or gradients. After masked calls, RoPE position counters can
be per-sequence tensors because each batch member may have consumed a different
number of valid tokens. Unmasked execution retains its existing fast paths;
masked short convolutions compact valid tokens per sequence before dispatch.

For noncausal RDA and the gated-delta cross-attention approximation, the mask
applies to encoder keys/values only; query positions are independent of that
memory mask. GatedDeltaNet and GDN2 summarize encoder memory in blocks of
64 with a unit-triangular solve, then read all decoder queries from the final
state in one matrix multiplication. Both paths accumulate in at least FP32.
The uniform write rates are 0.5 for GatedDeltaNet and 1.0 for GDN2. A causal
pairwise mask over distinct encoder memory is rejected because each query
reads the same completed memory state.

RFF projections are registered buffers and move with the module's device and
dtype. Their random basis is saved in checkpoints. Kimi short convolution uses
one causal padding operation and one SiLU activation.

`benchmarks/attention/bench_linear_attention.py` reports module auto-dispatch
latency separately from kernel-only latency. Kernel comparisons use identical
inputs, numerical output/state checks, and Q/K/V gradient checks with
`--backward`. Its eager sequential reference is a correctness baseline, not an
optimized performance target. FLA is optional; unavailable kernels are reported
explicitly. The local recurrent Triton linear scan is dispatched automatically
only for single-token calls; longer scans can be benchmarked through the explicit
kernel API.

The FlexAttention backend builds a `BlockMask` and compiles the attention call.
It uses SDPA when training attention dropout is nonzero or head dimensions are
below 16, preserving semantics for operations/shapes unsupported by FlexAttention.

### Accelerated linear and MoE blocks

The recurrent linear Triton API accepts `initial_state=(key_sum, kv_sum)` and
`output_final_state=True`. It returns `(output, (next_key_sum, next_kv_sum))`;
the new state uses fp32 and does not mutate or alias the input state. This is an
inference API. RDA cached single-token calls select it automatically; training
and longer cached chunks keep the differentiable torch scan.

`fused_rmsnorm_sigmoid_gate` supports gradients for inputs, gates, and per-head
weights. Pass `gate_activation="sigmoid"` or `"silu"` for raw gate logits;
the default `"identity"` preserves the original preactivated-gate convention.
Gated Delta, GDN2, and Kimi use fused sigmoid gating in training and inference.

Linear-attention short convolutions share Mamba's differentiable Triton
convolution during training. Their inference kernel combines convolution,
SiLU, and raw-history updates without concatenating a history tensor. Q/K
normalization remains a separate operation. Set
`FOREBLOCKS_DISABLE_TRITON_SHORT_CONV=1` to force the torch reference.

`grouped_mm_varM(..., backend="persistent")` uses a fixed worker pool over
actual expert tiles, including for input gradients. `backend="legacy"` keeps
the rectangular launch; `"auto"` uses persistent scheduling for at least 16
experts and at most 128 packed rows per expert on average. Larger groups retain
the legacy launch because the measured persistent advantage was limited to
short groups. The explicit selection supports other hardware/workload tuning.

Run `PYTHONPATH=src python benchmarks/attention/bench_acceleration.py --output
results.json` for value-checked timings and peak temporary memory. It covers
sparse windows, norm/gate forward and backward, stateful decode, grouped GEMM,
and short-convolution updates. Compilation and autotuning are warmed first.

## Grouped KV heads and local windows

SyPE rotates queries and keys with their own head counts. KV projections and
caches retain `n_kv_heads`; head repetition happens only for attention execution.
Sliding-window attention supports both grouped-query and multi-query layouts.

Window masks mark blocked positions internally and are inverted for SDPA's
allowed-position convention. Manual query chunks cover the union of their local
windows, honor each sequence's absolute cache offset, and return full attention
weights when requested. Fully masked rows produce zero attention updates and
finite gradients in both execution paths.

On CUDA, the `auto` and `flex_attention` backends use direct block-sparse
predicates for sliding and dilated windows when dropout is inactive, head
dimensions are at least 16, and weights are not requested. This path does not
construct a dense window mask or repeat KV heads. Static predicates cache up
to eight block masks per implementation; offsets, user masks, and padding
rebuild the mask so streaming calls cannot reuse stale positions. Dropout,
small heads, CPU execution, and attention-weight requests retain the existing
paths. Dilated windows honor absolute cached query positions in both paths.

## Naming convention

This package shares `transformer/`'s conventions (see
`../transformer/README.md`) for the roles they have in common. Where this
package needed its own answer, it's recorded here — don't reintroduce the
inconsistency these fixed.

**`*Owner` Protocols** — every Protocol describing a collaborator object
handed to a strategy/mixin ends in `Owner`: `LazyAttentionOwner`,
`KernelDispatchOwner`, `AttentionOwner`, `ProjectionOwner`,
`_GatedDeltaOwner`. This applies whether the object is passed as a
constructor argument held by reference (`QKVProjector.context:
ProjectionOwner`) or mixed in as `self` (`_GatedDeltaOwner` for
`GatedDeltaExecutionMixin`) — same convention, same reasoning as
`transformer/`'s `DecoderOwner`. `MultiAttentionOwner` (`variants/base.py`)
is the sole concrete adapter implementing `AttentionOwner`; its name mirrors
the Protocol it implements rather than being called an "adapter" or
"context" — do the same for any future adapter of an `*Owner` Protocol.

**Linear attention backends** use the class suffix `Backend`. Add the import
path and owned cache keys to `_linear_backends.py`. Keep the primary state key
first and list alternate names in `LINEAR_ALIASES`. Constructors own defaults.
`algorithms/linear/wrapper.py` translates explicit overrides and handles the
shared forward and reset APIs. The gated DeltaNet variants share projections,
decay initialization, output gates and cross-attention in `gated_common.py`.

When exposing a backend to transformer layers, register it in
`transformer/attention_backends.py`. Choose wrapped or direct construction
deliberately because wrapped weights have an extra `impl.` prefix.
Run `tests/foreblocks/nn/attention/test_linear_contracts.py` to check chunked
execution, reset behavior and alias compatibility.

**Variant implementations always end in `AttentionImpl`**:
`StandardAttentionImpl`, `SlidingWindowAttentionImpl`,
`DilatedSlidingWindowAttentionImpl`, `MoBAAttentionImpl`, `NSAAttentionImpl`,
`ProbSparseAttentionImpl`, `SoftpickAttentionImpl`, `SpectralAttentionImpl`.
This was already consistent except one outlier (`NSAImpl`, missing
"Attention") which is now `NSAAttentionImpl`.

**Verb prefixes for "construct a new instance"**: `build_*` (or a bare
`.build()` staticmethod) is the only verb for pure construction —
`NormWrapper.build`, `FeatureMapRegistry.build`,
`LayerAttentionBackendSpec.build`, `build_attention_mask`. Two verbs that
look like construction but aren't are deliberately different:
`PagedKVCache.ensure()` is get-or-create (idempotent lookup against
existing `layer_state`, not unconditional construction — keep calling it
`ensure`, not `build`), and `DensePagedStorage.allocate()` /
`LatentPagedStorage.allocate()` specifically reserve tensor memory —
`allocate` is the more precise term here than the generic `build`, so it
stays. Don't "fix" either of these to `build_*`; they're named for a reason.

## Known exceptions (not naming bugs — read before "fixing")

**`kimi.py` doesn't use `gated_common.py`'s shared classes.**
`GatedDeltaExecutionMixin`/`CausalDepthwiseConv`/`HeadRMSNorm` are shared by
`GatedDeltaNetBackend` and `GatedDeltaNet2Backend` (both were previously
wrapping them in pointless pass-only subclasses — removed; they now use the
shared classes directly). `KimiAttentionBackend` has its own
`_ShortConv1d`/`_HeadwiseRMSNorm` instead. This is intentional, not
leftover duplication: `_ShortConv1d` supports streaming-decode arguments
(`cache`, `output_final_state`) that `CausalDepthwiseConv` doesn't expose in
that form; packed `cu_seqlens` inputs are rejected. `_HeadwiseRMSNorm`'s weight-broadcast shape assumption differs
from `HeadRMSNorm`'s. Don't collapse these onto the shared classes without
first giving `CausalDepthwiseConv`/`HeadRMSNorm` a superset interface and
running a numerical-parity check against `kimi.py`'s current output — the
two aren't drop-in equivalent today.

**Compaction config lives in `AttentionCacheConfig`, not a separate
dataclass.** `AttentionMatchingCompactor` used to take its own
`AttentionMatchingConfig` with fields (`keep_ratio`, `trigger_len`, ...)
that duplicated `AttentionCacheConfig.matching_*` under different names —
three copies of the same five numbers by the time they reached the
compactor. `AttentionMatchingCompactor.__init__` now takes those five
values as keyword arguments directly; `MultiAttention` passes its already-
unpacked `self.attention_matching_*` attributes straight through. If you
add a new compaction knob, add it to `AttentionCacheConfig.matching_*` and
thread it the same way — don't reintroduce a parallel config object.

## Scope of the two attention interfaces

`MultiAttention` is the configured attention engine used by transformer layers.
`AttentionLayer` in `layer.py` is the separate public interface used by block
compositions and the root package. Its projection layout, method names, and
mask behavior differ; it is not an alias for `MultiAttention`. Keep its public
constructor and checkpoint structure separate until an explicit migration is
provided. Algorithm implementations remain grouped by mathematical family;
cache storage stays independent of transformer stack state and generation.

## Execution fast paths

Unmasked causal calls use native causality for SDPA and registered backends
that declare `supports_native_causal=True`. Custom backends default to the
existing explicit-mask contract. FlashAttention uses SDPA for rectangular
uncached causal calls to preserve this API's upper-left causal alignment.

Explicit `backend="sdpa"` supports per-batch cache offsets, static-cache padding,
and ALiBi through an additive bias. In low precision, the bias is centered on
the closest visible key before conversion to the kernel dtype. Requests for
weights or learned score transforms use eager execution.

Eager grouped-query attention keeps keys and values at their original head
count. Each group of query heads shares one matrix multiplication with its KV
head. The dispatcher restores the query head axis before masking, so per-head
masks and returned weights retain shape `[B, Hq, Tq, Tk]`. The score matrix
still grows with both sequence lengths.

To reproduce the cached comparison, run
`PYTHONPATH=src python benchmarks/attention/bench_cached_sdpa.py --lengths 1024 8192`.
On an RTX 5090 with PyTorch 2.14, FP16, batch 4, eight query heads, two KV
heads and head width 64, the 8,192-key eager kernel went from 129 to 33 MiB
of peak temporary allocations and from 0.198 to 0.107 ms median latency.
The full eager static-cache module went from 0.311 to 0.292 ms. These
measurements compare repeated and grouped KV on a single GPU.

For cached single-token CUDA inference, `auto` can use a two-stage Triton
kernel. It handles FP16 and BF16, head widths 32/64/128, 128–8,192 keys,
grouped KV heads, per-batch offsets, and optional padding and ALiBi. The first
stage reads KV heads directly and computes FP32 softmax statistics per 64 keys.
The second merges the numerators and denominators. Fully blocked rows return
zero. Training, pairwise masks, and unsupported shapes retain their existing paths.

On an RTX 5090, batch 4, eight query heads, two KV heads, width 64 per head,
4,096 cached keys and FP16, the whole static-cache attention module took
0.275 ms eager and 0.172 ms with automatic dispatch for RoPE. With ALiBi it
took 0.247 ms eager and 0.129 ms with automatic dispatch. The isolated ALiBi
kernel dispatch took 0.112 ms eager and 0.023 ms with the split-K kernel.
Module timings include projections, position handling, cache writes, padding
and output projection. They exclude decoder cross-attention and feedforward.

Run `PYTHONPATH=src python benchmarks/attention/bench_cached_sdpa.py` with
and without `--alibi` to reproduce. Raw latency and peak allocation are in
`benchmarks/attention/results/cached_decode_rtx5090.json`.

Static caches snapshot each sequence's start position before writing a chunk.
Chunk-local attention and padding masks are placed at that sequence's write
offset. Supply a full-capacity padding mask to also block previously cached
keys. Standard RoPE can build its tables for the static capacity up front.

With multi-head latent attention (MLA), uncached calls use the prepared keys
directly. Dense and paged latent caches reapply key normalization and RoPE
after up-projection. SyPE and custom position transforms use projected KV
storage for new caches because they can depend on the original token inputs.
Paged streaming attention accumulates its softmax denominator before dropout
and applies ALiBi, learned temperature and soft capping to the reconstructed
scores. These corrections can change outputs from existing weights.

## Checkpointed Kimi and PGDN training

The native Triton scan in `kernels/attention/delta_train.py` saves one FP32
memory matrix every eight tokens and a prediction error per value. Backward
replays each eight-token block from its checkpoint and propagates gradients
through the output and final memory. Replay never divides by a decay or
write gate, so zeros are valid. Kimi combines the read and write gradients
for its shared key. PGDN keeps them separate so gradients flow through its
preconditioner and statistic. PGDN computes statistics with the existing
batched bidiagonal solve.

The scan runs in eager CUDA chunk mode with FP32 recurrence inputs, including
eligible autocast calls. Key widths are 16, 32 or 64. Value widths must be
multiples of 32 through 128. Token counts must be multiples of eight from 64
through 2,048 for Kimi or 1,024 for PGDN. Other shapes keep the existing paths.
FLA dispatch retains priority where eligible. This scan supports first-order
gradients. Pass `use_triton=False` to `ModernLinearAttention` for Kimi or PGDN
to disable these native scans, including their inference kernels.

The following table compares complete FP32 layers with the scan disabled
and enabled on an RTX 5090 with PyTorch 2.14.0+cu130 and no FLA. It uses
batch 4, width 256, four heads, chunk size 64, five warmups and 25 timed
iterations. Times include forward, loss and backward. Extra memory measures
peak CUDA allocation above the starting model and inputs.

| Layer | Tokens | Median ms | Extra MiB |
| --- | ---: | ---: | ---: |
| Kimi | 64 | 3.815 → 1.703 | 34.76 → 10.02 |
| Kimi | 256 | 5.580 → 1.714 | 138.75 → 37.34 |
| Kimi | 1,024 | 13.531 → 2.931 | 549.91 → 146.61 |
| PGDN | 64 | 3.234 → 2.405 | 11.37 → 11.62 |
| PGDN | 256 | 4.263 → 2.487 | 44.59 → 44.31 |
| PGDN | 1,024 | 6.871 → 3.943 | 177.48 → 170.41 |

Run the following command with and without `--no-delta-scan` and compare
the `train` rows. Compilation and optimizer steps are excluded.

```sh
PYTHONPATH=src python benchmarks/attention/bench_linear_modules.py \
    --backends pgdn kimi --lengths 64 256 1024 --iters 25 --no-delta-scan
```

## Native linear attention performance before the training scan

DeltaNet, Gated DeltaNet, GDN2, PGDN and Kimi share the triangular solve in
`algorithms/linear/delta_chunks.py`. Each chunk's update is affine in the
incoming memory. Solving for both coefficients across all chunks leaves only
the state transfer and output assembly in the loop. PGDN also batches the
bidiagonal statistic solve. GLA batches local scores and state contributions.
RDA computes exclusive prefix sums in groups to bound temporary state storage.

Run `PYTHONPATH=src python benchmarks/attention/bench_linear_modules.py` in
an environment without FLA to reproduce the native workload. The table gives
median CUDA milliseconds before and after batching and Kimi scan tuning.
It covers complete FP32 attention modules on an RTX 5090, PyTorch 2.14.0+cu130,
batch 4, 1,024 tokens, width 256, four heads, chunk size 64, no dropout,
five warmups and 15 timed iterations. Training includes forward, loss and
backward for inputs and parameters. It excludes optimizer steps.

| Backend | Inference ms | Forward/backward ms | Extra inference MiB |
| --- | ---: | ---: | ---: |
| RDA | 1.626 → 0.387 | 6.542 → 2.605 | 32 → 40 |
| GLA | 2.112 → 0.564 | 7.937 → 3.821 | 33 → 52 |
| DeltaNet | 2.084 → 1.280 | 7.983 → 3.371 | 25 → 73 |
| Gated DeltaNet | 3.020 → 1.016 | 13.486 → 4.532 | 44 → 85 |
| GDN2 | 2.842 → 1.212 | 11.740 → 4.865 | 53 → 93 |
| PGDN | 4.320 → 1.312 | 16.492 → 5.628 | 25 → 89 |
| Kimi | 0.856 → 0.683 | 174.116 → 11.883 | 41 → 41 |

Batched execution retains more simultaneous intermediates for inference.
Kimi uses tiles of up to 16 steps for channel decay. Its peak extra training
allocation decreased from 619 to 550 MiB. See
`benchmarks/attention/results/linear_modules_rtx5090.json` for both lengths.
The individual studies below describe earlier versions and their own baselines.

## Stateful linear attention

RDA multi-token stateful calls use chunked normalized attention rather than
materializing a cumulative `[B,H,T,F,D]` key/value outer product. The shared
`chunked_causal_linear_attn` operator accepts keyword-only `initial_state=(z,S)`
and `output_final_state=True`, where `z` is `[B,H,F]` and `S` is `[B,H,F,D]`.
Defaults preserve the existing output-only API. States accumulate in at least
FP32 (FP64 input remains FP64), input states are not modified, and gradients
flow through state into preceding chunks. Single-token no-grad CUDA execution
retains its fused recurrent Triton dispatch. Padding and positional offsets
continue to be handled by the module.

Gated DeltaNet and Gated DeltaNet2 share `HeadRMSNorm`: their fallback now uses
FP32 intermediates for FP16/BF16 and broadcasts per-head weights instead of
repeating them for each batch. Both explicit `[B,H,T,D]` and flattened
`[B*H,T,D]` head layouts retain output and weight gradients.

Run `PYTHONPATH=src python benchmarks/attention/bench_stateful_rda.py` from the
repository root. It compares complete RDA modules with identical weights and
initial states, including projections and feature maps. It verifies outputs,
final states, and all parameter gradients, alternates timing order across four
rounds, and reports peak extra CUDA allocations. Training includes gradient
clearing, loss, and backward, excluding optimizer updates and transfers.

RTX 5090, PyTorch 2.14.0+cu130, FP32 with TF32 disabled, batch 4, width 256,
four heads, 1,024-token stateful call, dropout 0:

| Workload | Cumulative state | Chunked state | Speedup | Peak extra allocation |
| --- | ---: | ---: | ---: | ---: |
| Inference | 1.776 ms | 0.802 ms | 2.21x | 792.00 → 32.25 MiB |
| Forward/backward | 4.661 ms | 3.340 ms | 1.40x | 1,312.25 → 73.16 MiB |

The bounded-memory path trades latency for memory on short chunks: at 128
tokens, inference was 0.154 → 0.170 ms and forward/backward 0.656 → 0.749 ms.
These measurements cover stateful multi-token RDA, not other linear-attention
algorithms or end-to-end transformers. Raw samples and smaller workloads are
in `benchmarks/attention/results/stateful_rda_rtx5090.json`.

## DeltaNet and GLA chunk fallbacks

DeltaNet solves its unit-lower-triangular WY system directly for pseudo-values,
rather than forming an explicit inverse and multiplying it by the update.
The solve uses at least FP32 and preserves FP64 inputs. DeltaNet and GLA pad the final
partial block with neutral steps for batched products and trim its outputs.
Initial states remain unmodified and gradients pass across streamed calls.
FLA dispatch and parameter/checkpoint layouts are unchanged.

Benchmark complete modules with the FLA path disabled explicitly:

```sh
PYTHONPATH=src python benchmarks/attention/bench_linear_chunk_fallbacks.py --backend deltanet
PYTHONPATH=src python benchmarks/attention/bench_linear_chunk_fallbacks.py --backend gla
```

The baseline implementations live only in `benchmarks/attention/delta_reference.py`
and `gla_reference.py`. The benchmark checks outputs, final state, and all
parameter gradients, alternates four timing rounds, and reports peak extra CUDA
allocation. Optimizer updates and data transfers are excluded. Independent tests
compare outputs, final states, and gradients of inputs, gates, and initial state
against sequential recurrences on CPU and CUDA in FP32 and FP64.

RTX 5090, PyTorch 2.14.0+cu130, FP32, TF32 off, FLA disabled, batch 4,
width 128, four heads, chunk size 64, sequence length 1,024, dropout 0:

| Backend | Workload | Previous fallback | Optimized fallback | Speedup |
| --- | --- | ---: | ---: | ---: |
| DeltaNet | Inference | 2.670 ms | 1.887 ms | 1.41x |
| DeltaNet | Forward/backward | 9.591 ms | 8.039 ms | 1.19x |
| GLA | Inference | 2.415 ms | 1.898 ms | 1.27x |
| GLA | Forward/backward | 9.284 ms | 7.905 ms | 1.17x |

DeltaNet's peak extra forward/backward allocation fell from 65.54 to 59.17 MiB;
GLA's fell from 59.59 to 57.47 MiB. These measurements cover full attention
modules using the fallback, not FLA or full transformer stacks. Raw samples,
including shorter sequences and partial chunks, are recorded in
`benchmarks/attention/results/linear_chunk_fallbacks_rtx5090.json`.

## Batched padded short convolution

The shared padded `streaming_causal_conv1d` path compacts valid tokens with
batched cumulative positions and scatter/gather operations. It no longer loops
over batch rows or uses per-row `nonzero()`, removing CUDA synchronization and
multiple convolution launches per sequence. Padding neither contributes to
convolution nor advances its raw-input history. History is gathered at each
sequence's valid-token count, including entirely padded rows. Input, weight,
bias, and initial-history gradients remain differentiable. This helper serves
DeltaNet, Gated DeltaNet, Gated DeltaNet2, and Kimi; their separate module and
checkpoint layouts remain intact. The unmasked path is unchanged.

Benchmark the effect in complete padded DeltaNet modules:

```sh
PYTHONPATH=src python benchmarks/attention/bench_masked_short_conv.py
```

The baseline uses the previous row-wise helper retained only in
`benchmarks/attention/short_conv_reference.py`. Both models use the same current
DeltaNet chunk implementation, weights, inputs, initial recurrent state, and
padding mask. The benchmark checks outputs, recurrent and convolution states,
and all parameter gradients, alternates four rounds, and excludes transfers and
optimizer updates.

RTX 5090, PyTorch 2.14.0+cu130, FP32, TF32 off, FLA disabled, width 128,
four heads, sequence length 128, 32 sequences, dropout 0, random 30% padding
with the first sequence entirely padded:

| Workload | Row-wise | Batched | Speedup | Peak extra allocation |
| --- | ---: | ---: | ---: | ---: |
| Inference | 5.740 ms | 0.704 ms | 8.15x | 25.70 → 25.70 MiB |
| Forward/backward | 21.060 ms | 2.339 ms | 9.00x | 63.94 → 75.96 MiB |

Batched buffers trade additional training memory for reduced latency. These
measurements cover padded DeltaNet modules, not end-to-end transformer stacks
or a measured speedup for every consumer of the helper. Raw timing samples and
batch sizes 4 and 16 are in
`benchmarks/attention/results/masked_short_conv_rtx5090.json`.

## Kimi decay correctness and recurrent fallback

Kimi's decay gate uses `g = -exp(A_log) * softplus(f_proj(x) + dt_bias)`,
matching the parameter's log-rate initialization and the module's documented
formula. The previous implementation multiplied by `A_log` itself; negative
learned values could produce positive log-decay before clamping. Gate arithmetic
now uses at least FP32 while preserving FP64 inputs, and `safe_updates` still
clamps the per-step decay to `[alpha_min, 1]`. Analytical tests verify decay
values and the log-rate gradient. **Existing Kimi checkpoints remain loadable,
but this correctness fix changes their decay behavior and predictions.**

The fallback recurrence combines erase and write into
`S_next = alpha * S + k outer (beta * (v - k^T(alpha * S)))`, avoiding a second
outer-product update. Short sequences and recurrent mode retain the sequential
reference. The native chunk solver uses products of per-channel gates over
causal intervals, including exact zero decay. FP32 chunk
execution uses the native path to preserve accuracy across streaming splits.
FP16 and BF16 chunks remain eligible for FLA. Kimi's separate head-normalization interface remains in
place, with FP32 intermediates for FP16/BF16.

```sh
PYTHONPATH=src python benchmarks/attention/bench_kimi_updates.py
```

The benchmark uses the corrected decay formula in both models and compares
the old two-update recurrence with native chunk execution. The historical
measurements below predate the batched solve. It checks outputs,
final state, and all parameter gradients, alternates four timing rounds, and
excludes optimizer updates and transfers. Independent FP64 tests compare
outputs, final states, and gradients of all six recurrence inputs on CPU/CUDA.

RTX 5090, PyTorch 2.14.0+cu130, FP32, TF32 off, FLA disabled, batch 2,
width 64, four heads, depthwise short convolution, sequence length 256, dropout 0:

| Workload | Two updates | Combined update | Speedup | Peak extra allocation |
| --- | ---: | ---: | ---: | ---: |
| Inference | 18.882 ms | 9.355 ms | 2.02x | 1.27 → 1.27 MiB |
| Forward/backward | 79.126 ms | 57.842 ms | 1.37x | 11.24 → 7.36 MiB |

These are full Kimi-module fallback measurements, not FLA or transformer-stack
speedups. Raw samples and shorter workloads are in
`benchmarks/attention/results/kimi_updates_rtx5090.json`.

## Gated DeltaNet2 strong-decay stability

The GDN2 chunk fallback no longer forms inverse cumulative decays for the
module's shared per-head decay. With a valid per-step decay of 0.01 and a
64-token chunk, those inverses overflowed even though the sequential recurrence
remained finite. The replacement computes causal decay ratios in log space,
clears noncausal exponents before exponentiation, and solves a unit-triangular
WY system. Prefix decay may underflow to zero without producing infinite
intermediates. Padding preserves the scalar gate's broadcast layout so masked
batches use the same stable path.

Channel-varying decay tensors use the same interval products as Kimi.
The module's learned decay is shared across key channels and uses the
bounded-ratio chunk path. FLA dispatch, checkpoint shapes, and the mathematical
recurrence are unchanged. Tests cover strong and ordinary decay, FP32/FP64,
CPU/CUDA, scalar and channel-varying gates, padding, initial state, and gradients
of inputs, gates, initial state, and full-module parameters.

```sh
PYTHONPATH=src python benchmarks/attention/bench_gdn2_decay.py
```

Full-module benchmark: RTX 5090, PyTorch 2.14.0+cu130, FP32, TF32 off,
FLA disabled, batch 2, width 64, four heads, depthwise short convolution,
1,024 tokens, chunk size 64, dropout 0. Both models use `A_log=-2` to keep
the old baseline finite; the overflowing case is a separate correctness test.
Four alternating timing rounds exclude optimizer updates and transfers.

| Workload | Inverse prefix | Bounded ratios | Speedup | Peak extra allocation |
| --- | ---: | ---: | ---: | ---: |
| Inference | 2.788 ms | 2.619 ms | 1.06x | 6.57 → 6.57 MiB |
| Forward/backward | 12.567 ms | 12.090 ms | 1.04x | 21.41 → 25.01 MiB |

This primarily fixes numerical correctness, with a modest fallback speed gain
and larger training buffers. Raw samples are in
`benchmarks/attention/results/gdn2_decay_rtx5090.json`.

For a sequence that fits inside one chunk, GDN2 training now executes the
triangular solve whenever there are at least two tokens. Inference prefers the
available recurrent kernel and uses the chunk fallback from eight tokens.
On the same GPU and width, with FLA disabled, 64-token inference dropped from
3.300 to 0.469 ms, and forward/backward from 19.715 to 2.008 ms. At eight
tokens the corresponding speedups were 1.46× and 2.10×. GDN and GDN2 keep
the chunk solve in at least FP32 under autocast.

Reproduce with `bench_gdn2_decay.py --baseline recurrent --lengths 8 32 64`.
Raw samples are in `benchmarks/attention/results/gdn2_short_rtx5090.json`.

## Preconditioned Gated DeltaNet

`ModernLinearAttention(..., backend="pgdn")` adds the bounded apply-to-key
(ATK) recurrence from [Preconditioned DeltaNet](https://arxiv.org/abs/2604.21100),
Eq. 9. The scalar preconditioner gates are independent of the main memory
gates. Each step updates a running diagonal key statistic, maps its log value
through a bounded squash, and modifies the **write** key. Prediction still uses
the original read key. The recurrence and squash also follow FLA's
[PGDN reference](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/precond_gated_delta_rule/naive.py).
This backend reuses Foreblocks' GDN projections, short convolutions, sigmoid
output gate, and query scaling convention; it is not an FLA checkpoint adapter.

```python
from foreblocks.nn.attention.algorithms.linear import ModernLinearAttention

attention = ModernLinearAttention(
    128, 4, backend="pgdn", dropout=0, chunk_size=64,
    squash_x=1.5, squash_eps=1e-6, log_atk_scale_init=-0.2,
)
state = {}
y, _, state = attention(x, x, x, is_causal=True, layer_state=state)
# Reuse state for the next chunk; clear it for an independent sequence.
attention.reset_state(state)
```

`TransformerConfig(attention="pgdn")` selects the same backend for transformer
layers, including their default RoPE configuration. PGDN always runs causally;
cross-attention and arbitrary pairwise masks are rejected. `none` and external
`sinusoidal` positions are also supported; ALiBi is unsupported. RoPE positions
count valid tokens independently for each sequence when padding is present.

`pgdn_state` holds `(memory [B,H,Dk,Dv], statistic [B,H,Dk])`; `pgdn_conv` holds
short-convolution history and `pgdn_position` holds the RoPE offset when used.
Padding freezes both recurrent states and convolution history. States accumulate
in at least FP32, preserve FP64, and retain gradients across calls. Detach both
recurrent tensors and convolution history explicitly for truncated training.
Use `layer_state` for streaming: the standalone interface returns the two
recurrent tensors but does not include convolution history or position offsets.

`mode="chunk"` uses a bidiagonal triangular solve for key statistics and a WY
triangular solve for memory updates. It avoids inverse prefix decays, including
under strong forgetting. `mode="recurrent"` uses the sequential recurrence.
`squash_x` must lie in `[1,2]`; `1` gives an identity preconditioner and reduces
the recurrence to GDN. This implementation uses PyTorch on CPU/CUDA and does
not require or dispatch to FLA kernels.

Run the complete-module latency comparison:

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/attention/bench_pgdn.py --iterations 20
```

The benchmark checks PGDN chunk/recurrent outputs, final states and parameter
gradients before timing. GDN uses identical core weights but computes a different
operator. Twenty alternating-order samples follow three warmups per model;
CUDA timings synchronize each call. Forward/backward includes gradient clearing
and loss, excluding optimizer updates and transfers. Dropout is zero and TF32
is disabled. This measures module cost, not forecasting accuracy.

RTX 5090, PyTorch 2.14.0+cu130, FP32, batch 2, width 64, four heads,
256 tokens, chunk size 64:

| Workload | GDN chunk | PGDN chunk | PGDN recurrent |
| --- | ---: | ---: | ---: |
| Inference | 1.197 ms | 1.518 ms | 22.279 ms |
| Forward/backward | 4.662 ms | 5.557 ms | 104.607 ms |

PGDN's chunk path was 14.7x faster than its recurrence for inference and 18.8x
for forward/backward in this workload, while costing 27% and 19% more than GDN,
respectively. Raw samples are in `benchmarks/attention/results/pgdn_rtx5090.json`.
### Held-out ETTh1 forecast

A three-seed comparison used 96 hourly observations of all seven ETTh1 variables
to forecast the next 24 oil-temperature values. A width-32 block and direct
forecast head trained for 300 AdamW updates. Both backends received the same
minibatches per seed. Validation MSE selected a checkpoint every 100 steps.
Scaling used the first 8,640 training hours. Validation and test each covered
the following 2,880 hours, scoring all forecast windows fully inside each split.

| Model | Test MSE (training-standardized target, seeds 17 / 29 / 43) |
| --- | --- |
| Previous day's temperatures | 0.0458 |
| Gated DeltaNet | 0.0666 / 0.0688 / 0.0753 |
| Preconditioned Gated DeltaNet | 0.0845 / 0.0701 / 0.0786 |

The daily seasonal baseline had the lowest error in this short training run.
PGDN remains opt-in. Reproduce with
`PYTHONPATH=src python benchmarks/attention/forecast_etth1.py /path/to/ETTh1.csv`.
The script checks the source file hash. Per-seed checkpoint choices and MAE in
original units are in `benchmarks/attention/results/etth1_gdn_pgdn.json`.

### Paged cache decode

The cache shares a physical page pool across batch rows. Each row owns its
allocated pages, including duplicated beams after reordering. A batched append
checks capacity for every active row before consuming pages.

On an RTX 5090 with eight 512-token FP16 sequences, eight query heads, two KV
heads, head dimension 64, and 16-token pages, the dense page pool used 2.05 MiB
versus 16.38 MiB at baseline revision `1c2ed808`. Median single-token paged
decode took 0.028 ms versus 0.076 ms. Batched latent-cache read and projection
took 0.057 ms versus 3.380 ms. These measurements cover individual operations.
The benchmark and recorded timings are in `benchmarks/attention/bench_page_pool.py`
and `benchmarks/attention/results/paged_pool_rtx5090.json`.
