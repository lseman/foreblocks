---
title: Advanced Mixture-of-Experts (MoE)
description: Comprehensive MoE guide—routers, load-balancing, expert types, shared experts, latent projections, and production tuning.
editLink: true
---

[[toc]]

# Advanced Mixture-of-Experts (MoE) Guide

ForeBlocks implements a production-grade MoE stack with flexible routers, load-balancing strategies, expert types, and auxiliary mechanisms for stable training.

## Architecture Overview

```
Input: [B, T, D]
  ↓
Router (learns per-token scores)
  ↓
Top-k selector (selects top-k experts per token)
  ↓
Dispatcher (routes tokens to experts)
  ↓
Experts (parallel FFNs, only active experts compute)
  ↓
Combiner (weighted sum of expert outputs)
  ↓
Output: [B, T, D]
```

Auxiliary losses computed alongside:
- Load balancing loss (prevent expert collapse)
- Auxiliary expert loss (sparse routing)
- Auxiliary token loss (encourage specialization)

---

## Enabling MoE in Transformers

### Basic Enable

```python
encoder = TransformerEncoder(
    input_size=8,
    d_model=256,
    n_heads=8,
    num_layers=6,
    moe_experts=8,     # Total number of experts
    moe_top_k=2,           # Route to top-k experts per token
)
```

### Full Control (via FeedForwardBlock)

```python
from foreblocks.nn.moe.feedforward import FeedForwardBlock

ffn = FeedForwardBlock(
    d_model=256,
    dim_ff=1024,
    use_moe=True,
    # ── Expert config ──
    num_experts=16,
    num_shared=1,            # Additional shared expert (always active)
    top_k=2,
    use_swiglu=True,         # SwiGLU experts (recommended)
    # ── Router config ──
    router_type="noisy_topk",
    router_temperature=1.0,
    router_perturb_noise=0.01,
    # ── Routing mode ──
    routing_mode="token_choice",  # or "expert_choice"
    # ── Load balancing ──
    load_balance_weight=0.01,
    z_loss_weight=0.001,
    moe_aux_lambda=1.0,
    # ── Latent projection (optional) ──
    moe_use_latent=True,
    moe_latent_dim=128,
    moe_latent_d_ff=512,
    # ── Capacity control ──
    moe_capacity_factor=1.25,
)
```

---

## Router Types

ForeBlocks provides several router implementations in `foreblocks.nn.moe.routers`:

### NoisyTopKRouter (Recommended Default)

```python
router_type="noisy_topk"
router_temperature=1.0          # Gumbel noise temperature
router_perturb_noise=0.01       # Gaussian noise std (jitter)
```

**Behavior:**
1. Compute router logits: `logits = linear(x)`; apply `expert_bias` only when selecting experts
2. Add Gumbel/jitter noise: `logits += torch.randn_like(logits) * jitter`
3. Clamp to `(-1e4, 1e4)` for stability
4. Select top-k (differentiable via Gumbel-max trick)

**Why:** Encourages exploration early, recovers to deterministic routing when trained.

**Features:**
- `input_dropout`: Dropout on input before routing
- `expert_bias_init`: Initial per-expert logit bias for load balancing
- `clamp_range`: Tuple of (min, max) for logit clamping

### StraightThroughTopKRouter

```python
router_type="straight_topk"
router_temperature=1.0
```

Deterministic top-k with straight-through gradient (no noise).

**Pros:** Fast, deterministic, reproducible.
**Cons:** No exploration—can converge to poor local optima.

**How it works:**
1. Compute soft probabilities: `soft = softmax(logits / temperature)`
2. Select top-k indices: `top_i = topk(logits, k)`
3. Create hard mask and apply straight-through gradient

### ContinuousTopKRouter

```python
router_type="continuous_topk"
router_temperature=1.0
router_perturb_noise=0.0        # Perturb-and-pick noise std
```

Continuous/soft top-K with perturb-and-pick.

**Behavior:**
1. Add Gaussian perturbation to logits (if training and `perturb_std > 0`)
2. Compute soft probabilities: `soft_probs = softmax(relaxed_logits / temp)`
3. Select top-k: `top_p, top_i = topk(soft_probs, k)`
4. Normalize top-p probabilities

### HashTopKRouter

```python
router_type="hash"
router_hash_num_hashes=2
router_hash_num_buckets=64
router_hash_bucket_size=8
router_hash_seed=17
```

Hash-based expert assignment: O(1) routing, no learned router.

**Pros:** Fast, fixed compute, no training instability.
**Cons:** Fixed routing pattern, less adaptive.

**How it works:**
1. Project input to hash logits: `hash_logits = hash_proj(x)`
2. Convert to bucket indices: `bucket_idx = floor(sigmoid(hash_logits) * num_buckets)`
3. Look up experts from hash tables: `candidates = hash_tables[bucket_idx]`
4. Select top-k from candidates

**Use case:** Inference-only, federated learning, extremely large scale.

### AdaptiveNoisyTopKRouter

```python
router_type="adaptive_noisy_topk"
adaptive_k_head_dim=32
adaptive_k_tau=1.0
adaptive_k_baseline_momentum=0.99
adaptive_k_sparsity_lambda=0.0
```

Learn per-token k (number of experts to route to).

**Behavior:** Router outputs both logits (expert assignment) and k (number of experts).

**Architecture:**
- `k_head`: Linear projection from `d_model` to `k_head_dim`
- `k_logits`: Linear projection from `k_head_dim` to `max_k`
- Uses Gumbel-softmax for differentiable k selection during training

**Auxiliary loss:** Encourages sparse k via `adaptive_k_sparsity_lambda`.

**Use case:** Highly variable compute budgets.

### SoftDenseRouter

```python
router_type="soft_dense"
router_temperature=1.0
```

Soft assignment to all experts (no sparsity).

**Use case:** Debugging, baseline comparison. Not recommended for production (no compute savings).

**Behavior:**
1. Compute logits: `logits = linear(x)`; apply `expert_bias` only when selecting experts
2. Apply temperature-scaled softmax: `gate_probs = softmax(logits / temp)`
3. Return gate_probs as continuous assignment weights

### AuxiliaryTokenRouter

```python
router_type="auxiliary_token"
num_aux=1
router_temperature=1.0
```

Expert routing via auxiliary token embeddings (learned per expert).

**Architecture:**
- `aux_tokens`: Learnable tokens of shape `[num_aux, d_model]`
- `aux_to_expert`: Linear projection from `d_model` to `num_experts`

**Behavior:**
- For `num_aux=1`: Broadcast single aux logits to all tokens
- For `num_aux>1`: Project each token, then combine with aux logits via average
- Returns soft assignment probabilities

### LinearRouter

```python
router_type="linear"
```

Simple linear baseline with no noise or sparsity.

**Use case:** Debugging, baseline comparison.

---

## Routing Modes

### Token Choice (Default)

```python
routing_mode="token_choice"
```

Each token independently selects its top-k experts. O(T*k) capacity.

**Pros:** Natural load balancing, each token gets its choice.
**Cons:** Can overload high-capacity experts.

### Expert Choice

```python
routing_mode="expert_choice"
expert_choice_tokens_per_expert=32  # Max tokens per expert
```

Each expert independently selects its top-m tokens. O(E*m) capacity.

**Pros:** Strict capacity control, predictable compute.
**Cons:** Tokens may not get their top-k experts.

---

## Load Balancing Mechanisms

MoE naturally suffers from **expert collapse**: most tokens route to the same expert, wasting capacity. ForeBlocks provides multiple balancing strategies.

### Auxiliary Losses (Standard)

#### Load Balance Loss

Encourage uniform expert usage:
```python
load_balance_weight=0.01
# OR
moe_aux_loss_weight=0.01
```

Loss: `sum((expert_capacity_ratios - ideal_ratio)^2)`

Where:
- `expert_capacity_ratios`: fraction of tokens routed to each expert
- `ideal_ratio`: 1 / num_experts

#### Z Loss (Gating Entropy)

Encourage uniform (soft) routing probabilities:
```python
z_loss_weight=0.001
```

Loss: `sum(log(total_router_probability))` (from GShard paper)

#### Auxiliary Expert Loss

Multi-head auxiliary loss (one head per expert):
```python
router_aux_num_aux=1
```

Encourages each expert to specialize.

### Router Bias Balance (Optional)

Non-trainable per-expert selection biases, updated from assignment-count usage during training:

```python
moe_router_bias_balance=True
moe_router_bias_warmup_steps=1000
moe_router_bias_min_usage=0.01  # Legacy argument; no longer gates corrections
```

**Behavior:** Increase selection bias for underloaded experts and decrease it for overloaded experts, using the assignment-count EMA relative to uniform usage. Bias does not affect combine weights or receive optimizer gradients. Without a step callback, warmup counts training forwards.

**Related router parameters:**
- `router_expert_bias_init`: Initial per-expert logit bias
- `router_bias_update_rate`: Rate for bias updates
- `router_bias_clip`: Maximum clip value for bias updates

### Soft Capacity (Optional)

Soft (differentiable) capacity constraint instead of hard dropping:

```python
moe_soft_capacity=True
moe_capacity_factor=1.25     # 125% of ideal capacity
moe_capacity_min=0.5         # Min capacity floor
moe_capacity_max=2.0         # Max capacity ceiling
```

**Effect:** Penalizes exceeding capacity but allows it (smooth, differentiable).

### Grouped Load Balancing

Group-wise balancing normalizes assignment frequencies and mean gate probabilities within each group, then averages the per-group losses. It does not constrain which groups a token can select.
```python
moe_num_groups=1             # Number of expert groups
```

### Entropy Regularization (Optional)

Encourage diversity in token-to-expert assignments:

```python
moe_entropy_reg_weight=0.01
```

---

## Expert Types

### SwiGLU (Recommended)

```python
use_swiglu=True
```

Gated linear unit with learnable gate:
```
u = w1(x)
v = w2(x)
output = silu(u) * v
```

vs. standard FFN:
```
output = w2(gelu(w1(x)))
```

**Why SwiGLU:** More expressive, used in modern models (PaLM, LLaMA).

### Standard FFN

```python
use_swiglu=False
activation="gelu"  # or "relu", "elu", etc.
```

---

## Shared Experts

### Purpose

Some tokens/features are best handled by a shared expert (always active, not routed). Reduces variance in per-expert gradients.

### Enable

```python
num_shared=1  # Number of shared experts (0 = none)
```

**Effect:** 1 shared expert + 8 routed experts = 9 total expert computations.

### Shared Expert Combination

```python
shared_combine="add"  # or "concat"
shared_scale_init=1.0
```

How routed output combines with shared output:
- `"add"`: `output_routed + output_shared`
- `"concat"`: `[output_routed, output_shared] → linear`

---

## Latent Projection (Optional)

Project tokens through a latent space before routing. Encourages abstraction.

### Enable

```python
moe_use_latent=True
moe_latent_dim=128           # Latent dimension
moe_latent_d_ff=512          # Hidden dim in latent FFN
```

**Architecture:**
```
Input: [B, T, D]
  ↓
Project to latent: linear(D → L)
  ↓
Latent FFN: [L → latent_d_ff → L]
  ↓
Project back: linear(L → D)
  ↓
Router consumes latent features
  ↓
Experts still operate on original input
```

**Why:** Separate routing logic from expert computation, reduces overfitting of router.

---

## Capacity & Computation Control

### Capacity Factor

```python
moe_capacity_factor=1.25  # Default 125% of ideal
```

Ideal capacity per expert: `(B * T) / num_experts`
Actual capacity: `ideal * moe_capacity_factor`

Tokens exceeding capacity are **dropped** (or soft-penalized if `moe_soft_capacity=True`).

### Mixture-of-Tokens-Per-Expert (MTP)

Track per-expert token counts, predict optimal task difficulty:

```python
mtp_num_heads=2          # Number of MTP heads
mtp_loss_weight=0.01     # Auxiliary loss weight
mtp_init_scale=0.02      # Initialization scale
```

---

## Gradient Checkpointing

Reduce memory footprint for large MoE layers:

```python
use_gradient_checkpointing=True
```

Recomputes expert activations during backward. Trade: 20–30% more compute, 50–70% less memory.

---

## Production Tuning Guide

### For Stable Training

```python
config = {
    "num_experts": 8,
    "num_shared": 1,
    "top_k": 2,
    "router_type": "noisy_topk",
    "router_temperature": 1.0,
    "router_perturb_noise": 0.01,
    "load_balance_weight": 0.01,
    "z_loss_weight": 0.001,
    "moe_aux_lambda": 1.0,
    "use_swiglu": True,
    "use_gradient_checkpointing": True,
    # New load balancing features:
    "moe_router_bias_balance": True,
    "moe_router_bias_warmup_steps": 1000,
    "moe_router_bias_min_usage": 0.01,
}
```

Baseline setting: works well across most datasets.

### For Compute Efficiency

```python
config = {
    "num_experts": 16,
    "top_k": 1,  # Single expert (most sparse)
    "router_type": "hash",  # O(1) routing
    "routing_mode": "expert_choice",
    "expert_choice_tokens_per_expert": 32,
    "use_gradient_checkpointing": True,
}
```

Minimize compute: hash routing + expert choice + k=1.

### For High Accuracy (Research)

```python
config = {
    "num_experts": 32,
    "num_shared": 2,
    "top_k": 4,  # More experts per token
    "router_type": "adaptive_noisy_topk",
    "adaptive_k_head_dim": 32,
    "adaptive_k_tau": 1.0,
    "adaptive_k_sparsity_lambda": 0.01,
    "load_balance_weight": 0.05,
    "z_loss_weight": 0.005,
    "moe_use_latent": True,
    "moe_latent_dim": 256,
    "moe_latent_d_ff": 1024,
    "moe_entropy_reg_weight": 0.01,
    "moe_soft_capacity": True,
    "moe_capacity_min": 0.5,
    "moe_capacity_max": 2.0,
    "moe_num_groups": 1,
}
```

Maximize expressivity: adaptive k + latent + high load balancing weight + soft capacity.

---

## Complete Example: MoE-Heavy Encoder

```python
from foreblocks.training.config import TrainingConfig
from foreblocks.training.trainer import Trainer
from foreblocks.nn.transformer.encoder import TransformerEncoder

# ── High-capacity MoE encoder ──
encoder = TransformerEncoder(
    input_size=8,
    d_model=384,
    n_heads=8,
    num_layers=6,
    ff_dim=2048,
    # ── MoE ──
    moe_experts=16,
    moe_top_k=2,
    moe_aux_weight=1.0,
    # ── Latent routing ──
    moe_latent=True,
    moe_latent_dim=192,
    moe_latent_ff_dim=768,
    # ── Capacity ──
    gradient_checkpointing=True,
    # ── Per-layer dropout (see transformer-advanced.md) ──
    dropout_schedule=LayerDropoutSchedule(
        num_layers=6,
        base_dropout=0.05,
        max_dropout=0.15,
    ),
    moe_options={"num_shared": 2, "router_type": "noisy_topk", "routing_mode": "token_choice", "load_balance_weight": 0.02, "z_loss_weight": 0.001, "moe_capacity_factor": 1.5,},
)

config = TrainingConfig(
    num_epochs=100,
    learning_rate=1e-3,
    weight_decay=0.01,
    use_llrd=True,
    llrd_decay=0.9,
    scheduler_type="warmup_cosine",
    warmup_ratio=0.1,
    batch_size=64,
)

trainer = Trainer(model=encoder, config=config)
history = trainer.train(train_loader, val_loader)
```

---

## Monitoring MoE Health

### Expert Utilization

For a model managed by `Trainer`, set `TrainingConfig(moe_logging=True)`.
The trainer attaches a shared logger to the MoE layers. Inspect
`trainer.moe_log.state_dict()` after a forward pass. Each layer records a
sample per call, so several records can share the same training step.
Enable `moe_log_latency=True` only when profiling because timing synchronizes CUDA.

For a standalone block, pass the logger directly.

```python
import torch

from foreblocks.nn.moe.feedforward import FeedForwardBlock
from foreblocks.nn.moe.logging import MoELogger

logger = MoELogger(max_buffer_steps=100)
ffn = FeedForwardBlock(
    d_model=64,
    dim_ff=128,
    use_moe=True,
    num_experts=4,
    moe_logger=logger,
    compile_router=False,
)
output = ffn(torch.randn(2, 16, 64))
metrics = logger.state_dict()
print(metrics["expert_util"][-1])
print(metrics["router_entropy"][-1])
print(metrics["aux_loss"][-1])
```

`expert_util` records the share of selected assignments for each routed expert.
When K varies by token, the logger excludes unused selection slots. Recording
metrics and writing JSON work without Matplotlib. To generate figures, install
Matplotlib and call the reporting API.

```python
from foreblocks.nn.moe.logging import ReportInputs, build_moe_report

build_moe_report(ReportInputs(log=metrics), outdir="moe_report")
```

### Debugging Collapse

If all tokens route to the same expert:
1. Increase `load_balance_weight` (0.05–0.1)
2. Enable `moe_router_bias_balance=True`
3. Reduce `router_temperature` (increase sharpness)
4. Increase `num_experts` (more targets)

### Avoiding Overflow

If loss explodes:
1. Reduce `router_perturb_noise`
2. Enable `moe_soft_capacity=True`
3. Reduce `top_k` (fewer experts per token)
4. Increase gradient clipping threshold

---

## Inference Optimization

### Fused Kernels

```python
use_grouped_kernel=True     # Grouped GEMM for dispatching
use_fused_router_topk=True  # Fused top-k operation
```

Reduces kernels launches, improves GPU utilization.

### Torchcompile

```python
compile_router=True
compile_experts=True
```

JIT-compile router and experts for faster execution (PyTorch 2.0+).

### Paged KV Cache

MoE output can be cached in paged KV cache (see Attention docs):
```python
# In transformer decoder with MoE
decoder = TransformerDecoder(
    ...
)
```

---

## References

- GShard (Lepikhin et al., 2020): Load balancing in large-scale MoE
- Switch Transformers (Lewis et al., 2021): Simplified MoE with k=1
- Base Layers (Lewis et al., 2023): Shared expert patterns
- Expert Choice Routing (Zhou et al., 2022): Expert-side token selection
