"""foreblocks.nn.sequence.mamba.utils.

Utility functions for Mamba block internals.

Provides helpers for dt-rank computation, inverse softplus parametrization,
2-D fused-out projection (RMSNormGated for batched/autoregressive step),
and one-step causal depthwise convolution from a ring buffer.

Core API:
- auto_dt_rank: compute dt rank from d_model (max 4, ceil(d_model/16))
- inverse_softplus: compute x + log(1 - exp(-x)) with numerical stability
- fused_out_2d: RMSNormGated for 2-D tensors [B, D]
- conv_step: one-step causal depthwise conv from ring buffer state

"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def auto_dt_rank(d_model: int) -> int:
    return max(4, math.ceil(d_model / 16))


def inverse_softplus(x: torch.Tensor) -> torch.Tensor:
    return x + torch.log(-torch.expm1(-x))


def fused_out_2d(
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    rms = torch.rsqrt((y * y).mean(-1, keepdim=True) + eps)
    return y * rms * norm_weight * F.silu(z)


def conv_step(
    u_raw: torch.Tensor,
    state_conv: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    full = torch.cat([state_conv, u_raw.unsqueeze(-1)], dim=-1)
    u = (full * weight.unsqueeze(0)).sum(-1)
    if bias is not None:
        u = u + bias
    return u, full[:, :, 1:]


def resolve_heads(
    d_inner: int, num_heads: int | None, head_dim: int, n_groups: int
) -> tuple[int, int]:
    """Explicit head counts take precedence over the default head width."""
    if d_inner <= 0:
        raise ValueError("d_inner must be positive")
    if num_heads is None:
        if head_dim <= 0 or d_inner % head_dim:
            raise ValueError("d_inner must be divisible by a positive head_dim")
        num_heads = d_inner // head_dim
    elif num_heads <= 0 or d_inner % num_heads:
        raise ValueError("d_inner must be divisible by a positive num_heads")
    if n_groups <= 0 or num_heads % n_groups:
        raise ValueError("num_heads must be divisible by a positive n_groups")
    return num_heads, d_inner // num_heads


def expand_groups(
    flat: torch.Tensor, n_groups: int, d_state: int, num_heads: int
) -> torch.Tensor:
    """Expand B or C to [..., heads, state] for a token or a sequence."""
    grouped = flat.unflatten(-1, (n_groups, d_state))
    return grouped.repeat_interleave(num_heads // n_groups, dim=-2)
