"""foreblocks.integrations.fla.delta_rule.

FLA delta rule kernel adapter with Foreblocks tensor layouts.

Wraps upstream FLA delta rule kernels (chunk and recurrent modes), handling
layout conversion between Foreblocks [B, H, T, D] and FLA [B, T, H, D]
conventions. Includes CUDA availability guards and shape validation. Use when
you want to plug in FLA's optimized delta rule attention for SSM-based models.

Core API:
- fla_delta_rule_forward: chunk-mode delta rule with layout conversion
- fla_recurrent_delta_rule: recurrent-mode delta rule
- can_use_fla_delta_rule: availability guard

"""

import os

import torch

from foreblocks.integrations.fla.backend import (
    fla_chunk_delta_rule,
    fla_fused_recurrent_delta_rule,
    is_fla_available,
)


def can_use_fla_recurrent_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> bool:
    if os.environ.get("FOREBLOCKS_DISABLE_FLA_DELTA_RULE", "") == "1":
        return False
    if not q.is_cuda or any(t.device != q.device for t in (k, v, beta, initial_state)):
        return False
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        return False
    if beta.shape != q.shape[:3] + (1,):
        return False
    if initial_state.shape != q.shape[:2] + (q.shape[-1], q.shape[-1]):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype or not q.numel():
        return False
    if beta.dtype not in (q.dtype, torch.float32) or initial_state.dtype not in (q.dtype, torch.float32):
        return False
    return is_fla_available("fla.ops.delta_rule")


def can_use_fla_delta_rule(q, k, v, beta, initial_state) -> bool:
    return q.dtype != torch.float32 and can_use_fla_recurrent_delta_rule(
        q, k, v, beta, initial_state
    )


@torch.compiler.disable
def fla_delta_rule_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float | None = None,
    *,
    recurrent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    supported = can_use_fla_recurrent_delta_rule if recurrent else can_use_fla_delta_rule
    if not supported(q, k, v, beta, initial_state):
        raise RuntimeError("FLA delta rule is not available")
    fn = fla_fused_recurrent_delta_rule() if recurrent else fla_chunk_delta_rule()
    q_fla = q.transpose(1, 2).contiguous()
    k_fla = k.transpose(1, 2).contiguous()
    v_fla = v.transpose(1, 2).contiguous()
    beta_fla = beta.squeeze(-1).transpose(1, 2).contiguous()
    state_fla = initial_state.transpose(-1, -2).contiguous()
    out, final_state = fn(
        q_fla,
        k_fla,
        v_fla,
        beta=beta_fla,
        scale=(q.shape[-1] ** -0.5 if scale is None else float(scale)),
        initial_state=state_fla,
        output_final_state=True,
    )
    return out.transpose(1, 2).contiguous(), final_state.transpose(-1, -2).contiguous()


def fla_recurrent_delta_rule(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    return fla_delta_rule_forward(*args, **kwargs, recurrent=True)


__all__ = [
    "can_use_fla_delta_rule",
    "can_use_fla_recurrent_delta_rule",
    "fla_delta_rule_forward",
    "fla_recurrent_delta_rule",
]
