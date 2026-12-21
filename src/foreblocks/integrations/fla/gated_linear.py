"""foreblocks.integrations.fla.gated_linear.

Wrap upstream FLA gated-linear attention kernels with Foreblocks tensor layout.

FLA provides chunk-based and recurrent gated-linear attention (GLA) implementations.
This module bridges FLA's internal `[B, T, H, D]` layout to Foreblocks' `[B, H, T, D]`
convention, exposing runtime availability checks and a single entry point that
selects the mode (chunk vs recurrent). Use when you need FLA-backed GLA inside a
Foreblocks model without manual tensor transposes.

Core API:
- can_use_fla_gla: runtime capability check (FLA installed, CUDA, shape/dtype valid)
- fla_gla_forward: chunk or recurrent GLA with Foreblocks [B, H, T, D] layout

"""

import os

import torch

from foreblocks.integrations.fla.backend import (
    fla_chunk_gla,
    fla_fused_recurrent_gla,
    is_fla_available,
)


def can_use_fla_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
) -> bool:
    if os.environ.get("FOREBLOCKS_DISABLE_FLA_GLA", "") == "1":
        return False
    if not q.is_cuda or any(t.device != q.device for t in (k, v, g, initial_state)):
        return False
    if q.ndim != 4 or v.ndim != 4 or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        return False
    if g.shape != q.shape:
        return False
    if initial_state.shape != q.shape[:2] + (q.shape[-1], v.shape[-1]):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype or not q.numel() or not v.numel():
        return False
    if g.dtype not in (q.dtype, torch.float32) or initial_state.dtype not in (q.dtype, torch.float32):
        return False
    return is_fla_available("fla.ops.gla")


@torch.compiler.disable
def fla_gla_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
    scale: float,
    mode: str = "chunk",
) -> tuple[torch.Tensor, torch.Tensor]:
    if not can_use_fla_gla(q, k, v, g, initial_state):
        raise RuntimeError("FLA GLA is not available for these tensors")
    q_fla = q.transpose(1, 2).contiguous()
    k_fla = k.transpose(1, 2).contiguous()
    v_fla = v.transpose(1, 2).contiguous()
    g_fla = g.transpose(1, 2).contiguous()
    # FLA chunk_gla asserts a float32 initial_state (matches the gated_delta/gdn2/kda wrappers).
    state = initial_state.contiguous().to(torch.float32)
    # Chunk matmuls lose FP32 precision across different stream partitions.
    # The chunk backward uses power-of-two K/V tiles; tl.dot needs at least 16.
    small_backward_tile = torch.is_grad_enabled() and min(q.shape[-1], v.shape[-1]) <= 8
    if mode == "recurrent" or q.dtype == torch.float32 or small_backward_tile:
        fn = fla_fused_recurrent_gla()
    else:
        fn = fla_chunk_gla()
    out, final_state = fn(
        q_fla,
        k_fla,
        v_fla,
        g_fla,
        scale=float(scale),
        initial_state=state,
        output_final_state=True,
    )
    return out.transpose(1, 2).contiguous(), final_state.contiguous()


__all__ = ["can_use_fla_gla", "fla_gla_forward"]
