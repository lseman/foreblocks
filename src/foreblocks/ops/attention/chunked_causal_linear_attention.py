"""Chunk-parallel causal linear attention with optional accelerated dispatch."""

import torch

from foreblocks.kernels.attention.linear import (
    HAS_TRITON,
    can_use_fused_recurrent_linear_attn,
    fused_recurrent_causal_linear_attn,
)


def chunked_causal_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    chunk_size: int = 128,
    eps: float = 1e-6,
    *,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Normalized causal attention with optional (key sum, key/value sum).

    States accumulate in at least FP32 and remain differentiable across chunks.
    Initial states are never modified; the default return remains output only.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if q.ndim != 4 or k.shape != q.shape or v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError("expected q/k [B,H,T,F] and v [B,H,T,D]")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must share a device")
    B, H, T, F = q.shape
    Dh = v.shape[-1]
    acc_dtype = torch.promote_types(q.dtype, torch.float32)
    if initial_state is not None:
        z, S = initial_state
        if z.shape != (B, H, F) or S.shape != (B, H, F, Dh):
            raise ValueError("initial state shapes must be [B,H,F] and [B,H,F,D]")
        if z.device != q.device or S.device != q.device:
            raise ValueError("initial state must share the input device")
        z, S = z.to(acc_dtype), S.to(acc_dtype)
    # Only dispatch single-token work automatically. The sequential Triton
    # scan can lose even at T=32-64; longer scans remain explicitly available
    # for hardware/workload-specific benchmarking.
    if (
        q.shape[2] == 1
        and not torch.is_grad_enabled()
        and can_use_fused_recurrent_linear_attn(q, k, v)
    ):
        return fused_recurrent_causal_linear_attn(
            q,
            k,
            v,
            eps=eps,
            initial_state=(z, S) if initial_state is not None else None,
            output_final_state=output_final_state,
        )

    if initial_state is None:
        S = q.new_zeros(B, H, F, Dh, dtype=acc_dtype)
        z = q.new_zeros(B, H, F, dtype=acc_dtype)
    if T == 0:
        out = v.to(q.dtype)
        return (out, (z, S)) if output_final_state else out

    # Autocast otherwise downcasts the FP32 state-update matrix products.
    with torch.autocast(q.device.type, enabled=False):
        C = min(chunk_size, T)
        tri = torch.tril(torch.ones(C, C, device=q.device, dtype=acc_dtype))

        outs = []
        for s in range(0, T, C):
            e = min(s + C, T)
            c = e - s
            qi = q[:, :, s:e].to(acc_dtype)
            ki = k[:, :, s:e].to(acc_dtype)
            vi = v[:, :, s:e].to(acc_dtype)

            num_inter = qi @ S
            den_inter = qi @ z.unsqueeze(-1)

            A = (qi @ ki.transpose(-1, -2)) * tri[:c, :c]
            num_intra = A @ vi
            den_intra = A.sum(-1, keepdim=True)

            out_i = (num_inter + num_intra) / (den_inter + den_intra + eps)
            outs.append(out_i.to(q.dtype))

            if e < T or output_final_state:
                S = S + ki.transpose(-1, -2) @ vi
                z = z + ki.sum(2)

        out = torch.cat(outs, dim=2)
        return (out, (z, S)) if output_final_state else out


__all__ = [
    "HAS_TRITON",
    "can_use_fused_recurrent_linear_attn",
    "chunked_causal_linear_attn",
    "fused_recurrent_causal_linear_attn",
]
