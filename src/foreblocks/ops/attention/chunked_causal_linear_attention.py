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
    clamp_denominator: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Normalized causal attention with optional (key sum, key/value sum).

    States accumulate in at least FP32 and remain differentiable across chunks.
    With clamp_denominator, eps sets a floor on the denominator. By default eps is added.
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
    acc_dtype = torch.promote_types(torch.float32, q.dtype)
    acc_dtype = torch.promote_types(acc_dtype, torch.promote_types(k.dtype, v.dtype))
    if initial_state is not None:
        z, S = initial_state
        if z.shape != (B, H, F) or S.shape != (B, H, F, Dh):
            raise ValueError("initial state shapes must be [B,H,F] and [B,H,F,D]")
        if z.device != q.device or S.device != q.device:
            raise ValueError("initial state must share the input device")
        acc_dtype = torch.promote_types(
            acc_dtype, torch.promote_types(z.dtype, S.dtype)
        )
        z, S = z.to(acc_dtype), S.to(acc_dtype)
    # Only dispatch single-token work automatically. The sequential Triton
    # scan can lose even at T=32-64; longer scans remain explicitly available
    # for hardware/workload-specific benchmarking.
    if (
        not clamp_denominator
        and q.shape[2] == 1
        and acc_dtype == torch.float32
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

    # Autocast otherwise downcasts the FP32 state-update matrix products.
    with torch.autocast(q.device.type, enabled=False):
        C = min(chunk_size, T)
        history = (z, S) if initial_state is not None else None
        # Bound the number of simultaneous F-by-D summaries for small chunks.
        blocks = max(1, 2**22 // max(1, B * H * F * Dh))
        span = max(1, blocks * C)
        outputs = []
        for start in range(0, max(1, T), span):
            end = min(T, start + span)
            inputs = (x[:, :, start:end].to(acc_dtype) for x in (q, k, v))
            numer, denom, history = _block_sums(
                *inputs, C, history, end < T or output_final_state
            )
            denom = denom.clamp_min(eps) if clamp_denominator else denom + eps
            outputs.append((numer / denom).to(q.dtype))
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)
        return (out, history) if output_final_state else out


def _block_sums(q, k, v, width, history, save_state):
    length = q.size(2)
    if length <= width:
        scores = q @ k.mT
        if length > 1:
            scores = scores.tril()
        numer, denom = scores @ v, scores.sum(-1, keepdim=True)
        if history is not None:
            z, memory = history
            numer = numer + q @ memory
            denom = denom + q @ z.unsqueeze(-1)
        if save_state and (length or history is None):
            keys, kv = k.sum(2), k.mT @ v
            history = (keys, kv) if history is None else (z + keys, memory + kv)
        return numer, denom, history

    pad = -length % width

    def chunks(x):
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, pad))
        return x.unflatten(2, (-1, width))

    def scan(updates, initial):
        # Exclusive prefix sums give the incoming state for each block.
        cumulative = updates.cumsum(2)
        if initial is None:
            initial = torch.zeros_like(cumulative[:, :, 0])
        else:
            cumulative = cumulative + initial.unsqueeze(2)
        prior = torch.cat((initial.unsqueeze(2), cumulative[:, :, :-1]), 2)
        return prior, cumulative[:, :, -1].clone() if save_state else None

    q, k, v = map(chunks, (q, k, v))
    z, memory = history if history is not None else (None, None)
    keys, z = scan(k.sum(-2), z)
    kv, memory = scan(k.mT @ v, memory)
    scores = (q @ k.mT).tril()
    numer = scores @ v + q @ kv
    denom = scores.sum(-1, keepdim=True) + q @ keys.unsqueeze(-1)
    return (
        numer.flatten(2, 3)[:, :, :length],
        denom.flatten(2, 3)[:, :, :length],
        (z, memory),
    )


__all__ = [
    "HAS_TRITON",
    "can_use_fused_recurrent_linear_attn",
    "chunked_causal_linear_attn",
    "fused_recurrent_causal_linear_attn",
]
