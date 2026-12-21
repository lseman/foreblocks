"""foreblocks.nn.embeddings.rope_alibi_helpers.

Positional encoding utility functions for attention modules.

Provides helpers to apply RoPE to Q/K tensors and ALiBi bias to attention
scores. Used by linear attention, gated delta net, and Kimi attention
implementations.

Core API:
- apply_rope_qkv: apply rotary embeddings to query/key tensors
- apply_alibi_bias: apply ALiBi positional bias to attention scores

"""

from __future__ import annotations

import torch
import torch.nn as nn


def apply_rope_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    rotary_emb: nn.Module,
    seqlen_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .rotary import apply_rotary_emb

    if seqlen_offset < 0:
        raise ValueError("seqlen_offset must be nonnegative")
    length = seqlen_offset + max(q.size(2), k.size(2))
    rotary_emb._update_cos_sin_cache(length, device=q.device, dtype=q.dtype)
    cos, sin = rotary_emb._cos_cached, rotary_emb._sin_cached
    cos_k = cos if rotary_emb.scale is None else rotary_emb._cos_k_cached
    sin_k = sin if rotary_emb.scale is None else rotary_emb._sin_k_cached
    kwargs = dict(interleaved=rotary_emb.interleaved, seqlen_offsets=seqlen_offset)
    q_out = apply_rotary_emb(q.transpose(1, 2), cos, sin, **kwargs)
    k_out = apply_rotary_emb(k.transpose(1, 2), cos_k, sin_k, **kwargs)
    return q_out.transpose(1, 2), k_out.transpose(1, 2)


def apply_alibi_bias(
    attn_scores: torch.Tensor,
    alibi_bias: nn.Module,
    *, query_offset: int | torch.Tensor | None = None,
) -> torch.Tensor:
    B, H, Lq, Lk = attn_scores.shape
    kwargs = {} if query_offset is None else {"query_offset": query_offset}
    bias = alibi_bias(Lq, Lk, device=attn_scores.device, **kwargs)
    return attn_scores + bias


def create_rotary_embedding(
    head_dim: int,
    max_seq_len: int = 4096,
    base: float = 10000.0,
) -> nn.Module:
    # Import here to avoid circular imports
    from foreblocks.nn.embeddings.rotary import RotaryEmbedding

    return RotaryEmbedding(dim=head_dim, base=base)


def create_alibi_bias(
    num_heads: int,
    max_seq_len: int = 4096,
) -> nn.Module:
    from foreblocks.nn.embeddings.alibi_bias import ALiBiPositionalBias

    return ALiBiPositionalBias(num_heads=num_heads, max_seq_len=max_seq_len)
