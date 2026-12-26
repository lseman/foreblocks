"""Shared head layout for eager grouped-query attention."""

import torch


def grouped_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply [B, Hq, T, D] by [B, Hkv, D, N] without copying KV heads."""
    batch, heads, length, width = left.shape
    kv_heads = right.size(1)
    if heads == kv_heads:
        return left @ right
    # Consecutive query heads share a KV head. Fold them into its row
    # dimension, then restore the head axis for masks and score transforms.
    rows = left.reshape(batch, kv_heads, (heads // kv_heads) * length, width)
    return (rows @ right).reshape(batch, heads, length, right.size(-1))
