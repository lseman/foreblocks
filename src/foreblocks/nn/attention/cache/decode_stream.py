"""foreblocks.nn.attention.cache.decode_stream.

Streaming attention over a PagedKVCache using online-softmax recurrence.

Consumes a block-based KV cache (vLLM-style PagedAttention) one block at a time,
using a running max/margin and running denominator to accumulate the attention
output without materializing the full [Tq, Tk] score matrix. Use when decoding
autoregressively with paged KV caches — this is the eager PyTorch analogue of
vLLM's fused paged-attention CUDA kernel.

Core API:
- paged_stream_decode_standard: streaming block-by-block attention over PagedKVCache

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.cache.paged import PagedKVCache


def _dense_kv_block(
    cache: PagedKVCache,
    blk: int,
    blen: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    k_blk = cache._storage.key[0, :, blk, :blen, :]
    v_blk = cache._storage.value[0, :, blk, :blen, :]
    pos_blk = cache._storage.position[0, blk, :blen]
    beta_blk = cache._storage.beta[0, :, blk, :blen]
    return k_blk, v_blk, pos_blk, beta_blk


def _latent_kv_block(
    cache: PagedKVCache,
    blk: int,
    blen: int,
    d_head: int,
    mla_k_up_proj: nn.Module | None,
    mla_v_up_proj: nn.Module | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mla_k_up_proj is None or mla_v_up_proj is None:
        raise RuntimeError(
            "MLA latent paged decode requires k_up/v_up projection modules."
        )
    latent_blk = cache._storage.latent[0, blk, :blen, :]
    k_blk = (
        mla_k_up_proj(latent_blk)
        .view(blen, cache.Hkv, d_head)
        .permute(1, 0, 2)
        .contiguous()
    )
    v_blk = (
        mla_v_up_proj(latent_blk)
        .view(blen, cache.Hkv, d_head)
        .permute(1, 0, 2)
        .contiguous()
    )
    pos_blk = cache._storage.position[0, blk, :blen]
    return k_blk, v_blk, pos_blk


def paged_stream_decode_standard(
    q_bhtd: torch.Tensor,
    cache: PagedKVCache,
    kv_repeat: int,
    scale: float,
    dropout_p: float,
    training: bool,
    is_causal: bool,
    q_start_pos: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
    mla_k_up_proj: nn.Module | None = None,
    mla_v_up_proj: nn.Module | None = None,
    restore_latent_keys=None,
    transform_scores=None,
) -> torch.Tensor:
    B, Hq, Tq, D = q_bhtd.shape
    BS = cache.block_size

    work = torch.promote_types(q_bhtd.dtype, torch.float32)
    outputs = []

    if is_causal:
        if q_start_pos is None:
            raise ValueError("q_start_pos is required when is_causal=True")
        q_abs = q_start_pos.view(B, 1, 1).to(torch.long) + torch.arange(
            Tq, device=q_bhtd.device
        ).view(1, 1, Tq)

    for b in range(B):
        blocks = cache.block_table[b]
        q_blk = q_bhtd[b].to(work)
        numerator = torch.zeros_like(q_blk)
        denominator = q_blk.new_zeros(Hq, Tq)
        peak = q_blk.new_full((Hq, Tq), -torch.inf)
        last_idx_in_table, last_off = cache.write_pos[b]

        for bi, blk in enumerate(blocks):
            if bi < last_idx_in_table:
                blen = BS
            elif bi == last_idx_in_table:
                blen = last_off
            else:
                blen = 0

            if blen == 0:
                continue

            if getattr(cache, "use_latent_cache", False):
                k_blk, v_blk, pos_blk = _latent_kv_block(
                    cache,
                    blk,
                    blen,
                    D,
                    mla_k_up_proj,
                    mla_v_up_proj,
                )
                if restore_latent_keys is not None:
                    k_blk = restore_latent_keys(k_blk, pos_blk)
                beta_blk = None
            else:
                k_blk, v_blk, pos_blk, beta_blk = _dense_kv_block(cache, blk, blen)

            if kv_repeat > 1:
                k_blk = k_blk.repeat_interleave(kv_repeat, dim=0)
                v_blk = v_blk.repeat_interleave(kv_repeat, dim=0)
                if beta_blk is not None:
                    beta_blk = beta_blk.repeat_interleave(kv_repeat, dim=0)

            with torch.autocast(q_blk.device.type, enabled=False):
                scores = torch.matmul(q_blk, k_blk.to(work).transpose(-2, -1)) * scale
            if transform_scores is not None:
                scores = transform_scores(scores, b, pos_blk)
            if beta_blk is not None:
                scores = scores + beta_blk.unsqueeze(1).to(dtype=scores.dtype)

            if is_causal:
                k_pos = pos_blk.to(device=q_bhtd.device, dtype=torch.long).view(
                    1, 1, blen
                )
                q_pos = q_abs[b].view(1, Tq, 1)
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

            if key_padding_mask is not None:
                kp_blk = key_padding_mask[b, pos_blk]
                scores = scores.masked_fill(kp_blk.view(1, 1, blen), float("-inf"))

            if attn_mask is not None:
                attn_blk = attn_mask[b, :, :, pos_blk]
                scores = scores.masked_fill(attn_blk, float("-inf"))

            next_peak = torch.maximum(peak, scores.amax(dim=-1))
            shift = next_peak.masked_fill(torch.isneginf(next_peak), 0)
            carry = (peak - shift).exp()
            mass = (scores - shift.unsqueeze(-1)).exp()
            denominator = carry * denominator + mass.sum(dim=-1)
            weights = F.dropout(mass, p=dropout_p, training=training)
            with torch.autocast(q_blk.device.type, enabled=False):
                numerator = carry.unsqueeze(-1) * numerator + weights @ v_blk.to(work)
            peak = next_peak

        safe_den = denominator.masked_fill(denominator == 0, 1)
        outputs.append((numerator / safe_den.unsqueeze(-1)).to(q_bhtd.dtype))
    return torch.stack(outputs) if outputs else torch.zeros_like(q_bhtd)
