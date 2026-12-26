"""foreblocks.nn.attention.variants.nsa.

Native Sparse Attention (NSA) — hardware-aligned hierarchical sparse attention (arXiv:2502.11089).

https://arxiv.org/abs/2502.11089

Replaces dense attention with three parallel branches — compression (block-level
mean-pooled keys/values), selection (top-k blocks from compression scores), and
sliding window — combined per-token by independent learned sigmoid gates.
Pure-PyTorch reference implementation for training.

Core API:
- NSAAttentionImpl: native sparse attention with compression, selection, and sliding-window branches

"""

import math

import torch
import torch.nn.functional as F

from foreblocks.nn.attention.preparation.masking import (
    align_dense_cache_masks,
    query_positions,
)
from foreblocks.nn.attention.variants.base import AttentionOwner
from foreblocks.nn.attention.variants.sliding_window import (
    SlidingWindowAttentionImpl,
)


class NSAAttentionImpl:
    def __init__(self, context: AttentionOwner):
        self.context = context

    def forward(
        self,
        query,
        key,
        value,
        attn_mask,
        key_padding_mask,
        is_causal,
        need_weights,
        layer_state=None,
        **_,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        B, T_q, _ = query.shape
        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
        )
        attn_mask, key_padding_mask = align_dense_cache_masks(
            layer_state, q, k, q_start_pos, attn_mask, key_padding_mask
        )
        out, weights = self._nsa_attention(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            q_start_pos,
        )
        return self.context._finalize_projected_output(out, B, T_q, query=query), weights, layer_state

    def _nsa_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        q_start_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.context.nsa_gate_proj is None:
            return self.context._compute_attention(
                q,
                k,
                v,
                attn_mask,
                key_padding_mask,
                is_causal,
                need_weights,
            )

        if k.size(1) != q.size(1):
            k = self.context._repeat_kv(k)
            v = self.context._repeat_kv(v)

        compressed_out, block_scores, block_mask, block_size = (
            self._nsa_compressed_branch(
                q,
                k,
                v,
                attn_mask,
                key_padding_mask,
                is_causal,
                q_start_pos,
            )
        )
        selected_out = self._nsa_selected_blocks_branch(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            block_scores,
            block_mask,
            block_size,
            q_start_pos,
        )
        sliding_out, _ = SlidingWindowAttentionImpl(self.context).manual(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights=False,
            apply_gate=False,
            q_start_pos=q_start_pos,
        )

        # Per-branch independent sigmoid gates g_c ∈ [0, 1] (paper Eq. 5).
        # Each branch contributes independently, so the gates do not sum to 1
        # (this is a sigmoid, not a softmax over branches).
        gate_logits = self.context.nsa_gate_proj(q)
        gates = torch.sigmoid(gate_logits)
        out = (
            gates[..., 0:1] * compressed_out
            + gates[..., 1:2] * selected_out
            + gates[..., 2:3] * sliding_out
        )
        out = self.context._apply_gated_attention(out)
        return out, None

    def _nsa_compressed_branch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        q_start_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        B, H, T_q, D = q.shape
        T_k = k.size(2)
        block_size = max(1, self.context.nsa_block_size)
        n_blocks = (T_k + block_size - 1) // block_size
        T_pad = n_blocks * block_size
        pad = T_pad - T_k

        if pad > 0:
            k_pad = F.pad(k, (0, 0, 0, pad))
            v_pad = F.pad(v, (0, 0, 0, pad))
        else:
            k_pad, v_pad = k, v

        k_blocks = k_pad.view(B, H, n_blocks, block_size, D)
        v_blocks = v_pad.view(B, H, n_blocks, block_size, D)

        token_valid = (torch.arange(T_pad, device=q.device) < T_k).expand(B, -1)
        if key_padding_mask is not None:
            kpm = key_padding_mask.bool()
            if pad > 0:
                kpm = F.pad(kpm, (0, pad), value=True)
            token_valid = ~kpm

        token_valid_block = token_valid.view(B, 1, n_blocks, block_size, 1)
        valid_count = token_valid_block.sum(dim=3).clamp_min(1).to(k.dtype)

        k_comp = (k_blocks * token_valid_block.to(k.dtype)).sum(dim=3) / valid_count
        v_comp = (v_blocks * token_valid_block.to(v.dtype)).sum(dim=3) / valid_count

        scores_blocks = torch.matmul(q, k_comp.transpose(-2, -1)) * self.context.scale

        block_valid = token_valid.view(B, n_blocks, block_size).any(dim=-1)
        block_mask = (~block_valid).view(B, 1, 1, n_blocks).expand(B, H, T_q, n_blocks)

        if is_causal and not self.context.cross_attention:
            q_pos = torch.arange(T_q, device=q.device).view(1, 1, T_q, 1)
            block_start = (torch.arange(n_blocks, device=q.device) * block_size).view(
                1, 1, 1, n_blocks
            )
            if q_start_pos is not None:
                q_pos = query_positions(q_start_pos, T_q)[:, None, :, None]
            # A pooled block is causal only once its last token is visible.
            block_mask = block_mask | (block_start + block_size - 1 > q_pos)

        if attn_mask is not None:
            full = self.context._normalize_attn_mask(attn_mask, B, H, T_q, T_k)
            if pad > 0:
                full = F.pad(full, (0, pad), value=True)
            blocked_valid = full & token_valid[:, None, None, :]
            block_mask = block_mask | blocked_valid.reshape(B, H, T_q, n_blocks, block_size).any(-1)

        scores_blocks = scores_blocks.masked_fill(block_mask, float("-inf"))
        empty = block_mask.all(-1, keepdim=True)
        w_blocks = F.softmax(scores_blocks.masked_fill(empty, 0), dim=-1).masked_fill(empty, 0)
        w_blocks = self.context._dropout_weights(w_blocks)

        out = torch.matmul(w_blocks, v_comp)
        return out, scores_blocks, block_mask, block_size

    def _nsa_selected_blocks_branch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        block_scores: torch.Tensor,
        block_mask: torch.Tensor,
        block_size: int,
        q_start_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, H, T_q, D = q.shape
        T_k = k.size(2)
        n_blocks = block_scores.size(-1)
        topk_ratio = max(0.0, float(self.context.nsa_topk_ratio))
        topk_blocks = max(1, min(n_blocks, int(math.ceil(topk_ratio * n_blocks))))

        safe_scores = block_scores.masked_fill(block_mask, float("-inf"))
        top_idx = torch.topk(safe_scores, k=topk_blocks, dim=-1).indices

        selected_blocks = torch.zeros(
            B, H, T_q, n_blocks, device=q.device, dtype=torch.bool
        )
        # Size each query's selection from its visible blocks. Otherwise a
        # longer suffix increases top-k even for earlier, unchanged queries.
        visible = (~block_mask).sum(-1, keepdim=True)
        budget = (visible * topk_ratio).ceil().clamp_min(1)
        keep = torch.arange(topk_blocks, device=q.device) < budget
        selected_blocks.scatter_(dim=-1, index=top_idx, src=keep)
        selected_blocks &= ~block_mask
        token_to_block = (torch.arange(T_k, device=q.device) // block_size).clamp_max(
            n_blocks - 1
        )
        selected_tokens = selected_blocks.index_select(-1, token_to_block)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.context.scale
        scores = scores.masked_fill(~selected_tokens, float("-inf"))

        if is_causal and not self.context.cross_attention:
            if q_start_pos is not None:
                # Use absolute positions for causal mask during decoding
                q_pos = query_positions(q_start_pos, T_q)[:, None, :, None]
                k_pos = torch.arange(T_k, device=q.device).view(1, 1, 1, T_k)
                causal = k_pos > q_pos
            else:
                causal = torch.triu(
                    torch.ones(T_q, T_k, device=q.device, dtype=torch.bool),
                    diagonal=1,
                )
            scores = scores.masked_fill(causal, float("-inf"))

        scores = self.context._apply_masks(scores, attn_mask, key_padding_mask)

        empty = torch.isneginf(scores).all(-1, keepdim=True)
        weights = F.softmax(scores.masked_fill(empty, 0), dim=-1).masked_fill(empty, 0)
        weights = self.context._dropout_weights(weights)
        return torch.matmul(weights, v)
