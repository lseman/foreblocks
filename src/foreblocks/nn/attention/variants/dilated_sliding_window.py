"""foreblocks.nn.attention.variants.dilated_sliding_window.

Dilated sliding-window attention for long-context sparse coverage.

Combines a local attention window with strided keys at a configurable dilation
rate, inspired by LongNet. Nearby tokens are dense, older tokens are sampled
sparsely at dilation steps, increasing the effective receptive field without
full quadratic attention.

Core API:
- DilatedSlidingWindowAttentionImpl: local window + dilated long-range keys

"""

import torch
import torch.nn.functional as F

from foreblocks.nn.attention.execution.window import SparseWindowAttention
from foreblocks.nn.attention.preparation.masking import (
    align_dense_cache_masks,
    query_positions,
)
from foreblocks.nn.attention.variants.base import AttentionOwner


class DilatedSlidingWindowAttentionImpl:
    def __init__(self, context: AttentionOwner):
        self.context = context
        self.sparse = SparseWindowAttention()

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
        causal = is_causal and not self.context.cross_attention
        if self.sparse.supports(self.context, q, v, need_weights):
            out = self.sparse(
                q,
                k,
                v,
                window=self.context.window_size,
                causal=causal,
                scale=self.context.scale,
                q_start_pos=q_start_pos,
                attention_mask=attn_mask,
                padding_mask=key_padding_mask,
                dilation=self.context.attention_dilation,
                span=self.context.dilated_window_size,
            )
            out = self.context._apply_gated_attention(out)
            return (
                self.context._finalize_projected_output(out, B, T_q, query=query),
                None,
                layer_state,
            )
        mask = self._create_dilated_mask(
            T_q, k.size(2), q.device, is_causal, q_start_pos
        )
        mask = mask if mask.ndim == 4 else mask[None, None]

        if self.context.backends.get("sdp") and not need_weights:
            try:
                combined = mask
                if attn_mask is not None:
                    combined = combined | self.context._normalize_attn_mask(
                        attn_mask,
                        B,
                        self.context.n_heads,
                        T_q,
                        k.size(2),
                    )
                if key_padding_mask is not None:
                    combined = (
                        combined
                        | key_padding_mask.view(
                            B,
                            1,
                            1,
                            k.size(2),
                        ).bool()
                    )

                additive_mask = torch.zeros(
                    combined.shape,
                    device=q.device,
                    dtype=torch.float32,
                ).masked_fill(combined, float("-inf"))

                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=additive_mask,
                    dropout_p=self.context.dropout_p if self.context.training else 0.0,
                    is_causal=False,
                    enable_gqa=q.size(1) != k.size(1),
                )
                out = self.context._apply_gated_attention(out)
                return (
                    self.context._finalize_projected_output(out, B, T_q, query=query),
                    None,
                    layer_state,
                )
            except Exception:
                pass

        k, v = self.context._repeat_kv(k), self.context._repeat_kv(v)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.context.scale
        scores = scores.masked_fill(mask, float("-inf"))
        scores = self.context._apply_masks(scores, attn_mask, key_padding_mask)

        empty = torch.isneginf(scores).all(-1, keepdim=True)
        weights = F.softmax(scores.masked_fill(empty, 0), dim=-1).masked_fill(empty, 0)
        weights = self.context._dropout_weights(weights)
        out = torch.matmul(weights, v)
        out = self.context._apply_gated_attention(out)
        return (
            self.context._finalize_projected_output(out, B, T_q, query=query),
            weights if need_weights else None,
            layer_state,
        )

    def _create_dilated_mask(
        self,
        T_q: int,
        T_k: int,
        device: torch.device,
        is_causal: bool,
        q_start_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_pos = torch.arange(T_q, device=device).view(T_q, 1)
        k_pos = torch.arange(T_k, device=device).view(1, T_k)
        if q_start_pos is not None:
            q_pos = query_positions(q_start_pos, T_q)[:, None, :, None]
        distance = q_pos - k_pos

        local = distance.abs() < self.context.window_size
        if is_causal and not self.context.cross_attention:
            valid_direction = distance >= 0
            in_span = distance < self.context.dilated_window_size
            dilated = (distance % self.context.attention_dilation) == 0
        else:
            valid_direction = torch.ones_like(distance, dtype=torch.bool)
            in_span = distance.abs() < self.context.dilated_window_size
            dilated = (distance.abs() % self.context.attention_dilation) == 0

        keep = valid_direction & (local | (in_span & dilated))
        return ~keep
