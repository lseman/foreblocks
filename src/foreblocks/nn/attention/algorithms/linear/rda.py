"""foreblocks.nn.attention.algorithms.linear.rda.

RDA (Riemannian Distance Attention) with configurable feature map and incremental recurrent decode.

Uses an ELU+1 (or other) feature map to convert Q/K into positive feature space,
then accumulates k_sum and kv_sum for O(L·d²) causal attention. Supports
incremental recurrent decoding for autoregressive generation.

Core API:
- RDABackend: RDA with configurable feature_map and incremental decode

"""

from __future__ import annotations

import torch
import torch.nn as nn

from foreblocks.nn.attention.algorithms.linear.base import (
    validate_head_dimensions,
    FeatureMapRegistry,
    RoPEMixin,
    mask_padded_tokens,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.config import AttentionPositionConfig

try:
    from foreblocks.integrations.fla.linear import (
        can_use_fla_linear_attn,
        fla_recurrent_linear_attn_forward,
    )
    from foreblocks.ops.attention.chunked_causal_linear_attention import (
        chunked_causal_linear_attn,
    )
except Exception:
    chunked_causal_linear_attn = None  # type: ignore[assignment]
    can_use_fla_linear_attn = None  # type: ignore[assignment]
    fla_recurrent_linear_attn_forward = None  # type: ignore[assignment]


def _causal_prefix_scan(q, k, v, prev_k=None, prev_kv=None):
    acc_dtype = torch.promote_types(v.dtype, torch.float32)
    if prev_k is not None:
        acc_dtype = torch.promote_types(acc_dtype, torch.promote_types(prev_k.dtype, prev_kv.dtype))
    with torch.autocast(device_type=v.device.type, enabled=False):
        q_acc, k_acc, v_acc = (t.to(acc_dtype) for t in (q, k, v))
        k_cum = k_acc.cumsum(dim=2)
        kv_cum = (k_acc.unsqueeze(-1) * v_acc.unsqueeze(-2)).cumsum(dim=2)
        if prev_k is not None:
            k_cum = k_cum + prev_k.unsqueeze(2)
            kv_cum = kv_cum + prev_kv.unsqueeze(2)
        denom = (q_acc * k_cum).sum(dim=-1, keepdim=True)
        numer = torch.einsum("bhlf,bhlfd->bhld", q_acc, kv_cum)
        out = (numer / (denom + 1e-6)).to(v.dtype)
    return out, k_cum[:, :, -1], kv_cum[:, :, -1]


class RDABackend(RoPEMixin, nn.Module):
    chunk_size = 128  # Default for full-module checkpoints predating this option.

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        feature_map: str = "elu",
        num_features: int | None = None,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
        chunk_size: int = 128,
    ):
        super().__init__()
        validate_head_dimensions(d_model, n_heads)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head**-0.5
        self.pos_encoding_type = pos_encoding_type
        self._init_pos_encoding(position_config)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        self.feature_fn = FeatureMapRegistry.build(
            feature_map, self.d_head, num_features
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        layer_state: dict | None = None,
    ) -> tuple[torch.Tensor, None, dict | None]:
        B, Lq, _ = query.shape
        if key.ndim != 3 or key.size(0) != B or value.shape != key.shape:
            raise ValueError("RDA keys and values must share [B,T,D] with the query batch size")
        Lk = key.shape[1]
        validate_linear_attention_mask(attn_mask, query, key, is_causal)
        if is_causal and Lq != Lk:
            raise ValueError("causal RDA requires matching query and key lengths")
        validate_key_padding_mask(key_padding_mask, B, Lk, query.device)
        key, value = (mask_padded_tokens(x, key_padding_mask) for x in (key, value))
        if is_causal:
            query = mask_padded_tokens(query, key_padding_mask)

        q = (
            self.q_proj(query).view(B, Lq, self.n_heads, self.d_head).transpose(1, 2)
        )  # B H Lq Dh
        k = (
            self.k_proj(key).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        )  # B H Lk Dh
        v = (
            self.v_proj(value).view(B, Lk, self.n_heads, self.d_head).transpose(1, 2)
        )  # B H Lk Dh

        q = q * self.scale
        k = k * self.scale

        # RoPE on Q/K before the feature map (no-op unless pos_encoding_type="rope")
        offset = (
            layer_state.get("rda_position", 0)
            if layer_state is not None and is_causal
            else 0
        )
        q, k = self._apply_rope(q, k, offset, key_padding_mask if is_causal else None)

        q_prime = self.feature_fn(q)
        k_prime = self.feature_fn(k)

        # Key-padding mask
        if key_padding_mask is not None:
            pad_mask = key_padding_mask.unsqueeze(1).unsqueeze(-1)  # B 1 Lk 1
            k_prime = k_prime.masked_fill(pad_mask, 0.0)
            v = v.masked_fill(pad_mask, 0.0)

        # ── Incremental recurrent decode ────────────────────────────────
        if is_causal and Lq == 0:
            return self.out_proj(v.transpose(1, 2).reshape(B, 0, self.d_model)), None, layer_state
        if layer_state is not None and is_causal:
            result = self._incremental(q_prime, k_prime, v, layer_state)
            layer_state["rda_position"] = offset + (
                Lq if key_padding_mask is None else (~key_padding_mask).sum(-1)
            )
            return mask_padded_tokens(result[0], key_padding_mask), result[1], result[2]

        # ── Causal global ───────────────────────────────────────────────
        if is_causal:
            if (
                not torch.is_grad_enabled()
                and can_use_fla_linear_attn is not None
                and fla_recurrent_linear_attn_forward is not None
                and can_use_fla_linear_attn(q_prime, k_prime, v)
            ):
                out_heads = fla_recurrent_linear_attn_forward(
                    q_prime, k_prime, v, eps=1e-6
                )
            elif (
                chunked_causal_linear_attn is not None and not torch.jit.is_scripting()
            ):
                # Chunk-parallel scan: differentiable, no O(B·H·T·F·Dh) intermediate.
                out_heads = chunked_causal_linear_attn(
                    q_prime, k_prime, v, chunk_size=self.chunk_size, eps=1e-6
                )
            else:
                # Fallback — creates O(B·H·T·F·Dh) intermediate (import unavailable)
                out_heads, _, _ = _causal_prefix_scan(q_prime, k_prime, v)
        else:
            # Non-causal: fused einsum, O(B·H·L·d²) without O(L²) intermediate
            acc_dtype = torch.promote_types(v.dtype, torch.float32)
            with torch.autocast(device_type=v.device.type, enabled=False):
                q_acc, k_acc, v_acc = (t.to(acc_dtype) for t in (q_prime, k_prime, v))
                k_sum = k_acc.sum(dim=2)
                kv_sum = torch.einsum("bhlf,bhld->bhfd", k_acc, v_acc)
                denom = torch.matmul(q_acc, k_sum.unsqueeze(-1))
                numer = torch.matmul(q_acc, kv_sum)
                out_heads = (numer / (denom + 1e-6)).to(v.dtype)

        out = out_heads.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.dropout(self.out_proj(out))
        if is_causal:
            out = mask_padded_tokens(out, key_padding_mask)
        return out, None, None

    def _incremental(
        self,
        q_prime: torch.Tensor,
        k_prime: torch.Tensor,
        v: torch.Tensor,
        layer_state: dict,
    ) -> tuple[torch.Tensor, None, dict]:
        prev_k = layer_state.get("k_sum")
        prev_kv = layer_state.get("kv_sum")
        if (prev_k is None) != (prev_kv is None):
            raise ValueError("RDA decode state requires both k_sum and kv_sum")

        if chunked_causal_linear_attn is not None:
            out_heads, (next_k, next_kv) = chunked_causal_linear_attn(
                q_prime,
                k_prime,
                v,
                chunk_size=self.chunk_size,
                eps=1e-6,
                initial_state=(prev_k, prev_kv) if prev_k is not None else None,
                output_final_state=True,
            )
        else:
            if prev_k is not None:
                state_shape = (*q_prime.shape[:2], q_prime.size(-1))
                if prev_k.shape != state_shape or prev_kv.shape != (*state_shape, v.size(-1)):
                    raise ValueError("RDA initial state shapes must match the batch, heads and features")
            out_heads, next_k, next_kv = _causal_prefix_scan(
                q_prime, k_prime, v, prev_k, prev_kv
            )
            next_k, next_kv = next_k.clone(), next_kv.clone()

        B, _, Lq, _ = out_heads.shape
        out = out_heads.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.dropout(self.out_proj(out))
        layer_state.update(k_sum=next_k, kv_sum=next_kv)
        return out, None, layer_state
