"""foreblocks.nn.attention.algorithms.linear.deltanet.

DeltaNet: L2-normalised Q, K with causal conv preprocessing and learnable β gate.

Implements the delta-rule recurrence (S_t = S_{t-1} - β_t · (S_{t-1}·k_t - v_t) · k_t^T)
in both parallel WY-chunk and exact sequential modes. Designed for linear-time
sequence modeling with stateful memory — supports incremental recurrent decoding.

Core API:
- DeltaNetBackend: DeltaNet linear attention with chunk and recurrent modes

"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.base import (
    RoPEMixin,
    _causal_conv1d,
    mask_padded_tokens,
    streaming_causal_conv1d,
    validate_head_dimensions,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.algorithms.linear.delta_chunks import delta_chunks
from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import (
    can_use_fla_delta_rule,
    can_use_fla_recurrent_delta_rule,
    fla_delta_rule_forward,
    fla_recurrent_delta_rule,
)


class DeltaNetBackend(RoPEMixin, nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        conv_size: int = 4,
        mode: Literal["chunk", "recurrent"] = "chunk",
        chunk_size: int = 64,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
    ):
        super().__init__()
        validate_head_dimensions(d_model, n_heads)
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head**-0.5
        self.pos_encoding_type = pos_encoding_type
        self._init_pos_encoding(position_config)

        if mode not in {"chunk", "recurrent"}:
            raise ValueError("mode must be 'chunk' or 'recurrent'")

        self.conv_size = conv_size
        self.mode = mode
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.b_proj = nn.Linear(d_model, n_heads, bias=False)

        self.k_conv = self._causal_conv(d_model, conv_size)
        self.q_conv = self._causal_conv(d_model, conv_size)
        self.v_conv = self._causal_conv(d_model, conv_size)

        self.norm = nn.RMSNorm(self.d_head, eps=1e-5)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _causal_conv(d_model: int, kernel_size: int) -> nn.Conv1d:
        return nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            padding=kernel_size - 1,
            bias=False,
        )

    def _causal_conv_forward(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        return _causal_conv1d(x, conv, nn.SiLU(), self.conv_size)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = True,
        layer_state: dict | None = None,
    ) -> tuple[torch.Tensor, None, dict | None]:
        B, L, _ = query.shape
        if key.shape != query.shape or value.shape != query.shape:
            raise ValueError("DeltaNet query, key and value must have matching shapes")
        validate_linear_attention_mask(attn_mask, query, key, True)
        validate_key_padding_mask(key_padding_mask, B, L, query.device)
        query, key, value = (
            mask_padded_tokens(x, key_padding_mask) for x in (query, key, value)
        )
        next_state = layer_state if layer_state is not None else {}
        state_shape = (B, self.n_heads, self.d_head, self.d_head)
        raw = next_state.get("deltanet_S")
        if raw is not None and (
            not isinstance(raw, torch.Tensor) or raw.shape != state_shape
        ):
            raise ValueError(f"deltanet_S must be a tensor with shape {state_shape}")
        if L == 0:
            return self.out_proj(query), None, next_state
        S = query.new_zeros(state_shape) if raw is None else raw.to(query.device)
        # Stage replacement histories until every projection and the scan succeed.
        conv_cache = next_state.get("deltanet_conv", {}).copy()

        q, k, v = self.q_proj(query), self.k_proj(key), self.v_proj(value)

        # Causal conv pre-processing
        k = (
            streaming_causal_conv1d(
                k,
                self.k_conv,
                conv_cache,
                "k",
                activation="silu",
                padding_mask=key_padding_mask,
            )
            .reshape(B, L, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        q = (
            streaming_causal_conv1d(
                q,
                self.q_conv,
                conv_cache,
                "q",
                activation="silu",
                padding_mask=key_padding_mask,
            )
            .reshape(B, L, self.n_heads, self.d_head)
            .transpose(1, 2)
        )
        v = (
            streaming_causal_conv1d(
                v,
                self.v_conv,
                conv_cache,
                "v",
                activation="silu",
                padding_mask=key_padding_mask,
            )
            .reshape(B, L, self.n_heads, self.d_head)
            .transpose(1, 2)
        )

        offset = next_state.get("deltanet_position", 0)
        q, k = self._apply_rope(q, k, offset, key_padding_mask)

        # Zero projected vectors need an epsilon representable in the normalization dtype.
        norm_dtype = torch.promote_types(q.dtype, torch.float32)
        k = F.normalize(k.to(norm_dtype), p=2, dim=-1).to(k.dtype)
        q = F.normalize(q.to(norm_dtype), p=2, dim=-1).to(q.dtype)

        # β gate
        beta = self.b_proj(query).sigmoid().unsqueeze(-1)  # [B, L, H, 1]
        beta = beta.transpose(1, 2)  # [B, H, L, 1]
        if key_padding_mask is not None:
            beta = beta.masked_fill(key_padding_mask[:, None, :, None], 0)

        if self.mode == "chunk" and can_use_fla_delta_rule(q, k, v, beta, S):
            o, S_next = fla_delta_rule_forward(
                q, k, v, beta, S, self.scale, recurrent=False
            )
        elif not torch.is_grad_enabled() and can_use_fla_recurrent_delta_rule(
            q, k, v, beta, S
        ):
            o, S_next = fla_recurrent_delta_rule(q, k, v, beta, S, self.scale)
        else:
            S = S.to(q.dtype)
            o, S_next = (
                self._chunk_forward(q, k, v, S, beta)
                if self.mode == "chunk"
                else self._recurrent_forward(q, k, v, S, beta)
            )

        # Output norm
        o = self.norm(o)
        out = o.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.dropout(self.out_proj(out))
        out = mask_padded_tokens(out, key_padding_mask)

        next_state.update(deltanet_S=S_next, deltanet_conv=conv_cache)
        if self.pos_encoding_type == "rope":
            next_state["deltanet_position"] = offset + (
                L if key_padding_mask is None else (~key_padding_mask).sum(-1)
            )
        return out, None, next_state

    def _recurrent_forward(self, q, k, v, S, beta):
        # State S is indexed [v, k] to match _chunk_forward's convention:
        #   pred_v = S @ k                       (current value estimate)
        #   S     += beta * (v - pred) ⊗ k       (delta-rule rank-1 update)
        #   o      = (q / √d) · Sᵀ               (readout, == q @ S along k)
        _, _, L, _ = q.shape
        outputs = []
        scale = self.d_head**0.5

        for t in range(L):
            k_t, q_t, v_t = k[:, :, t], q[:, :, t], v[:, :, t]  # [B, H, D]
            beta_t = beta[:, :, t]  # [B, H, 1]

            pred = torch.einsum("bhvk,bhk->bhv", S, k_t)  # [B, H, D_v]
            delta = beta_t * (v_t - pred)  # [B, H, D_v]
            S = S + torch.einsum("bhv,bhk->bhvk", delta, k_t)  # [B, H, D_v, D_k]

            o_t = torch.einsum("bhvk,bhk->bhv", S, q_t / scale)  # [B, H, D_v]
            outputs.append(o_t)

        return torch.stack(outputs, dim=2), S  # [B, H, L, D]

    def _chunk_forward(self, q, k, v, S, beta):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not q.numel():
            return v, S
        work = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(q.device.type, enabled=False):
            query, keys, values, writes = (
                x.flatten(0, 1).to(work) for x in (q, k, v, beta)
            )
            output, state = delta_chunks(
                S.flatten(0, 1).mT.to(work),
                query * self.scale,
                keys,
                writes * keys,
                writes * values,
                self.chunk_size,
            )
        return output.reshape_as(v).to(q.dtype), state.mT.reshape_as(S).to(S.dtype)
