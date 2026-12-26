"""foreblocks.nn.attention.algorithms.linear.gla.

Gated Linear Attention: per-timestep decay gate for recurrent state accumulation.

Implements the GLA recurrence (S_t = exp(g_t) · S_{t-1} + k_t · v_t^T) where
g_t = log-sigmoid(low-rank(x)) / τ is a per-channel decay gate. Supports both
parallel chunk mode and exact recurrent mode. Use when you need linear-time
sequence modeling with learned per-timestep forgetting.

Core API:
- GLABackend: gated linear attention with RoPE support and chunk/recurrent modes

"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.base import (
    RoPEMixin,
    mask_padded_tokens,
    validate_head_dimensions,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import can_use_fla_gla, fla_gla_forward


class GLABackend(RoPEMixin, nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        gate_logit_normalizer: float = 16.0,
        gate_low_rank_dim: int = 16,
        clamp_min: float | None = None,
        use_output_gate: bool = True,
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

        self.gate_logit_normalizer = gate_logit_normalizer
        self.clamp_min = clamp_min
        self.use_output_gate = use_output_gate
        self.mode = mode
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        self.gk_proj = nn.Sequential(
            nn.Linear(d_model, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, d_model, bias=True),
        )

        if use_output_gate:
            self.g_proj = nn.Linear(d_model, d_model, bias=False)
            self.gate_fn = nn.SiLU()
        else:
            self.g_proj = None

        self.norm = nn.RMSNorm(self.d_head, eps=1e-5)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _chunk_forward(self, q, k, v, gk, S):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        length = q.size(2)
        if not length:
            return v, S
        width = min(length, self.chunk_size)
        pad = -length % width

        def split(x):
            if pad:
                x = F.pad(x, (0, 0, 0, pad))
            return x.unflatten(2, (-1, width))

        query, keys, values, gates = map(split, (q, k, v, gk))
        # Local interactions and contributions to the next state are independent.
        prefix = gates.cumsum(-2)
        base = prefix[..., :1, :]
        query = query * self.scale
        scores = (query * (prefix - base).exp()) @ (keys * (base - prefix).exp()).mT
        last = prefix[..., -1:, :]
        updates = (keys * (last - prefix).exp()).mT @ values
        history = []
        for decay, update in zip(last.exp().mT.unbind(2), updates.unbind(2)):
            history.append(S)
            S = decay * S + update
        inter = (query * prefix.exp()) @ torch.stack(history, dim=2)
        return (inter + scores.tril() @ values).flatten(2, 3)[:, :, :length], S

    def _recurrent_forward(
        self,
        q: torch.Tensor,  # [B, H, L, D]
        k: torch.Tensor,
        v: torch.Tensor,
        gk: torch.Tensor,
        S: torch.Tensor,  # [B, H, D, D]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, L, _ = q.shape
        outputs = []

        for t in range(L):
            k_t = k[:, :, t]  # [B, H, D]
            q_t = q[:, :, t]  # [B, H, D]
            v_t = v[:, :, t]  # [B, H, D]
            gk_t = gk[:, :, t]  # [B, H, D]

            update = torch.einsum("bhk,bhv->bhkv", k_t, v_t)
            S = torch.exp(gk_t).unsqueeze(-1) * S + update

            q_scaled = q_t / (self.d_head**0.5)
            o_t = torch.einsum("bhk,bhkv->bhv", q_scaled, S)
            outputs.append(o_t)

        return torch.stack(outputs, dim=2), S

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
            raise ValueError("GLA query, key and value must have matching shapes")
        state_shape = (B, self.n_heads, self.d_head, self.d_head)
        saved_state = layer_state.get("gla_S") if layer_state is not None else None
        if saved_state is not None and (
            not isinstance(saved_state, torch.Tensor) or saved_state.shape != state_shape
        ):
            raise ValueError(f"gla_S must be a tensor with shape {state_shape}")
        validate_linear_attention_mask(attn_mask, query, key, True)
        validate_key_padding_mask(key_padding_mask, B, L, query.device)
        query, key, value = (
            mask_padded_tokens(x, key_padding_mask) for x in (query, key, value)
        )

        q = self.q_proj(query).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(key).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(value).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        gk = self.gk_proj(query).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        # L2 normalise (matches DeltaNet/Kimi/GatedDeltaNet Q/K-norm convention)
        norm_dtype = torch.promote_types(q.dtype, torch.float32)
        q = F.normalize(q.to(norm_dtype), p=2, dim=-1).to(q.dtype)
        k = F.normalize(k.to(norm_dtype), p=2, dim=-1).to(k.dtype)

        # RoPE on Q/K after projection (no-op unless pos_encoding_type="rope")
        offset = layer_state.get("gla_position", 0) if layer_state is not None else 0
        q, k = self._apply_rope(q, k, offset, key_padding_mask)

        # Decay gate: g = log-sigmoid(low_rank) / τ, clamped
        gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        if self.clamp_min is not None:
            gk = torch.clamp_min(gk, self.clamp_min)

        # Key-padding mask (zero out k, v)
        if key_padding_mask is not None:
            pad_mask = key_padding_mask.unsqueeze(1).unsqueeze(-1)
            k = k.masked_fill(pad_mask, 0.0)
            v = v.masked_fill(pad_mask, 0.0)
            gk = gk.masked_fill(pad_mask, 0.0)

        # Recurrent state
        S = (
            query.new_zeros(state_shape)
            if saved_state is None
            else saved_state.to(query.device)
        )

        if L == 0:
            o, S_next = v, S
        elif can_use_fla_gla(q, k, v, gk, S):
            o, S_next = fla_gla_forward(q, k, v, gk, S, self.scale, self.mode)
        else:
            S = S.to(q.dtype)
            o, S_next = (
                self._chunk_forward(q, k, v, gk, S)
                if self.mode == "chunk"
                else self._recurrent_forward(q, k, v, gk, S)
            )
        # o: [B, H, L, D]

        # Output gate
        if self.use_output_gate and self.g_proj is not None:
            gate = self.gate_fn(self.g_proj(query)).view(
                B, L, self.n_heads, self.d_head
            )  # [B, L, H, D]
            o = o * gate.transpose(1, 2)  # [B, H, L, D] * [B, H, L, D]

        # Output norm
        o = self.norm(o)

        out = o.transpose(1, 2).contiguous().view(B, L, self.d_model)
        out = self.dropout(self.out_proj(out))
        out = mask_padded_tokens(out, key_padding_mask)

        next_state = layer_state if layer_state is not None else {}
        next_state.update(
            gla_S=S_next,
            gla_position=offset
            + (L if key_padding_mask is None else (~key_padding_mask).sum(-1)),
        )
        return out, None, next_state
