"""Shared building blocks for Gated Delta attention variants."""

from __future__ import annotations

import math
from typing import Protocol, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.kernels.normalization.rms_norm import rms_norm_fallback
from foreblocks.nn.attention.algorithms.linear.base import (
    mask_padded_tokens,
    normalize_head_direction,
    streaming_causal_conv1d,
    validate_head_dimensions,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)


class _GatedDeltaOwner(Protocol):
    h: int
    dk: int
    dv: int
    use_short_conv: bool
    q_proj: nn.Module
    k_proj: nn.Module
    h_rms: nn.Module
    drop: nn.Module
    o_proj: nn.Module
    v_proj: nn.Module
    q_conv: nn.Module
    k_conv: nn.Module
    v_conv: nn.Module
    g_down: nn.Module
    g_up: nn.Module

    def _forward_recurrent(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class CausalDepthwiseConv(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            groups=d_model,
            padding=kernel_size - 1,
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: dict | None = None,
        key: str = "history",
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return streaming_causal_conv1d(
            x, self.conv, cache, key, activation="silu", padding_mask=padding_mask
        )


class HeadRMSNorm(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (3, 4):
            raise ValueError("HeadRMSNorm expects [B,H,T,D] or [B*H,T,D]")
        heads, dim = self.weight.shape
        if (
            x.shape[-1] != dim
            or (x.dim() == 4 and x.size(1) != heads)
            or (x.dim() == 3 and x.size(0) % heads)
        ):
            raise ValueError(
                "HeadRMSNorm input is incompatible with its head dimensions"
            )
        shape = x.shape
        batch = x.size(0) if x.ndim == 4 else x.size(0) // heads
        value = x.reshape(batch, heads, x.size(-2), dim)
        return rms_norm_fallback(
            value, self.weight[None, :, None, :], self.eps
        ).reshape(shape)


class _DeltaCrossMixin:
    """Memory ingestion, retrieval, and gating shared by delta backends."""

    def _cross_attention_approx(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        *,
        write_rate: float,
    ) -> torch.Tensor:
        """Ingest memory with uniform delta writes, then read all queries."""
        state = self._summarize_memory(key, value, key_padding_mask, write_rate)
        return self._read_memory(query, state)

    def _summarize_memory(self, key, value, key_padding_mask, write_rate):
        owner = cast(_GatedDeltaOwner, cast(object, self))
        if key.ndim != 3 or value.shape != key.shape:
            raise ValueError(
                "Delta cross-attention keys and values must share shape [B,T,D]"
            )
        batch, length, _ = key.shape
        validate_key_padding_mask(key_padding_mask, batch, length, key.device)
        masked_key = mask_padded_tokens(key, key_padding_mask)
        value = (
            masked_key if value is key else mask_padded_tokens(value, key_padding_mask)
        )
        k = owner.k_proj(masked_key).unflatten(-1, (owner.h, owner.dk)).transpose(1, 2)
        v = owner.v_proj(value).unflatten(-1, (owner.h, owner.dv)).transpose(1, 2)
        work = torch.promote_types(key.dtype, torch.float32)
        with torch.autocast(key.device.type, enabled=False):
            k = self._l2_norm(k.to(work))
            v = v.to(work)
            if length == 0:
                return k.new_zeros(batch, owner.h, owner.dk, owner.dv)
            state = None
            for start in range(0, length, 64):
                kc = k[:, :, start : start + 64]
                vc = v[:, :, start : start + 64]
                rhs = write_rate * (vc if state is None else vc - kc @ state)
                if kc.size(2) == 1:
                    updates = rhs
                else:
                    # Each write subtracts the reads of earlier writes in this chunk.
                    coeff = (write_rate * (kc @ kc.transpose(-1, -2))).tril(-1)
                    updates = torch.linalg.solve_triangular(
                        coeff, rhs, upper=False, unitriangular=True
                    )
                delta = kc.transpose(-1, -2) @ updates
                state = delta if state is None else state + delta
        return state

    def _read_memory(self, query, state):
        if query.ndim != 3 or query.size(0) != state.size(0):
            raise ValueError(
                "Delta cross-attention query batch must match encoder memory"
            )
        owner = cast(_GatedDeltaOwner, cast(object, self))
        q = owner.q_proj(query).unflatten(-1, (owner.h, owner.dk)).transpose(1, 2)
        with torch.autocast(query.device.type, enabled=False):
            q = self._l2_norm(q.to(state.dtype))
            out = (q @ state).to(query.dtype)
        out = owner.h_rms(out) * self._output_gate(query)
        return owner.drop(owner.o_proj(out.transpose(1, 2).flatten(2)))

    def _output_gate(self, x: torch.Tensor) -> torch.Tensor:
        owner = cast(_GatedDeltaOwner, cast(object, self))
        batch, length = x.shape[:2]
        return (
            owner.g_up(F.silu(owner.g_down(x)))
            .view(batch, length, owner.h, owner.dv)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    @staticmethod
    def _l2_norm(value: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return normalize_head_direction(value, eps)


class GatedDeltaExecutionMixin(_DeltaCrossMixin):
    """Projection and recurrent execution for self-attention backends."""

    def _init_projections(
        self,
        d_model: int,
        n_heads: int,
        d_key: int | None,
        d_val: int | None,
        chunk_size: int,
    ) -> None:
        validate_head_dimensions(d_model, n_heads, d_key, d_val)
        self.d_model = d_model
        self.h = n_heads
        self.dk = d_key or (d_model // n_heads)
        self.dv = d_val or (d_model // n_heads)
        self.chunk_size = int(chunk_size) if chunk_size and chunk_size > 1 else 0
        self.q_proj = nn.Linear(d_model, self.h * self.dk, bias=False)
        self.k_proj = nn.Linear(d_model, self.h * self.dk, bias=False)
        self.v_proj = nn.Linear(d_model, self.h * self.dv, bias=False)
        self.o_proj = nn.Linear(self.h * self.dv, d_model, bias=False)

    def _init_decay(self) -> None:
        """Initialize per-head decay rates and inverse-softplus time steps."""
        self.A_log = nn.Parameter(
            torch.empty(self.h, dtype=torch.float32).uniform_(1, 16).log()
        )
        self.A_log._no_weight_decay = True
        low, high = math.log(1e-3), math.log(1e-1)
        dt = torch.exp(torch.rand(self.h, dtype=torch.float32) * (high - low) + low)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

    def _init_output(
        self, dropout: float, eps: float, use_short_conv: bool, conv_kernel: int
    ) -> None:
        gate_width = max(1, self.h * self.dv // 2)
        self.g_down = nn.Linear(self.d_model, gate_width, bias=False)
        self.g_up = nn.Linear(gate_width, self.h * self.dv, bias=False)
        self.h_rms = HeadRMSNorm(self.h, self.dv, eps=eps)
        self.drop = nn.Dropout(dropout)
        self.use_short_conv = use_short_conv
        if use_short_conv:
            self.q_conv = CausalDepthwiseConv(self.h * self.dk, conv_kernel)
            self.k_conv = CausalDepthwiseConv(self.h * self.dk, conv_kernel)
            self.v_conv = CausalDepthwiseConv(self.h * self.dv, conv_kernel)

    def _step(
        self,
        x_t: torch.Tensor,  # [B, 1, D]
        state: torch.Tensor | None,  # [B, H, Dk, Dv]
        skip_gate_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_recurrent(x_t, state, skip_gate_norm=skip_gate_norm)

    def _maybe_cross_attention(
        self,
        query,
        key,
        value,
        attn_mask,
        key_padding_mask,
        *,
        preprojected: bool,
        write_rate: float,
    ) -> torch.Tensor | None:
        memory = query if key is None else key
        recurrent = preprojected or (
            memory is query and (value is None or value is query)
        )
        validate_linear_attention_mask(attn_mask, query, memory, recurrent)
        if recurrent:
            return None
        return self._cross_attention_approx(
            query,
            memory,
            memory if value is None else value,
            key_padding_mask,
            write_rate=write_rate,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Older scalar-value gates had no hidden units and always returned zero.
        down, up = prefix + "g_down.weight", prefix + "g_up.weight"
        if (
            self.g_up.out_features == 1
            and down in state_dict
            and state_dict[down].shape == (0, self.g_down.in_features)
            and up in state_dict
            and state_dict[up].shape == (1, 0)
        ):
            state_dict[down] = self.g_down.weight.detach().clone()
            state_dict[up] = torch.zeros_like(self.g_up.weight)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _project(
        self,
        x: torch.Tensor,
        conv_cache: dict | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        owner = cast(_GatedDeltaOwner, cast(object, self))
        q_raw = owner.q_proj(x)
        k_raw = owner.k_proj(x)
        v_raw = owner.v_proj(x)
        if owner.use_short_conv:
            q_raw = owner.q_conv(q_raw, conv_cache, "q", padding_mask)
            k_raw = owner.k_conv(k_raw, conv_cache, "k", padding_mask)
            v_raw = owner.v_conv(v_raw, conv_cache, "v", padding_mask)
        return q_raw, k_raw, v_raw

    def _empty_recurrent(self, x, state, projected_value):
        owner = cast(_GatedDeltaOwner, cast(object, self))
        if state is None:
            dtype = torch.promote_types(x.dtype, torch.float32)
            state = x.new_zeros((x.size(0), owner.h, owner.dk, owner.dv), dtype=dtype)
        value = owner.v_proj(x) if projected_value is None else projected_value
        return owner.o_proj(value), state

    def _init_state(
        self, batch_heads: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        owner = cast(_GatedDeltaOwner, cast(object, self))
        return torch.zeros(batch_heads, owner.dk, owner.dv, device=device, dtype=dtype)

    def forward_standalone(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        *,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        owner = cast(_GatedDeltaOwner, cast(object, self))
        return owner._forward_recurrent(
            x, state, padding_mask=key_padding_mask, position_offset=position_offset
        )


class DeltaCrossAttention(_DeltaCrossMixin, nn.Module):
    """Decoder cross-attention using uniform delta writes over encoder memory."""

    def __init__(self, d_model: int, heads: int, dropout: float, write_rate: float):
        super().__init__()
        self.h = heads
        self.dk = self.dv = d_model // heads
        self.write_rate = write_rate
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.h_rms = HeadRMSNorm(heads, self.dv)
        self.g_down = nn.Linear(d_model, max(1, d_model // 2), bias=False)
        self.g_up = nn.Linear(max(1, d_model // 2), d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, query, key, value, attn_mask=None, key_padding_mask=None, layer_state=None
    ):
        validate_linear_attention_mask(attn_mask, query, key, False)
        from foreblocks.nn.transformer.runtime.state import AttentionCacheState

        # Runtime-only cache: copying/reordering/serializing the mapping drops
        # this derived value. The next call rebuilds it for the supplied memory.
        sources = (key, value, key_padding_mask, self.k_proj.weight, self.v_proj.weight)
        cacheable = (
            isinstance(layer_state, AttentionCacheState)
            and not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and all(t is None or not t.is_inference() for t in sources)
        )
        cached = getattr(layer_state, "_delta_memory", None) if cacheable else None
        stamp = None
        if cacheable:
            amp_dtype = (
                torch.get_autocast_dtype(key.device.type)
                if torch.is_autocast_enabled(key.device.type)
                else None
            )
            stamp = (
                tuple(t._version if t is not None else None for t in sources),
                self.k_proj.weight.data_ptr(),
                self.v_proj.weight.data_ptr(),
                amp_dtype,
                self.write_rate,
            )
        cache_hit = (
            cached is not None
            and all(a is b for a, b in zip(cached[0], sources))
            and cached[1] == stamp
        )
        if cache_hit:
            summary = cached[2]
        else:
            summary = self._summarize_memory(
                key, value, key_padding_mask, self.write_rate
            )
        out = self._read_memory(query, summary)
        if cacheable and not cache_hit:
            layer_state._delta_memory = (sources, stamp, summary)
        return out, None, layer_state


__all__ = [
    "CausalDepthwiseConv",
    "DeltaCrossAttention",
    "GatedDeltaExecutionMixin",
    "HeadRMSNorm",
]
