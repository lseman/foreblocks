#!/usr/bin/env python3
"""foreblocks.nn.attention.algorithms.linear.gated_delta.

Gated Delta Network: per-head matrix state with scalar forget/write gates (arXiv:2412.06464).

https://arxiv.org/abs/2412.06464

Extends DeltaNet with a scalar forget gate α_t for row-wise state decay and
a scalar write strength β_t controlling how much each new (k, v) pair is
committed. Three forward modes — sequential (exact training), chunk-parallel
(WY representation), and incremental (single-step KV-cached decoding).

Core API:
- GatedDeltaNetBackend: gated delta network with chunk and recurrent modes

"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.base import (
    RoPEMixin,
    mask_padded_tokens,
    validate_key_padding_mask,
)
from foreblocks.nn.attention.algorithms.linear.delta_chunks import gated_delta_chunks
from foreblocks.nn.attention.algorithms.linear.gated_common import (
    GatedDeltaExecutionMixin,
)
from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import (
    can_use_fla_gated_delta_rule,
    can_use_fused_rmsnorm_sigmoid_gate,
    fla_gated_delta_rule_forward,
    fused_rmsnorm_sigmoid_gate,
)

# ─────────────────────────────────────────────────────────────────────────────
# Main module
# ─────────────────────────────────────────────────────────────────────────────


class GatedDeltaNetBackend(RoPEMixin, GatedDeltaExecutionMixin, nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        # Ignored kwargs - keep API-compatible with MultiAttention / LinearAttention
        attention_type: str = "standard",
        freq_modes: int = 16,
        cross_attention: bool = False,
        # GDN-specific
        d_key: int | None = None,
        d_val: int | None = None,
        chunk_size: int = 64,
        use_short_conv: bool = True,
        conv_kernel: int = 4,
        beta_max: float = 1.0,
        eps: float = 1e-6,
        use_mamba_gate: bool = True,
        # Positional encoding options
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
    ):
        super().__init__()
        self._init_projections(d_model, n_heads, d_key, d_val, chunk_size)
        self.beta_max = float(beta_max)
        self.use_mamba_gate = bool(use_mamba_gate)

        # Legacy compatibility: alpha_min is ignored when use_mamba_gate=True
        # (Mamba2 gating is inherently stable via exp(-positive))
        self.pos_encoding_type = pos_encoding_type
        self.d_head = self.dk
        self._init_pos_encoding(position_config)

        # ── Gates ──────────────────────────────────────────────────────────
        # α (forget/decay gate): per-head scalar, one value per head per step.
        #   Mamba2-style: α = exp(-exp(A_log) * softplus(gk + dt_bias))
        #     - A_log from uniform(1, 16) [logged], dt_bias ≈ N(0, 1)
        #   Legacy fallback: α = sigmoid(alpha_proj(x))
        self.gk_proj = nn.Linear(
            d_model, self.h, bias=True
        )  # raw projection for gating
        if self.use_mamba_gate:
            self._init_decay()
        else:
            self.alpha_proj = nn.Linear(d_model, self.h, bias=True)  # legacy
        # β: per-head scalar write strength
        self.beta_proj = nn.Linear(d_model, self.h, bias=True)
        self._init_output(dropout, eps, use_short_conv, conv_kernel)

        # ── Initialisation ─────────────────────────────────────────────────
        nn.init.xavier_uniform_(self.q_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=0.5)
        # β bias: start near 0.5 (moderate write rate)
        nn.init.constant_(self.beta_proj.bias, 0.0)
        # gk_proj: Xaviers uniform for Mamba2 gating input
        nn.init.xavier_uniform_(self.gk_proj.weight, gain=0.5)
        if not self.use_mamba_gate:
            # legacy: α bias for sigmoid - start near 0.9 (slow forgetting)
            nn.init.constant_(self.alpha_proj.bias, 2.0)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _gate_params(
        self, x: torch.Tensor, BH: int, T: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        work = torch.promote_types(x.dtype, torch.float32)
        if self.use_mamba_gate:
            g_raw = self.gk_proj(x).to(work)
            if self.dt_bias is not None:
                g_raw = g_raw + self.dt_bias.to(work)
            g_log = -self.A_log.to(work).exp() * F.softplus(g_raw)
        else:
            g_log = F.logsigmoid(self.alpha_proj(x).to(work))
        alpha = g_log.exp()
        alpha = (
            alpha.transpose(1, 2)  # [B, H, T]
            .contiguous()
            .reshape(BH, T, 1)  # [BH, T, 1]
        )
        beta = (
            torch.sigmoid(self.beta_proj(x))  # [B, T, H]
            .clamp(max=self.beta_max)
            .transpose(1, 2)
            .contiguous()
            .reshape(BH, T, 1)
        )
        g_log = g_log.transpose(1, 2).contiguous().reshape(BH, T, 1)
        return alpha, beta, g_log

    # ── Single recurrent step ─────────────────────────────────────────────────

    @staticmethod
    def _delta_step(
        S: torch.Tensor,  # [BH, Dk, Dv]  current state
        k_t: torch.Tensor,  # [BH, Dk]       normalised key
        v_t: torch.Tensor,  # [BH, Dv]       value
        q_t: torch.Tensor,  # [BH, Dk]       normalised query
        alpha_t: torch.Tensor,  # [BH, 1]        scalar decay
        beta_t: torch.Tensor,  # [BH, 1]        write strength
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1 Apply decay: S' = α S
        S_decayed = alpha_t.unsqueeze(-1) * S  # [BH, Dk, Dv]

        # 2 Prediction error from DECAYED state: v_hat = k^T S_decayed
        # einsum "bid,bi->bd" contracts over Dk: S_decayed @ k_t
        v_hat = torch.einsum("bid,bi->bd", S_decayed, k_t)  # [BH, Dv]
        err = v_t - v_hat  # [BH, Dv]  - error of decayed state prediction

        # 3 Outer-product write: k ⊗ (β · err)
        write = torch.einsum("bi,bd->bid", k_t, err)  # [BH, Dk, Dv]

        # 4 State update: S_t = α S + β k ⊗ err
        S_new = S_decayed + beta_t.unsqueeze(-1) * write  # [BH, Dk, Dv]

        # 5 Retrieve from updated state: o_t = q^T S_new
        o_t = torch.einsum("bid,bi->bd", S_new, q_t)  # [BH, Dv]

        return o_t, S_new

    # ── Chunk-parallel forward (exact WY representation, FLA-style) ──────────

    def _chunk_parallel(
        self,
        S: torch.Tensor,  # [BH, Dk, Dv]  incoming state
        Q: torch.Tensor,  # [BH, T, Dk]   normalised query
        K: torch.Tensor,  # [BH, T, Dk]   normalised key
        V: torch.Tensor,  # [BH, T, Dv]   value
        alpha: torch.Tensor,  # [BH, T, 1] scalar decay per step
        beta: torch.Tensor,  # [BH, T, 1]  scalar write strength per step
        out: torch.Tensor,  # [BH, T, Dv] output buffer (written in place)
        C: int,
    ) -> torch.Tensor:
        return gated_delta_chunks(S, Q, K, V, beta, beta, alpha, out, C)

    # ── Core recurrent forward (standalone, x-in)  ────────────────────────────

    def _forward_recurrent(
        self,
        x: torch.Tensor,  # [B, T, D]
        state: torch.Tensor | None = None,  # [B, H, Dk, Dv]
        k: torch.Tensor | None = None,  # pre-projected K (Oryx)
        v: torch.Tensor | None = None,  # pre-projected V (Oryx)
        skip_proj: bool = False,  # skip internal Q/K/V projection (Oryx)
        skip_gate_norm: bool = False,  # skip internal gate+norm (Oryx)
        conv_cache: dict | None = None,
        padding_mask: torch.Tensor | None = None,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        validate_key_padding_mask(padding_mask, B, T, x.device)
        x = mask_padded_tokens(x, padding_mask)
        device, dtype = x.device, x.dtype
        BH = B * self.h

        if B == 0 or T == 0:
            return self._empty_recurrent(x, state, v if skip_proj else None)

        # Project + (optional) short conv
        if skip_proj:
            # Oryx: use pre-projected K/V from shared projections.
            # Only project Q internally (mixer-specific, no short conv per paper).
            q_raw = self.q_proj(x)  # [B, T, H*Dk]
            k_raw = k  # pre-projected + pre-convolved K: [B, T, H*Dk]
            v_raw = v  # pre-projected + pre-convolved V: [B, T, H*Dv]
        else:
            q_raw, k_raw, v_raw = self._project(x, conv_cache, padding_mask)

        if padding_mask is not None:
            q_raw, k_raw, v_raw = (
                mask_padded_tokens(t, padding_mask) for t in (q_raw, k_raw, v_raw)
            )

        q_heads = q_raw.view(B, T, self.h, self.dk).transpose(1, 2)
        k_heads = k_raw.view(B, T, self.h, self.dk).transpose(1, 2)
        q_heads, k_heads = self._apply_rope(
            q_heads, k_heads, position_offset, padding_mask
        )
        Q = self._l2_norm(q_heads.reshape(BH, T, self.dk))
        K = self._l2_norm(k_heads.reshape(BH, T, self.dk))
        V = (
            v_raw.view(B, T, self.h, self.dv)
            .permute(0, 2, 1, 3)
            .reshape(BH, T, self.dv)
        )

        alpha, beta, g_log = self._gate_params(x, BH, T)  # [BH, T, 1]
        if padding_mask is not None:
            pad = padding_mask[:, None, :].expand(B, self.h, T).reshape(BH, T, 1)
            alpha = alpha.masked_fill(pad, 1)
            beta = beta.masked_fill(pad, 0)
            g_log = g_log.masked_fill(pad, 0)

        state_dtype = torch.promote_types(dtype, torch.float32)
        S = (
            state.reshape(BH, self.dk, self.dv).contiguous().to(dtype=state_dtype)
            if state is not None
            else self._init_state(BH, device, state_dtype)
        )

        out = torch.zeros(BH, T, self.dv, device=device, dtype=dtype)
        C = self.chunk_size

        if C and T > 1:
            # Multi-step path (T > 1): use the pure-torch chunk-parallel recurrence
            # for both training and inference. It handles a single partial chunk
            # (T <= C) correctly and promotes fp16/bf16 -> fp32 internally.
            #
            # We deliberately do NOT use FLA's chunk kernel here:
            #   - its TileLang backward can fail to compile (breaks training),
            #   - its Triton forward asserts on mixed fp16/fp32 under autocast,
            #   - the first call JIT-compiles (~400ms stall) for only ~6% steady-
            #     state gain over _chunk_parallel.
            # The old `T > C` guard sent T <= C (e.g. Oryx at T=50) through the
            # pure-Python per-step loop below, which was ~7x slower.
            with torch.autocast(device.type, enabled=False):
                S = self._chunk_parallel(S, Q, K, V, alpha, beta, out, C)
        else:
            Qh = Q.reshape(B, self.h, T, self.dk)
            Kh = K.reshape(B, self.h, T, self.dk)
            Vh = V.reshape(B, self.h, T, self.dv)
            gh = g_log.reshape(B, self.h, T)
            bh = beta.reshape(B, self.h, T)
            Sh = S.reshape(B, self.h, self.dk, self.dv)
            if (
                not torch.is_grad_enabled()
                and not torch.is_autocast_enabled("cuda")
                and can_use_fla_gated_delta_rule(Qh, Kh, Vh, gh, bh, Sh)
            ):
                out_h, S_h = fla_gated_delta_rule_forward(
                    Qh,
                    Kh,
                    Vh,
                    gh,
                    bh,
                    Sh,
                    scale=1.0,
                )
                out = out_h.reshape(BH, T, self.dv).to(dtype=dtype)
                S = S_h.reshape(BH, self.dk, self.dv).to(state_dtype)
            else:
                with torch.autocast(device.type, enabled=False):
                    Q, K, V = Q.to(state_dtype), K.to(state_dtype), V.to(state_dtype)
                    for t in range(T):
                        out[:, t], S = self._delta_step(
                            S, K[:, t], V[:, t], Q[:, t], alpha[:, t], beta[:, t]
                        )

        # ── Output gate + head-wise RMSNorm (skip for Oryx) ───────────────
        out_h = out.reshape(B, self.h, T, self.dv)  # [B, H, T, Dv]
        if not skip_gate_norm:
            g = self._output_gate(x)  # [B, H, T, Dv]
            if can_use_fused_rmsnorm_sigmoid_gate(out_h, g, self.h_rms.weight):
                out_h = fused_rmsnorm_sigmoid_gate(
                    out_h,
                    g,
                    self.h_rms.weight,
                    self.h_rms.eps,
                    gate_activation="sigmoid",
                    promote_output=True,
                )
            else:
                out_h = self.h_rms(out_h)
                out_h = out_h * torch.sigmoid(g)

        y = out_h.permute(0, 2, 1, 3).contiguous().reshape(B, T, self.h * self.dv)
        y = mask_padded_tokens(self.drop(self.o_proj(y)), padding_mask)

        next_state = S.reshape(B, self.h, self.dk, self.dv)
        return y, next_state

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        layer_state: dict | None = None,
        skip_cross_attention: bool = False,
        skip_gate_norm: bool = False,
    ) -> tuple[torch.Tensor, None, None]:
        Tq = query.size(1)
        preprojected = skip_cross_attention and key is not None and value is not None
        cross = self._maybe_cross_attention(
            query,
            key,
            value,
            attn_mask,
            key_padding_mask,
            preprojected=preprojected,
            write_rate=0.5,
        )
        if cross is not None:
            return cross, None, None

        state = layer_state if layer_state is not None else {}
        offset = state.get("gdn_position", 0)
        conv_cache = None
        if layer_state is not None and not preprojected:
            conv_cache = state.get("gdn_conv", {}).copy()
        y, next_s = self._forward_recurrent(
            query, state.get("gdn_state"), k=key, v=value,
            skip_proj=preprojected, skip_gate_norm=skip_gate_norm,
            conv_cache=conv_cache, padding_mask=key_padding_mask,
            position_offset=offset,
        )
        if layer_state is not None:
            state["gdn_state"] = next_s
            if conv_cache is not None:
                state["gdn_conv"] = conv_cache
            if self.pos_encoding_type == "rope":
                state["gdn_position"] = offset + (
                    Tq if key_padding_mask is None else (~key_padding_mask).sum(-1)
                )
        return y, None, None

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, heads={self.h}, "
            f"dk={self.dk}, dv={self.dv}, chunk_size={self.chunk_size}, "
            f"short_conv={self.use_short_conv}, "
            f"mamba_gate={self.use_mamba_gate}, beta_max={self.beta_max}"
        )
