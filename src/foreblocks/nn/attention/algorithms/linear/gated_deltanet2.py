#!/usr/bin/env python3
"""foreblocks.nn.attention.algorithms.linear.gated_deltanet2.

Gated DeltaNet-2: decoupled erase and write in linear attention (arXiv:2605.22791).

https://arxiv.org/abs/2605.22791

Decouples the erase and write operations that a single β gate forces in
GatedDeltaNetBackend: per-channel erase gate b_t controls which key coordinates read
old state, per-channel write gate w_t controls which value coordinates are
committed, and per-channel decay α_t applies Mamba2-style forgetting. Three
forward modes — sequential (exact training), chunk-parallel (WY form), and
incremental (single-step decoding).

Core API:
- GatedDeltaNet2Backend: GDN-2 with decoupled erase/write gates and chunk modes

"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.base import (
    validate_head_dimensions,
    RoPEMixin,
    mask_padded_tokens,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.algorithms.linear.gated_common import (
    CausalDepthwiseConv,
    GatedDeltaExecutionMixin,
    HeadRMSNorm,
)
from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import (
    can_use_fla_gdn2,
    can_use_fla_gdn2_chunk,
    can_use_fused_rmsnorm_sigmoid_gate,
    fla_gdn2_chunk_forward,
    fla_gdn2_forward,
    fused_rmsnorm_sigmoid_gate,
)

# ─────────────────────────────────────────────────────────────────────────────
# Main module
# ─────────────────────────────────────────────────────────────────────────────


class GatedDeltaNet2Backend(RoPEMixin, GatedDeltaExecutionMixin, nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        # Ignored kwargs for API compatibility
        attention_type: str = "standard",
        freq_modes: int = 16,
        cross_attention: bool = False,
        # GDN-2 specific
        d_key: int | None = None,
        d_val: int | None = None,
        chunk_size: int = 64,
        use_short_conv: bool = True,
        conv_kernel: int = 4,
        eps: float = 1e-6,
        allow_neg_eigval: bool = False,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
    ):
        super().__init__()
        validate_head_dimensions(d_model, n_heads, d_key, d_val)

        self.d_model = d_model
        self.h = n_heads
        self.dk = d_key or (d_model // n_heads)
        self.dv = d_val or (d_model // n_heads)
        self.chunk_size = int(chunk_size) if chunk_size and chunk_size > 1 else 0
        self.allow_neg_eigval = allow_neg_eigval
        self.pos_encoding_type = pos_encoding_type
        self.d_head = self.dk
        self._init_pos_encoding(position_config)

        # ── Projections ────────────────────────────────────────────────────
        self.q_proj = nn.Linear(d_model, self.h * self.dk, bias=False)
        self.k_proj = nn.Linear(d_model, self.h * self.dk, bias=False)
        self.v_proj = nn.Linear(d_model, self.h * self.dv, bias=False)
        self.o_proj = nn.Linear(self.h * self.dv, d_model, bias=False)

        # ── Gates ──────────────────────────────────────────────────────────
        # b: erase gate — per-channel, dk per head → [B, T, H, dk] → flattened
        self.b_proj = nn.Linear(d_model, self.h * self.dk, bias=True)

        # w: write gate — per-channel, dv per head
        self.w_proj = nn.Linear(d_model, self.h * self.dv, bias=True)

        # gk: raw projection for Mamba2-style decay
        self.gk_proj = nn.Linear(d_model, self.h, bias=True)

        # Per-head decay: A_log = log(A), A ~ uniform(1, 16)
        self.A_log = nn.Parameter(
            torch.empty(self.h, dtype=torch.float32).uniform_(1, 16).log()
        )
        self.A_log._no_weight_decay = True

        # Per-head dt bias: inverse-softplus init
        dt_min, dt_max, dt_floor = 1e-3, 1e-1, 1e-4
        dt = torch.exp(
            torch.rand(self.h, dtype=torch.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp_min(dt_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # g: output gate (gated RMSNorm style)
        gate_width = max(1, self.h * self.dv // 2)
        self.g_down = nn.Linear(d_model, gate_width, bias=False)
        self.g_up = nn.Linear(gate_width, self.h * self.dv, bias=False)

        # ── Normalisation & dropout ────────────────────────────────────────
        self.h_rms = HeadRMSNorm(self.h, self.dv, eps=eps)
        self.drop = nn.Dropout(dropout)

        # ── Optional short conv on Q, K, V ────────────────────────────────
        self.use_short_conv = use_short_conv
        if use_short_conv:
            self.q_conv = CausalDepthwiseConv(self.h * self.dk, conv_kernel)
            self.k_conv = CausalDepthwiseConv(self.h * self.dk, conv_kernel)
            self.v_conv = CausalDepthwiseConv(self.h * self.dv, conv_kernel)

        # ── Initialisation ─────────────────────────────────────────────────
        nn.init.xavier_uniform_(self.q_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.k_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.v_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.b_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.w_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.gk_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.q_proj.weight, gain=0.5)

    # ── Private helpers ─────────────────────────────────────────────────

    def _gate_params(
        self, x: torch.Tensor, BH: int, T: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T_local, _ = x.shape

        # Erase gate: b = sigmoid(b_proj(x)) ∈ [0, 1]^dk per head
        b_raw = self.b_proj(x)  # [B, T, H*dk]
        b = torch.sigmoid(b_raw).view(B, T_local, self.h, self.dk)
        if self.allow_neg_eigval:
            b = b * 2.0
        b = b.permute(0, 2, 1, 3).reshape(BH, T_local, self.dk, 1)  # [BH, T, dk, 1]

        # Write gate: w = sigmoid(w_proj(x)) ∈ [0, 1]^dv per head
        w_raw = self.w_proj(x)  # [B, T, H*dv]
        w = torch.sigmoid(w_raw).view(B, T_local, self.h, self.dv)
        w = w.permute(0, 2, 1, 3).reshape(BH, T_local, self.dv, 1)  # [BH, T, dv, 1]

        # Decay: α = exp(−exp(A_log) · softplus(gk + dt_bias)) ∈ (0, 1]
        # Computed per-head, then tiled across dk channels (each head's
        # α_h is shared by all dk/h key channels in that head).
        work = torch.promote_types(x.dtype, torch.float32)
        g_raw = self.gk_proj(x).to(work)
        if self.dt_bias is not None:
            g_raw = g_raw + self.dt_bias.to(work)
        g_log = -self.A_log.to(work).exp() * F.softplus(g_raw)
        alpha = g_log.exp().clamp(max=1.0)  # [B, T, H]
        # [B, T, H] → [B, H, T] → [BH, T, 1] → [BH, T, dk, 1]
        # Tile across dk so each head's α is shared by all its channels
        alpha = (
            alpha.transpose(1, 2)  # [B, H, T]
            .contiguous()
            .view(BH, T_local, 1)  # [BH, T, 1]
            .unsqueeze(-1)  # [BH, T, 1, 1]
            .expand(-1, -1, self.dk, 1)  # [BH, T, dk, 1]
        )
        g_log = (
            g_log.transpose(1, 2)  # [B, H, T]
            .contiguous()
            .view(BH, T_local, 1)  # [BH, T, 1]
            .unsqueeze(-1)  # [BH, T, 1, 1]
            .expand(-1, -1, self.dk, 1)  # [BH, T, dk, 1]
        )

        return b, w, alpha, g_log

    # ── Single recurrent step (GDN-2 delta rule) ─────────────────────────

    @staticmethod
    def _delta_step_gdn2(
        S: torch.Tensor,  # [BH, Dk, Dv]  current state
        k_t: torch.Tensor,  # [BH, Dk]       normalised key
        v_t: torch.Tensor,  # [BH, Dv]       value
        q_t: torch.Tensor,  # [BH, Dk]       normalised query
        b_t: torch.Tensor,  # [BH, Dk, 1]    erase gate
        w_t: torch.Tensor,  # [BH, Dv, 1]    write gate
        alpha_t: torch.Tensor,  # [BH, Dk, 1]    channel-wise decay
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Gated erase direction: e_t = b_t ⊙ k_t
        e_t = b_t.squeeze(-1) * k_t  # [BH, Dk]

        # 2. Gated write target: z_t = w_t ⊙ v_t
        z_t = w_t.squeeze(-1) * v_t  # [BH, Dv]

        # 3. Apply decay: S̄_t = Diag(α_t) · S_{t-1}
        S_decayed = alpha_t * S  # [BH, Dk, Dv]  (broadcasts over dv)

        # 4. Read from decayed state along erase direction: r_t = S̄_t^T · e_t
        r_t = torch.einsum("bid,bi->bd", S_decayed, e_t)  # [BH, Dv]

        # 5. Delta-rule update: S_t = S̄_t + k_t ⊗ (z_t − r_t)
        delta = z_t - r_t  # [BH, Dv]
        S_new = S_decayed + torch.einsum("bi,bd->bid", k_t, delta)  # [BH, Dk, Dv]

        # 6. Retrieve: o_t = S_t^T · q_t
        o_t = torch.einsum("bid,bi->bd", S_new, q_t)  # [BH, Dv]

        return o_t, S_new

    # ── Chunk-parallel forward (exact WY representation, GDN-2 style) ──────

    def _chunk_parallel(self, S0, Q, K, V, b, w, alpha, out, C):
        dtype = S0.dtype
        work = torch.promote_types(dtype, torch.float32)
        Qf, Kf, Vf = Q.to(work), K.to(work), V.to(work)
        bf, wf = b.to(work).squeeze(-1), w.to(work).squeeze(-1)
        state = S0.to(work)

        # Module gates broadcast one decay per head over key channels. Test
        # layout before casting, which can materialize the expanded dimension.
        scalar_decay = alpha.size(-2) == 1 or alpha.stride(-2) == 0
        if not scalar_decay:
            # Generic channel-wise gates cannot share one pairwise ratio. Use
            # the exact recurrence instead of overflowing inverse prefixes.
            af = alpha.to(work)
            for t in range(Q.size(1)):
                value, state = self._delta_step_gdn2(
                    state,
                    Kf[:, t],
                    Vf[:, t],
                    Qf[:, t],
                    bf[:, t, :, None],
                    wf[:, t, :, None],
                    af[:, t],
                )
                out[:, t] = value.to(dtype)
            return state.to(dtype)

        af = alpha[:, :, 0, 0].to(work)
        for start in range(0, Q.size(1), C):
            end = min(start + C, Q.size(1))
            q, k, v = Qf[:, start:end], Kf[:, start:end], Vf[:, start:end]
            erase = bf[:, start:end] * k
            target = wf[:, start:end] * v
            log_prefix = af[:, start:end].clamp_min(1e-12).log().cumsum(1)
            prefix = log_prefix.exp()
            # Clear the noncausal exponents before exp; masking infinities
            # afterwards would still produce NaN gradients through inf * 0.
            differences = (log_prefix[:, :, None] - log_prefix[:, None, :]).tril()
            ratios = differences.exp()
            coefficients = torch.tril(
                ratios * (erase @ k.transpose(-1, -2)), diagonal=-1
            )
            rhs = target - prefix[:, :, None] * (erase @ state)
            updates = torch.linalg.solve_triangular(
                coefficients, rhs, upper=False, unitriangular=True
            )
            scores = torch.tril(ratios * (q @ k.transpose(-1, -2)))
            out[:, start:end] = (
                prefix[:, :, None] * (q @ state) + scores @ updates
            ).to(dtype)
            tail = (log_prefix[:, -1, None] - log_prefix).exp()
            state = (
                prefix[:, -1, None, None] * state
                + (k * tail[:, :, None]).transpose(-1, -2) @ updates
            )
        return state.to(dtype)

    # ── Core recurrent forward (standalone, x-in) ────────────────────────────

    def _forward_recurrent(
        self,
        x: torch.Tensor,  # [B, T, D]
        state: torch.Tensor | None = None,  # [B, H, Dk, Dv]
        k: torch.Tensor | None = None,  # pre-projected K (Oryx)
        v: torch.Tensor | None = None,  # pre-projected V (Oryx)
        skip_proj: bool = False,
        skip_gate_norm: bool = False,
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
            q_raw = self.q_proj(x)
            k_raw = k
            v_raw = v
        else:
            q_raw, k_raw, v_raw = self._project(x, conv_cache, padding_mask)

        if padding_mask is not None:
            q_raw, k_raw, v_raw = (
                mask_padded_tokens(t, padding_mask) for t in (q_raw, k_raw, v_raw)
            )

        # Reshape to [BH, T, D*] and normalise Q, K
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

        b, w, alpha, g_log = self._gate_params(x, BH, T)
        if padding_mask is not None:
            pad = padding_mask[:, None, :].expand(B, self.h, T).reshape(BH, T, 1)
            pad = pad.unsqueeze(-1)
            alpha = alpha[:, :, :1].masked_fill(pad, 1).expand(-1, -1, self.dk, -1)
            b = b.masked_fill(pad, 0)
            w = w.masked_fill(pad, 0)
            g_log = g_log[:, :, :1].masked_fill(pad, 0).expand(-1, -1, self.dk, -1)

        # Keep slow decays and recurrent memory in at least FP32 across calls.
        state_dtype = torch.promote_types(dtype, torch.float32)
        S = (
            state.reshape(BH, self.dk, self.dv).contiguous().to(dtype=state_dtype)
            if state is not None
            else self._init_state(BH, device, state_dtype)
        )

        out = torch.zeros(BH, T, self.dv, device=device, dtype=dtype)
        C = self.chunk_size

        Qh = Q.reshape(B, self.h, T, self.dk)
        Kh = K.reshape_as(Qh)
        Vh = V.reshape(B, self.h, T, self.dv)
        gh = g_log.reshape_as(Qh)
        bh = b.reshape_as(Qh)
        wh = w.reshape_as(Vh)
        Sh = S.reshape(B, self.h, self.dk, self.dv)
        long_chunk = C > 0 and T > C
        if long_chunk and can_use_fla_gdn2_chunk(Qh, Kh, Vh, gh, bh, wh, Sh, C):
            out_h, S_h = fla_gdn2_chunk_forward(
                Qh, Kh, Vh, gh, bh, wh, Sh, scale=1.0, chunk_size=C
            )
            out = out_h.reshape(BH, T, self.dv).to(dtype)
            S = S_h.reshape(BH, self.dk, self.dv).to(state_dtype)
        elif (
            not long_chunk
            and not torch.is_grad_enabled()
            and can_use_fla_gdn2(Qh, Kh, Vh, gh, bh, wh, Sh, 0, recurrent=True)
        ):
            out_h, S_h = fla_gdn2_forward(
                Qh, Kh, Vh, gh, bh, wh, Sh, scale=1.0, chunk_size=0, recurrent=True
            )
            out = out_h.reshape(BH, T, self.dv).to(dtype)
            S = S_h.reshape(BH, self.dk, self.dv).to(state_dtype)
        elif C and T > 1 and (torch.is_grad_enabled() or T >= 8 or long_chunk):
            with torch.autocast(device.type, enabled=False):
                S = self._chunk_parallel(S, Q, K, V, b, w, alpha, out, C)
        else:
            with torch.autocast(device.type, enabled=False):
                Q, K, V = Q.to(state_dtype), K.to(state_dtype), V.to(state_dtype)
                b, w = b.to(state_dtype), w.to(state_dtype)
                for t in range(T):
                    out[:, t], S = self._delta_step_gdn2(
                        S, K[:, t], V[:, t], Q[:, t], b[:, t], w[:, t], alpha[:, t]
                    )

        # Output gate + head-wise RMSNorm
        out_h = out.reshape(B, self.h, T, self.dv)
        if not skip_gate_norm:
            g = self._output_gate(x)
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

    # ── Single-step incremental forward ─────────────────────────────────────

    def _step(
        self,
        x_t: torch.Tensor,  # [B, 1, D]
        state: torch.Tensor | None,  # [B, H, Dk, Dv]
        skip_gate_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_recurrent(x_t, state, skip_gate_norm=skip_gate_norm)

    # ── Public forward - matches MultiAttention / LinearAttention API ──────────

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
    ) -> tuple[torch.Tensor, None, dict | None]:
        B, Tq, D = query.shape

        # ── Cross-attention ────────────────────────────────────────────────
        is_cross = (key is not None and key is not query) or (
            value is not None and value is not query
        )
        validate_linear_attention_mask(
            attn_mask,
            query,
            key if key is not None else query,
            not is_cross or (skip_cross_attention and value is not None),
        )
        preprojected = skip_cross_attention and key is not None and value is not None
        if is_cross and not preprojected:
            memory = query if key is None else key
            y = self._cross_attention_approx(
                query,
                memory,
                memory if value is None else value,
                key_padding_mask,
                write_rate=1.0
            )
            return y, None, None

        state = layer_state if layer_state is not None else {}
        offset = state.get("gdn2_position", 0)
        conv_cache = None if preprojected else state.get("gdn2_conv", {}).copy()
        y, next_s = self._forward_recurrent(
            query,
            state.get("gdn2_state"),
            k=key,
            v=value,
            skip_proj=preprojected,
            skip_gate_norm=skip_gate_norm,
            conv_cache=conv_cache,
            padding_mask=key_padding_mask,
            position_offset=offset,
        )
        if conv_cache is not None:
            state["gdn2_conv"] = conv_cache
        state["gdn2_state"] = next_s
        if self.pos_encoding_type == "rope":
            state["gdn2_position"] = offset + (
                Tq if key_padding_mask is None else (~key_padding_mask).sum(-1)
            )
        return y, None, None if preprojected else state

    def forward_standalone(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        *,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_recurrent(
            x, state, padding_mask=key_padding_mask, position_offset=position_offset
        )

    # ── Standalone x-in interface ────────────────────────────────────────────

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, heads={self.h}, "
            f"dk={self.dk}, dv={self.dv}, chunk_size={self.chunk_size}, "
            f"short_conv={self.use_short_conv}, neg_eigval={self.allow_neg_eigval}"
        )
