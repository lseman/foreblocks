"""foreblocks.nn.attention.algorithms.linear.kimi.

Kimi Delta Attention (KDA) — per-channel forget gate linear attention (arXiv:2510.26692).

https://arxiv.org/abs/2510.26692

DeltaNet variant with per-channel vector forget gate (α_t ∈ [0,1]^{d_h} per
head) instead of GatedDeltaNetBackend's scalar gate. Uses L2-normalized Q, K with
short causal convolutions, bottleneck gating projections, and Mamba2-style
decay initialization. Supports chunk-parallel and exact sequential modes.

Core API:
- KimiAttentionBackend: public adapter with LinearAttention-compatible forward API
- _KDA_Fast: core KDA layer with sequential and chunk-parallel forward

"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.kernels.attention.delta_train import train_delta
from foreblocks.kernels.attention.kimi import (
    HAS_TRITON,
    kimi_scan,
    supports_scan_dtypes,
)
from foreblocks.kernels.normalization.gated import (
    can_use_fused_rmsnorm_sigmoid_gate,
    fused_rmsnorm_sigmoid_gate,
)
from foreblocks.kernels.normalization.rms_norm import rms_norm_fallback
from foreblocks.nn.attention.algorithms.linear.base import (
    RoPEMixin,
    mask_padded_tokens,
    normalize_head_direction,
    streaming_causal_conv1d,
    validate_head_dimensions,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.algorithms.linear.delta_chunks import delta_chunks
from foreblocks.nn.attention.config import AttentionPositionConfig
from foreblocks.ops.attention import can_use_fla_kda, fla_kda_forward

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_EPS: float = 1e-6
_DEFAULT_NORM_EPS: float = 1e-5
_DEFAULT_CHUNK_SIZE: int = 64


# ─────────────────────────────────────────────────────────────────────────────
# Causal ShortConv (mirrors fla.modules.ShortConvolution)
# ─────────────────────────────────────────────────────────────────────────────
class _ShortConv1d(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int = 4,
        bias: bool = False,
        activation: str = "silu",
    ):
        super().__init__()
        if activation != "silu":
            raise ValueError("only 'silu' activation is supported")
        pad = kernel_size - 1
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,  # depthwise
            padding=pad,
            bias=bias,
        )
        self.kernel_size = kernel_size

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if cu_seqlens is not None:
            raise ValueError("packed short convolution is unsupported")
        history = {"history": cache} if cache is not None else {}
        out = streaming_causal_conv1d(
            x.transpose(1, 2),
            self.conv,
            history,
            activation="silu",
            padding_mask=padding_mask,
        )
        final_cache = history["history"] if output_final_state else None
        return out.transpose(1, 2), final_cache


# ─────────────────────────────────────────────────────────────────────────────
# Head-wise RMSNorm (for output gating)
# ─────────────────────────────────────────────────────────────────────────────
class _HeadwiseRMSNorm(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, eps: float = _DEFAULT_NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_fallback(x, self.weight[None, :, None, :], self.eps)


# ─────────────────────────────────────────────────────────────────────────────
# KDA Sequential Step — Kimi Linear recurrence
# ─────────────────────────────────────────────────────────────────────────────
def _kda_seq_step(
    S: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    q_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    decayed = alpha_t.unsqueeze(-1) * S
    predicted = torch.bmm(k_t.unsqueeze(1), decayed).squeeze(1)
    delta = beta_t * (v_t - predicted)
    next_state = decayed + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    output = torch.bmm(next_state.transpose(1, 2), q_t.unsqueeze(-1)).squeeze(-1)
    return output, next_state


# ─────────────────────────────────────────────────────────────────────────────
# KDA chunk solve with a sequential reference for short or recurrent calls
# ─────────────────────────────────────────────────────────────────────────────
def _kda_chunk_parallel(
    S: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    alpha: torch.Tensor,  # [BH, T, Dk] per-step decay in (0, 1]
    beta: torch.Tensor,  # [BH, T, 1] already sigmoid'd
    out: torch.Tensor,
    C: int,
) -> torch.Tensor:
    B, H, T, Dk = Q.shape[:4]
    Dv = V.shape[-1]
    BH = B * H

    # Flatten to [BH, T, D*]
    Qf = Q.view(BH, T, Dk)
    Kf = K.view(BH, T, Dk)
    Vf = V.view(BH, T, Dv)

    if C > 1 and T >= 16 and BH:
        # Channel-wise products use a [BH, blocks, width, width, Dk]
        # workspace. Smaller tiles bound memory during backward.
        values, state = delta_chunks(
            S, Qf, Kf, beta * Kf, beta * Vf, min(C, 16), channel_decay=alpha
        )
        out.copy_(values)
        return state

    # Unbind once so backward assembles each input gradient in one pass.
    # Indexing full sequences per token creates a full-size scatter per step.
    C = C or max(T, 1)
    for start in range(0, T, C):
        steps = [
            values[:, start : start + C].unbind(dim=1)
            for values in (Kf, Vf, Qf, alpha, beta)
        ]
        outputs = []
        for k_t, v_t, q_t, a_t, b_t in zip(*steps):
            output, S = _kda_seq_step(S, k_t, v_t, q_t, a_t, b_t)
            outputs.append(output)
        out[:, start : start + C] = torch.stack(outputs, dim=1)

    return S


# ─────────────────────────────────────────────────────────────────────────────
# Core KDA layer — Kimi Linear architecture
# ─────────────────────────────────────────────────────────────────────────────
class _KDA_Fast(RoPEMixin, nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_k: int | None = None,
        d_v: int | None = None,
        expand_v: float = 1.0,
        dropout: float = 0.0,
        shortconv_mode: str = "depthwise",
        conv_kernel: int = 4,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        safe_updates: bool = True,
        alpha_min: float = 0.1,
        use_triton: bool = True,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
    ):
        super().__init__()
        validate_head_dimensions(d_model, num_heads, d_k, d_v)

        self.h = num_heads
        self.dk = d_k or (d_model // num_heads)
        self.d_head = self.dk
        self.pos_encoding_type = pos_encoding_type
        self._init_pos_encoding(position_config)
        self.dv = int(d_model // num_heads * expand_v) if d_v is None else d_v
        if self.dv <= 0:
            raise ValueError("expand_v must produce a positive value projection width")
        self.d_model = d_model
        self.expand_v = expand_v

        self.chunk_size = max(int(chunk_size), 0)
        self.safe_updates = bool(safe_updates)
        self.alpha_min = float(alpha_min)
        self.use_triton = use_triton

        # ── Short convolutions (causal, mirrors fla.modules.ShortConvolution) ──
        self.use_short_conv = shortconv_mode != "off"
        if self.use_short_conv:
            self.q_conv1d = _ShortConv1d(
                self.dk * self.h,
                kernel_size=conv_kernel,
                bias=False,
                activation="silu",
            )
            self.k_conv1d = _ShortConv1d(
                self.dk * self.h,
                kernel_size=conv_kernel,
                bias=False,
                activation="silu",
            )
            self.v_conv1d = _ShortConv1d(
                self.dv * self.h,
                kernel_size=conv_kernel,
                bias=False,
                activation="silu",
            )
        else:
            self.q_conv1d = self.k_conv1d = self.v_conv1d = None

        # ── Q / K / V projections (no bias — matches official) ──
        self.q_proj = nn.Linear(d_model, num_heads * self.dk, bias=False)
        self.k_proj = nn.Linear(d_model, num_heads * self.dk, bias=False)
        self.v_proj = nn.Linear(d_model, num_heads * self.dv, bias=False)

        # ── Gating: f_proj (for α) and b_proj (for β) ──
        # f_proj: bottleneck structure [d_model → head_dim → gate_dim]
        self.gate_dim = self.dk  # per value-head, per key-dim gating
        self.f_proj = nn.Sequential(
            nn.Linear(d_model, self.dv, bias=False),
            nn.Linear(self.dv, self.h * self.gate_dim, bias=False),
        )

        # b_proj: single linear [d_model → num_heads]
        self.b_proj = nn.Linear(d_model, self.h, bias=False)

        # ── A_log (constant per-head) and dt_bias (per-head per-key-dim) ──
        # A_log: uniform [1, 16] in linear space → log
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.h, dtype=torch.float32).uniform_(1, 16))
        )
        self.A_log._no_weight_decay = True

        # dt_bias: inverse time step initialization
        dt = torch.exp(
            torch.rand(self.h * self.dk, dtype=torch.float32)
            * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # ── Output: g_proj (two-layer bottleneck) + RMSNorm + projection ──
        self.g_proj = nn.Sequential(
            nn.Linear(d_model, self.dv, bias=False),
            nn.Linear(self.dv, self.h * self.dv, bias=True),
        )
        self.h_rms = _HeadwiseRMSNorm(self.h, self.dv, eps=_DEFAULT_NORM_EPS)
        self.o_proj = nn.Linear(self.h * self.dv, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    # ── helpers ─────────────────────────────────────────────────────────────

    def _l2_norm(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return normalize_head_direction(x, math.sqrt(eps))

    def _init_state(
        self, BH: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.zeros(BH, self.dk, self.dv, device=device, dtype=dtype)

    def _project_qkv(
        self,
        x: torch.Tensor,
        conv_cache: dict | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape

        if self.use_short_conv:
            q_raw = self.q_proj(x).transpose(1, 2)  # [B, H*dk, T]
            k_raw = self.k_proj(x).transpose(1, 2)
            v_raw = self.v_proj(x).transpose(1, 2)

            cache = conv_cache if conv_cache is not None else {}
            q, cache["q"] = self.q_conv1d(
                q_raw,
                cache.get("q"),
                output_final_state=True,
                padding_mask=padding_mask,
            )
            k, cache["k"] = self.k_conv1d(
                k_raw,
                cache.get("k"),
                output_final_state=True,
                padding_mask=padding_mask,
            )
            v, cache["v"] = self.v_conv1d(
                v_raw,
                cache.get("v"),
                output_final_state=True,
                padding_mask=padding_mask,
            )

            q = q.transpose(1, 2)  # [B, T, H*dk]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            q = F.silu(self.q_proj(x))
            k = F.silu(self.k_proj(x))
            v = F.silu(self.v_proj(x))

        # Reshape: [B, T, H*D] → [B, T, H, D]
        q = q.view(B, T, self.h, self.dk).permute(0, 2, 1, 3)  # [B, H, T, Dk]
        k = k.view(B, T, self.h, self.dk).permute(0, 2, 1, 3)
        v = v.view(B, T, self.h, self.dv).permute(0, 2, 1, 3)

        return q, k, v

    def _compute_gate_params(
        self,
        x: torch.Tensor,
        BH: int,
        T: int,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)

        # Gate parameters: per-step decay α and β
        # Following Kimi Linear KDA gating:
        #   g = -exp(A_log) * softplus(f_proj(x) + dt_bias)   [log-space per-step decay]
        #   α_step = exp(g)                                    [per-step decay in (0,1]]
        #   α_cum = exp(cumsum(g))                             [cumulative decay]
        f_out = self.f_proj(x)  # [B, T, H*gate_dim]
        f_out = f_out.view(B, T, self.h, self.gate_dim)  # [B, T, H, K]

        # dt_bias: [H*K] → [1, 1, H, K]
        if dt_bias is not None:
            dt_b = dt_bias.view(1, 1, self.h, self.gate_dim)
        else:
            dt_b = self.dt_bias.view(1, 1, self.h, self.gate_dim)

        # A_log: [H] → [1, 1, H, 1] for broadcasting with [B, T, H, K]
        if A_log is not None:
            a_l = A_log.view(1, 1, self.h, 1)
        else:
            a_l = self.A_log.view(1, 1, self.h, 1)

        # g is the log of per-step decay (negative value)
        # A_log stores log(rate), not the rate itself. Keep gate arithmetic in
        # FP32 for low-precision models, preserving FP64 when requested.
        work = torch.promote_types(f_out.dtype, torch.float32)
        g = -a_l.to(work).exp() * F.softplus(f_out.to(work) + dt_b.to(work))

        # Per-step decay: α_step = exp(g) in (0, 1]
        alpha_step = g.exp()  # [B, T, H, K]

        if self.safe_updates:
            alpha_step = alpha_step.clamp(min=self.alpha_min, max=1.0)
            g = alpha_step.clamp_min(1e-12).log()

        # Reshape to [BH, T, D*]
        alpha_step = alpha_step.to(x.dtype).permute(0, 2, 1, 3).reshape(BH, T, self.dk)
        g_flat = (
            g.to(x.dtype).permute(0, 2, 1, 3).reshape(BH, T, self.dk)
        )  # [BH, T, Dk]

        # Beta: sigmoid(b_proj(x))
        b_raw = self.b_proj(x)  # [B, T, H]
        beta = torch.sigmoid(b_raw)  # [B, T, H]
        beta = beta.permute(0, 2, 1).contiguous().reshape(BH, T, 1)

        return alpha_step, g_flat, beta

    # ── main forward ──────────────────────────────────────────────────────────

    def forward(
        self,
        x: torch.Tensor,  # [B, T, D]
        state: torch.Tensor | None = None,  # [B, H, Dk, Dv]
        conv_cache: dict | None = None,
        padding_mask: torch.Tensor | None = None,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        validate_key_padding_mask(padding_mask, B, T, x.device)
        x = mask_padded_tokens(x, padding_mask)
        device, dtype = x.device, x.dtype
        if B == 0 or T == 0:
            # No tokens advance either the convolution history or the memory.
            if state is None:
                state = x.new_zeros(B, self.h, self.dk, self.dv)
            return self.o_proj(self.v_proj(x)), state

        Q, K, V = self._project_qkv(x, conv_cache, padding_mask)  # each [B, H, T, D*]

        Q, K = self._apply_rope(Q, K, position_offset, padding_mask)
        # L2 normalize Q and K (matches official kernel)
        BH = B * self.h
        Q = self._l2_norm(Q.reshape(BH, T, self.dk)).view(B, self.h, T, self.dk)
        K = self._l2_norm(K.reshape(BH, T, self.dk)).view(B, self.h, T, self.dk)
        V_heads = V.contiguous()
        V = V_heads.reshape(BH, T, self.dv)

        # Cast gate params to input dtype (handles .double() / .half())
        A_log_cast = self.A_log.to(dtype)  # [H]
        dt_bias_cast = self.dt_bias.to(dtype)  # [H*K]
        alpha_step, g_flat, beta = self._compute_gate_params(
            x, BH, T, A_log_cast, dt_bias_cast
        )
        if padding_mask is not None:
            pad = padding_mask[:, None, :].expand(B, self.h, T).reshape(BH, T, 1)
            alpha_step = alpha_step.masked_fill(pad, 1)
            g_flat = g_flat.masked_fill(pad, 0)
            beta = beta.masked_fill(pad, 0)
        # alpha_step  [BH, T, Dk]  per-step decay in (0, 1]
        # g_flat      [BH, T, Dk]  per-step log-decay (for chunk WY)
        # beta        [BH, T, 1]

        # State
        S = (
            state.reshape(BH, self.dk, self.dv).contiguous()
            if state is not None
            else self._init_state(BH, device, dtype)
        )

        C = self.chunk_size if self.chunk_size and self.chunk_size > 1 else 0
        state_dtype = torch.promote_types(S.dtype, dtype)

        g_heads = g_flat.reshape(B, self.h, T, self.dk)
        beta_heads = beta.reshape(B, self.h, T)
        S_heads = S.reshape(B, self.h, self.dk, self.dv)
        # FLA chunk accumulation can lose FP32 precision across stream splits.
        if C and Q.dtype != torch.float32 and can_use_fla_kda(
            Q, K, V_heads, g_heads, beta_heads, S_heads, C, recurrent=False
        ):
            out_h, S_h = fla_kda_forward(
                Q,
                K,
                V_heads,
                g_heads,
                beta_heads,
                S_heads,
                scale=1.0,
                chunk_size=C,
                recurrent=False,
            )
            out = out_h.reshape(BH, T, self.dv).to(dtype=dtype)
            S_final = S_h.reshape(BH, self.dk, self.dv).to(state_dtype)
        elif (
            (not C)
            and (not torch.is_grad_enabled())
            and can_use_fla_kda(
                Q, K, V_heads, g_heads, beta_heads, S_heads, 0, recurrent=True
            )
        ):
            out_h, S_h = fla_kda_forward(
                Q,
                K,
                V_heads,
                g_heads,
                beta_heads,
                S_heads,
                scale=1.0,
                chunk_size=0,
                recurrent=True,
            )
            out = out_h.reshape(BH, T, self.dv).to(dtype=dtype)
            S_final = S_h.reshape(BH, self.dk, self.dv).to(state_dtype)
        elif (
            self.use_triton
            and HAS_TRITON
            and Q.is_cuda
            and not torch.is_grad_enabled()
            and BH > 0
            and 0 < T <= 2048
            and 0 < self.dk <= 128
            and 0 < self.dv <= 128
            and S.dtype == dtype
            and supports_scan_dtypes(S, Q, K, V, alpha_step, beta)
        ):
            out, S_final = kimi_scan(Q, K, V, alpha_step, beta, S)
        else:
            work = torch.promote_types(state_dtype, torch.float32)
            # The scan and chunk solve both use FP32 memory under autocast.
            with torch.autocast(device.type, enabled=False):
                q, k, v, a, b, initial = (
                    t.to(work) for t in (Q, K, V, alpha_step, beta, S)
                )
                fused = None
                if C and self.use_triton and Q.is_cuda and torch.is_grad_enabled():
                    fused = train_delta(q.flatten(0, 1), k.flatten(0, 1), v, a, b, initial)
                if fused is None:
                    out = torch.empty(BH, T, self.dv, device=device, dtype=dtype)
                    final = _kda_chunk_parallel(initial, q, k, v, a, b, out, C)
                else:
                    out, final = fused
                    out = out.to(dtype)
                S_final = final.to(state_dtype)

        # ── Output head ──
        output_heads = out.reshape(B, self.h, T, self.dv)

        # Output gate: RMSNorm × sigmoid(g_proj(x))
        g_out = self.g_proj(x)  # [B, T, H*Dv]
        g_out = g_out.view(B, T, self.h, self.dv).permute(0, 2, 1, 3)  # [B, H, T, Dv]
        if can_use_fused_rmsnorm_sigmoid_gate(output_heads, g_out, self.h_rms.weight):
            output_heads = fused_rmsnorm_sigmoid_gate(
                output_heads,
                g_out,
                self.h_rms.weight,
                self.h_rms.eps,
                gate_activation="sigmoid",
                promote_output=True,
            )
        else:
            output_heads = self.h_rms(output_heads) * torch.sigmoid(g_out)
        y = (
            output_heads.permute(0, 2, 1, 3)
            .contiguous()
            .reshape(B, T, self.h * self.dv)
        )
        y = mask_padded_tokens(self.drop(self.o_proj(y)), padding_mask)

        next_state = S_final.reshape(B, self.h, self.dk, self.dv)
        return y, next_state


# ─────────────────────────────────────────────────────────────────────────────
# Public adapter — drop-in replacement for MultiAttention / LinearAttention
# ─────────────────────────────────────────────────────────────────────────────
class KimiAttentionBackend(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        cross_attention: bool = False,
        d_key: int | None = None,
        d_val: int | None = None,
        expand_v: float = 1.0,
        shortconv_mode: str = "depthwise",
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        conv_kernel: int = 4,
        safe_updates: bool = True,
        alpha_min: float = 0.1,
        use_triton: bool = True,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
    ):
        super().__init__()
        if cross_attention:
            raise ValueError(
                "KimiAttentionBackend is self-attention only. "
                "Pass cross_attention=False (default)."
            )
        self.pos_encoding_type = position_config.encoding if position_config is not None else pos_encoding_type

        self.kda = _KDA_Fast(
            d_model=d_model,
            num_heads=n_heads,
            d_k=d_key,
            d_v=d_val,
            expand_v=expand_v,
            dropout=dropout,
            shortconv_mode=shortconv_mode,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
            safe_updates=safe_updates,
            alpha_min=alpha_min,
            use_triton=use_triton,
            pos_encoding_type=self.pos_encoding_type,
            position_config=position_config,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = True,  # always causal
        layer_state: dict | None = None,
    ) -> tuple[torch.Tensor, None, dict | None]:
        validate_linear_attention_mask(attn_mask, query, key, True)
        validate_key_padding_mask(
            key_padding_mask, query.size(0), query.size(1), query.device
        )
        next_state = layer_state if layer_state is not None else {}
        S = next_state.get("S")
        state_shape = (query.size(0), self.kda.h, self.kda.dk, self.kda.dv)
        if S is not None and (not isinstance(S, torch.Tensor) or S.shape != state_shape):
            raise ValueError(f"Kimi state S must be a tensor with shape {state_shape}")

        offset = next_state.get("kimi_position", 0)
        # Self-attention: pass x as query (key/value unused, passed for compat)
        conv_cache = next_state.get("kimi_conv", {}).copy() if self.kda.use_short_conv else None
        out, S_next = self.kda(
            query,
            state=S,
            conv_cache=conv_cache,
            padding_mask=key_padding_mask,
            position_offset=offset,
        )
        if self.pos_encoding_type == "rope":
            next_state["kimi_position"] = offset + (
                query.size(1) if key_padding_mask is None else (~key_padding_mask).sum(-1)
            )
        next_state["S"] = S_next
        if conv_cache is not None:
            next_state["kimi_conv"] = conv_cache
        else:
            next_state.pop("kimi_conv", None)
        return out, None, next_state
