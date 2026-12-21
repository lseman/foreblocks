"""Encoder-to-decoder context bridges: attention pooling vs. learned-query pooling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.tensors import architecture_weights
from ..common.attention_math import (
    _biased_kernel_weights,
    _alibi_relative_bias,
    _make_alibi_slopes,
    _cosine_unit_vector,
    _scale_probsparse_values,
    _probsparse_top_queries,
    _seasonal_relative_bias,
    _select_bias_rows,
    _add_sinusoidal_positions,
)
from .positional import RotaryPositionalEncoding
from .primitives import RMSNorm

__all__ = [
    "AttentionBridge",
    "LearnedPoolingBridge",
]


class AttentionBridge(nn.Module):
    """Unified cross-attention bridge with searchable attention type.

    Attention modes
    ---------------
    "none"       – identity passthrough (no cross-attention)
    "sdp"        – scaled dot-product attention              O(T·S)
    "linear"     – ELU+1 Performer kernelised attention      O(T+S)
    "probsparse" – Informer ProbSparse: selects top-u queries
                   by sparsity score, fills rest with mean(V) O(L log L)
    "cosine"     – CosFormer: L2-norm Q/K + ReLU feature map O(T+S)
    "local"      – sliding-window cross-attention aligned
                   by seq-length ratio                       O(T·W), W≪S

    When ``attention_type="auto"`` (default), the module owns its own ``attn_alphas``
    over all modes and performs DARTS-style mixing during search.
    Pass a fixed string to pin a mode without searchable parameters.
    """

    MODES: tuple[str, ...] = ("none", "sdp", "linear", "probsparse", "cosine", "local")
    POSITION_MODES: tuple[str, ...] = ("rope", "alibi", "none", "seasonal")

    # Fraction of encoder length used as local window (clamped ≥ 4)
    LOCAL_WINDOW_RATIO: float = 0.25
    # Informer constant: n_top = min(L_Q, c * ln(L_Q + 1))
    PROBSPARSE_C: int = 5

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        attention_type: str = "auto",
        position_mode: str = "rope",
        attention_modes: Sequence[str] | None = None,
        temperature: float = 1.0,
        variant_gdas: bool = False,
    ):
        super().__init__()
        candidates = self.MODES if attention_modes is None else attention_modes
        resolved_modes = tuple(str(mode).lower() for mode in candidates)
        if not resolved_modes:
            raise ValueError("attention_modes must contain at least one mode")
        unknown = set(resolved_modes).difference(self.MODES)
        if unknown:
            raise ValueError(f"Unsupported cross-attention modes: {sorted(unknown)}")
        if len(set(resolved_modes)) != len(resolved_modes):
            raise ValueError("attention_modes contains duplicate candidates")
        self.MODES = resolved_modes
        resolved_attention_type = str(attention_type).lower()
        resolved_position_mode = str(position_mode).lower()
        if resolved_attention_type not in (*self.MODES, "auto"):
            raise ValueError(
                f"attention_type must be one of {(*self.MODES, 'auto')}, got {resolved_attention_type!r}"
            )
        if resolved_position_mode not in (*self.POSITION_MODES, "auto"):
            raise ValueError(
                f"position_mode must be one of {(*self.POSITION_MODES, 'auto')}, got {resolved_position_mode!r}"
            )
        self.d_model = int(d_model)
        self.attention_type = resolved_attention_type
        self.searchable = resolved_attention_type == "auto"
        self.position_mode = resolved_position_mode
        self.position_searchable = resolved_position_mode == "auto"
        self.temperature = max(float(temperature), 1e-3)
        self.variant_gdas = bool(variant_gdas)

        self.num_heads = min(max(1, int(num_heads)), self.d_model)
        while self.d_model % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.dropout_p = float(max(dropout, 0.0))
        self.norm = RMSNorm(self.d_model)

        if self.searchable:
            self.register_parameter(
                "attn_alphas",
                nn.Parameter(0.01 * torch.randn(len(self.MODES))),
            )
        if self.position_searchable:
            self.register_parameter(
                "position_alphas",
                nn.Parameter(0.01 * torch.randn(len(self.POSITION_MODES))),
            )
        self.rotary_emb = RotaryPositionalEncoding(
            self.head_dim, max_seq_len=1024, base=500000.0
        )
        self.register_buffer(
            "alibi_slopes",
            _make_alibi_slopes(self.num_heads),
            persistent=False,
        )
        self.positional_scale = nn.Parameter(torch.tensor(1.0))
        # Learnable inverse-temperature for cosine kernel (see SelfAttention).
        self.cos_log_scale = nn.Parameter(torch.tensor(math.log(self.head_dim**0.5)))
        # Deterministic generator for ProbSparse sampling.
        self._probsparse_gen = torch.Generator().manual_seed(0xC0FFEE)
        self._eval_samples = None

    def set_temperature(self, temperature: float) -> None:
        self.temperature = max(float(temperature), 1e-3)

    def set_variant_gdas(self, enabled: bool) -> None:
        self.variant_gdas = bool(enabled)

    # ------------------------------------------------------------------
    # Internal helpers — all return [B, L_dec, d_model]
    # ------------------------------------------------------------------

    def _reshape(self, x: torch.Tensor, B: int, L: int) -> torch.Tensor:
        """[B, L, D] → [B, H, L, hd]"""
        return x.reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge(self, x: torch.Tensor, B: int, L: int) -> torch.Tensor:
        """[B, H, L, hd] → [B, L, D]"""
        return x.transpose(1, 2).contiguous().reshape(B, L, self.d_model)

    def _position_mix_weights(self, tau=None, hard=None) -> torch.Tensor:
        """Soft (differentiable) weights over POSITION_MODES.

        When searchable + training, use Gumbel-Softmax (hard when
        ``variant_gdas`` is set, with straight-through gradient) so
        ``position_alphas`` receives gradient signal. When not searchable,
        returns a one-hot vector on ``self.position_mode``.
        """
        if not self.position_searchable or not hasattr(self, "position_alphas"):
            ref = next(self.parameters())
            w = ref.new_zeros(len(self.POSITION_MODES))
            resolved = (
                self.position_mode
                if self.position_mode in self.POSITION_MODES
                else "rope"
            )
            w[self.POSITION_MODES.index(resolved)] = 1.0
            return w
        tau = max(float(self.temperature if tau is None else tau), 1e-3)
        return architecture_weights(
            self.position_alphas, tau, sample=self.training, hard=self.variant_gdas if hard is None else hard,
        )

    def get_position_mode_probs(self) -> torch.Tensor:
        if self.position_searchable and hasattr(self, "position_alphas"):
            return F.softmax(self.position_alphas.detach(), dim=0)
        ref = next(self.parameters())
        probs = ref.new_zeros(len(self.POSITION_MODES))
        resolved = (
            self.position_mode if self.position_mode in self.POSITION_MODES else "rope"
        )
        probs[self.POSITION_MODES.index(resolved)] = 1.0
        return probs

    def resolve_position_mode(self) -> str:
        if self.position_searchable:
            return self.POSITION_MODES[int(self.position_alphas.argmax().item())]
        return self.position_mode

    def freeze_position_mode(self, position_mode: str) -> None:
        resolved = str(position_mode).lower()
        self.position_mode = resolved if resolved in self.POSITION_MODES else "rope"
        self.position_searchable = False
        if hasattr(self, "position_alphas"):
            self._parameters.pop("position_alphas", None)
            try:
                delattr(self, "position_alphas")
            except AttributeError:
                pass

    def _build_relative_bias(
        self, position_mode: str, query_len: int, key_len: int, device, dtype, query_rows=None, *, lag_offset=0
    ) -> torch.Tensor | None:
        if position_mode == "alibi":
            return _alibi_relative_bias(
                self.alibi_slopes, query_len, key_len, device=device, dtype=dtype, query_rows=query_rows, lag_offset=lag_offset
            )
        if position_mode == "seasonal":
            return _seasonal_relative_bias(
                query_len,
                key_len,
                self.num_heads,
                device=device,
                dtype=dtype,
                query_rows=query_rows, lag_offset=lag_offset,
            )
        return None

    def _apply_position_mode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_mode: str,
        q_len: int,
        k_len: int,
        *,
        defer_bias: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if position_mode == "rope":
            return (*self.rotary_emb.apply_pair(q, k), None)
        if position_mode == "none":
            return q, k, None
        if position_mode == "seasonal":
            q, k = _add_sinusoidal_positions(q, k, self.positional_scale)
        bias = None if defer_bias else self._build_relative_bias(
            position_mode, q_len, k_len, q.device, q.dtype
        )
        return q, k, bias

    # ---- vanilla SDP --------------------------------------------------

    def _sdp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        B: int,
        L_dec: int,
        L_enc: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._reshape(q, B, L_dec)
        k = self._reshape(k, B, L_enc)
        v = self._reshape(v, B, L_enc)
        dropout_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=dropout_p,
            is_causal=False,
            scale=self.scale,
        )
        return self._merge(out, B, L_dec)

    # ---- Performer / ELU+1 linear ------------------------------------

    @staticmethod
    def _elu_feature(x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    @staticmethod
    def _kernel_average(q_f, k_f, values):
        # Factor out channel magnitudes before summing over source tokens.
        # The detached scale cancels algebraically in the weighted average.
        scale = None
        if values.dtype != torch.float16 and values.size(2):
            scale = values.detach().abs().amax(dim=2, keepdim=True).clamp_min(1)
        values = values.to(q_f.dtype)
        if scale is not None:
            values = values / scale
        kv = torch.einsum("bhtd,bhtv->bhdv", k_f, values)
        denom = torch.einsum("bhtd,bhd->bht", q_f, k_f.sum(dim=2)).clamp_min(1e-6)
        out = torch.einsum("bhtd,bhdv->bhtv", q_f, kv) / denom.unsqueeze(-1)
        return out if scale is None else out * scale

    def _linear(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        B: int,
        L_dec: int,
        L_enc: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._reshape(q, B, L_dec)
        k = self._reshape(k, B, L_enc)
        v = self._reshape(v, B, L_enc)
        dtype = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_f = self._elu_feature(q.to(dtype) * self.scale)
            k_f = self._elu_feature(k.to(dtype))
            if bias is None:
                out = self._kernel_average(q_f, k_f, v)
            else:
                scores = q_f @ k_f.transpose(-1, -2)
                out = _biased_kernel_weights(scores, bias) @ v.to(dtype)
        out = out.to(v.dtype)
        if self.training and self.dropout_p > 0:
            out = F.dropout(out, p=self.dropout_p)
        return self._merge(out, B, L_dec)

    # ---- Informer ProbSparse -----------------------------------------

    def _sample_encoder_keys(self, length, count, device):
        generator = self._probsparse_gen
        if self.training:
            return torch.randperm(length, generator=generator, device="cpu")[:count].to(device)

        key = (generator.initial_seed(), length, count, device)
        cached = self._eval_samples
        if cached is None or cached[0] != key:
            # Validation uses the seed independently of the training generator's state.
            generator = torch.Generator().manual_seed(key[0])
            permutation = torch.randperm(length, generator=generator, device="cpu")
            cached = (key, permutation[:count].to(device, copy=True))
            self._eval_samples = cached
        return cached[1]

    def _probsparse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        B: int,
        L_dec: int,
        L_enc: int,
        bias: torch.Tensor | None = None,
        *,
        deferred_mode: str | None = None,
    ) -> torch.Tensor:
        c = self.PROBSPARSE_C
        n_top = min(L_dec, max(1, int(c * math.log(L_dec + 1))))
        # A shared mean cannot represent a different set of allowed keys per query.
        # With a single key, dropout-free exact attention also returns the
        # sole value. During dropout training only selected rows are dropped.
        sole_value = L_enc == 1 and (not self.training or self.dropout_p == 0)
        if n_top == L_dec or L_enc == 0 or sole_value or (bias is not None and bias.dtype == torch.bool):
            if bias is None and deferred_mode is not None:
                bias = self._build_relative_bias(deferred_mode, L_dec, L_enc, q.device, q.dtype)
            return self._sdp(q, k, v, B, L_dec, L_enc, bias)
        q = self._reshape(q, B, L_dec)  # [B, H, L_dec, hd]
        k = self._reshape(k, B, L_enc)  # [B, H, L_enc, hd]
        v = self._reshape(v, B, L_enc)  # [B, H, L_enc, hd]

        n_sample = min(L_enc, max(1, int(c * math.log(L_enc + 1))))

        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            k_sample = k
            if n_sample < L_enc:
                sample_idx = self._sample_encoder_keys(L_enc, n_sample, q.device)
                k_sample = k[:, :, sample_idx, :]
            top_idx = _probsparse_top_queries(q, k_sample, n_top)  # [B, H, n_top]

        # Lazy fill: initialise output as mean(V) broadcast to query shape
        v, value_scale = _scale_probsparse_values(v)
        v_mean = v.mean(dim=2, keepdim=True).expand(
            B, self.num_heads, L_dec, self.head_dim
        )
        # Store the lazy fill in decoder layout so merging heads is a view.
        out = v_mean.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        out = out.transpose(1, 2)

        # Full attention for top-u queries only
        idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        q_top = q.gather(2, idx_exp)  # [B, H, n_top, hd]
        top_bias = None
        if deferred_mode is not None:
            top_bias = self._build_relative_bias(
                deferred_mode, L_dec, L_enc, q.device, q.dtype, query_rows=top_idx
            )
        elif bias is not None:
            top_bias = _select_bias_rows(bias, top_idx, L_enc)
        out_top = F.scaled_dot_product_attention(
            q_top, k, v, attn_mask=top_bias, scale=self.scale,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out.scatter_(2, idx_exp, out_top)
        if value_scale is not None:
            out = out * value_scale

        return self._merge(out, B, L_dec)

    # ---- CosFormer (cosine / ReLU feature) ---------------------------

    def _cosine(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        B: int,
        L_dec: int,
        L_enc: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # True cosine attention with learnable inverse-temperature. When a
        # position bias is present we fall back to the quadratic softmax form
        # (cannot add an arbitrary bias inside the linear-kernel denominator).
        q = self._reshape(q, B, L_dec)
        k = self._reshape(k, B, L_enc)
        v = self._reshape(v, B, L_enc)
        dtype = torch.promote_types(q.dtype, torch.float32)
        qn = _cosine_unit_vector(q)
        kn = _cosine_unit_vector(k)

        if bias is not None:
            scaled_q = qn * self.cos_log_scale.to(dtype).clamp_max(math.log(100.0)).exp()
            out = F.scaled_dot_product_attention(
                scaled_q.to(v.dtype), kn.to(v.dtype), v, attn_mask=bias,
                dropout_p=self.dropout_p if self.training else 0.0, scale=1.0,
            )
            return self._merge(out, B, L_dec)

        # Small positive features can underflow when multiplied in half precision.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_f = F.relu(qn) + 1e-6
            k_f = F.relu(kn) + 1e-6
            out = self._kernel_average(q_f, k_f, v)
        out = out.to(v.dtype)
        if self.training and self.dropout_p > 0:
            out = F.dropout(out, p=self.dropout_p)
        return self._merge(out, B, L_dec)

    # ---- Sliding-window local cross-attention ------------------------

    def _local(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        B: int,
        L_dec: int,
        L_enc: int,
        bias: torch.Tensor | None = None,
        *, deferred_mode: str | None = None,
    ) -> torch.Tensor:
        half = max(4, int(L_enc * self.LOCAL_WINDOW_RATIO)) // 2
        if L_dec == 0 or half >= L_enc - 1:
            # Every decoder window covers the entire encoder. A single SDPA
            # call also lets the unmasked case use the fused CUDA kernel.
            if bias is None and deferred_mode is not None:
                bias = self._build_relative_bias(deferred_mode, L_dec, L_enc, q.device, q.dtype)
            return self._sdp(q, k, v, B, L_dec, L_enc, bias)
        if bias is not None:
            bias = bias.expand(*bias.shape[:-2], L_dec, L_enc)

        # Only score encoder positions reachable by this block of queries.
        blocks = []
        for start in range(0, L_dec, 64):
            end = min(start + 64, L_dec)
            left = max(0, start * L_enc // L_dec - half)
            right = min(L_enc, (end - 1) * L_enc // L_dec + half + 1)
            centers = torch.arange(start, end, device=q.device) * L_enc // L_dec
            keys = torch.arange(left, right, device=q.device)
            mask = (centers[:, None] - keys).abs() <= half
            local_bias = None
            if bias is not None:
                local_bias = bias[..., start:end, left:right]
            elif deferred_mode is not None:
                local_bias = self._build_relative_bias(
                    deferred_mode, end - start, right - left, q.device, q.dtype,
                    lag_offset=left - start,
                )
            if local_bias is not None:
                mask = (local_bias & mask if local_bias.dtype == torch.bool
                        else local_bias.masked_fill(~mask, -torch.inf))
            blocks.append(self._sdp(q[:, start:end], k[:, left:right], v[:, left:right],
                                    B, end - start, right - left, mask))
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=1)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _attn_mix_weights(self, tau: float | None = None, hard: bool | None = None) -> torch.Tensor:
        """Soft weights over MODES; honours ``variant_gdas``.

        ``tau`` defaults to ``self.temperature``; pass an explicit value to
        override.
        """
        eff_tau = max(
            float(tau if tau is not None else self.temperature),
            1e-3,
        )
        return architecture_weights(
            self.attn_alphas, eff_tau, sample=self.training, hard=self.variant_gdas if hard is None else hard,
        )

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_output: torch.Tensor | None = None,
        encoder_context: torch.Tensor | None = None,
        temperature: float | None = None,
        variant_gdas: bool | None = None,
    ) -> torch.Tensor:
        source = encoder_output if encoder_output is not None else encoder_context
        if source is None or (not self.searchable and self.attention_type == "none"):
            return decoder_hidden
        if source.dim() == 2:
            source = source.unsqueeze(1)

        B, L_dec, _ = decoder_hidden.shape
        L_enc = source.size(1)

        # Resolve effective temperature / single-path: explicit call arg wins
        # over module state (set via set_temperature / set_variant_gdas).
        eff_tau = (
            max(float(temperature), 1e-3)
            if temperature is not None
            else max(float(self.temperature), 1e-3)
        )
        eff_single = (
            bool(variant_gdas) if variant_gdas is not None else bool(self.variant_gdas)
        )

        position_mode = self.position_mode
        pos_scalar = None
        hard_position = not self.training and eff_single
        if self.position_searchable and hard_position and not torch.is_grad_enabled():
            position_mode = self.resolve_position_mode()
        elif self.position_searchable:
            pos_weights = self._position_mix_weights(eff_tau, eff_single)
            scores = pos_weights if self.training else self.position_alphas
            pos_idx = int(scores.detach().argmax().item())
            position_mode = self.POSITION_MODES[pos_idx]
            pos_scalar = pos_weights[pos_idx]
            if hard_position:
                pos_scalar = 1 + (pos_scalar - pos_scalar.detach())

        if (
            L_enc == 1 and (not self.training or self.dropout_p == 0) and not torch.is_grad_enabled()
            and not self.searchable and self.attention_type in ("sdp", "local", "probsparse")
            and source.shape == (B, 1, self.d_model) and decoder_hidden.size(-1) == self.d_model
        ):
            # A singleton softmax and the ProbSparse mean both return the sole value.
            value = self.v_proj(source)
            if pos_scalar is not None:
                value = pos_scalar * value
            return self.norm(decoder_hidden + self.out_proj(value))

        _kernels = {
            "sdp": self._sdp,
            "linear": self._linear,
            "probsparse": self._probsparse,
            "cosine": self._cosine,
            "local": self._local,
        }

        positioned_inputs = None

        def _apply(mode: str) -> torch.Tensor:
            nonlocal positioned_inputs
            if mode == "none":
                return decoder_hidden
            defer_bias = (
                mode in ("probsparse", "local") and position_mode in ("alibi", "seasonal")
                and (not self.searchable or (self.training and eff_single))
            )
            if positioned_inputs is None:
                q = self.q_proj(decoder_hidden)
                k = self.k_proj(source)
                v = self.v_proj(source)
                q_pos, k_pos, bias = self._apply_position_mode(
                    self._reshape(q, B, L_dec), self._reshape(k, B, L_enc),
                    position_mode, L_dec, L_enc, defer_bias=defer_bias,
                )
                positioned_inputs = (
                    self._merge(q_pos, B, L_dec), self._merge(k_pos, B, L_enc), v, bias
                )
            q_pos, k_pos, v, bias = positioned_inputs
            if defer_bias:
                raw = _kernels[mode](q_pos, k_pos, v, B, L_dec, L_enc, deferred_mode=position_mode)
            else:
                raw = _kernels[mode](q_pos, k_pos, v, B, L_dec, L_enc, bias)
            if pos_scalar is not None:
                raw = pos_scalar * raw
            return self.norm(decoder_hidden + self.out_proj(raw))

        if not self.searchable:
            return _apply(self.attention_type)

        weights = self._attn_mix_weights(eff_tau, eff_single)
        if self.training and eff_single:
            # Single path (GDAS-style): only the argmax kernel runs, cutting
            # peak memory and FLOPs ~6x across all MODES. Gradient reaches the
            # alphas via the weights[idx] multiplier (straight-through).
            idx = int(weights.argmax().item())
            return weights[idx] * _apply(self.MODES[idx])

        return sum(weights[i] * _apply(self.MODES[i]) for i in range(len(self.MODES)))


class LearnedPoolingBridge(nn.Module):
    """Compress encoder sequences into a fixed-size decoder memory."""

    def __init__(
        self, dim: int, num_queries: int = 8, num_heads: int = 4, dropout: float = 0.0
    ):
        super().__init__()
        self.dim = dim
        self.num_queries = max(1, int(num_queries))
        self.num_heads = min(max(1, int(num_heads)), dim)
        while dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1

        self.queries = nn.Parameter(torch.randn(1, self.num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
            bias=False,
        )
        self.norm = RMSNorm(dim)

    def forward(self, encoder_output: torch.Tensor) -> torch.Tensor:
        if encoder_output is None:
            raise ValueError(
                "encoder_output must not be None for LearnedPoolingBridge."
            )
        if encoder_output.dim() == 2:
            encoder_output = encoder_output.unsqueeze(1)
        batch_size = encoder_output.size(0)
        source_length = encoder_output.size(1)
        head_dim = self.dim // self.num_heads
        # Learned queries are shared across examples. Project them once.
        weights = self.attn.in_proj_weight
        if source_length == 1 and (not self.attn.training or self.attn.dropout == 0):
            # Every query assigns unit weight to the sole encoder value.
            value = F.linear(encoder_output, weights[2 * self.dim:])
            if torch.is_grad_enabled():
                # Keep the learned queries in the graph with their exact zero
                # gradient. Expand before projection to preserve its backward
                # accumulation in mixed precision.
                value = value + self.queries[:, :0].sum().to(value.dtype)
                value = value.expand(-1, self.num_queries, -1)
                return self.norm(self.attn.out_proj(value))
            memory = self.norm(self.attn.out_proj(value))
            return memory.expand(-1, self.num_queries, -1).contiguous()
        query = F.linear(self.queries, weights[:self.dim])
        query = query.reshape(1, self.num_queries, self.num_heads, head_dim).transpose(1, 2)
        kv = F.linear(encoder_output, weights[self.dim:])
        key, value = kv.reshape(batch_size, source_length, 2, self.num_heads, head_dim).unbind(2)
        pooled = F.scaled_dot_product_attention(
            query.expand(batch_size, -1, -1, -1), key.transpose(1, 2), value.transpose(1, 2),
            dropout_p=self.attn.dropout if self.attn.training else 0.0,
        )
        memory = self.attn.out_proj(pooled.transpose(1, 2).reshape(batch_size, self.num_queries, self.dim))
        return self.norm(memory)
