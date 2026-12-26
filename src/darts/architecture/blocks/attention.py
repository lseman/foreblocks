"""Multi-head self-attention with a searchable backend (SDP/linear/ProbSparse/...)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.ops.attention.chunked_causal_linear_attention import (
    chunked_causal_linear_attn,
)

from ...utils.tensors import architecture_weights
from ..common.attention_math import (
    _add_sinusoidal_positions,
    _alibi_relative_bias,
    _biased_kernel_weights,
    _causal_mask,
    _cosine_unit_vector,
    _expand_lag_table,
    _make_alibi_slopes,
    _probsparse_top_queries,
    _scale_probsparse_values,
    _seasonal_lag_bias,
    _seasonal_relative_bias,
    _select_bias_rows,
)
from .positional import RotaryPositionalEncoding

__all__ = [
    "SelfAttention",
]


from .positional import PositionRouting


class SelfAttention(PositionRouting):
    """Self-attention block with selectable attention kernels.

    Modes: ``sdp``, ``linear``, ``probsparse``, ``cosine``, ``local``.
    Linear attention uses prefix sufficient statistics in causal mode;
    ProbSparse uses causal query sampling and prefix context.
    """

    MODES: tuple[str, ...] = ("sdp", "linear", "probsparse", "cosine", "local")
    CAUSAL_MODES: tuple[str, ...] = MODES
    POSITION_MODES: tuple[str, ...] = (
        "rope",
        "alibi",
        "none",
        "seasonal",
        "sinusoidal",
        "learned",
        "relative",
    )
    LOCAL_WINDOW_RATIO: float = 0.25
    PROBSPARSE_C: int = 5

    def __init__(
        self,
        dim,
        heads=4,
        dropout=0.0,
        causal=False,
        attention_type: str = "sdp",
        position_mode: str = "rope",
        rope_base: float = 500000.0,
        rope_max_seq_len: int = 1024,
        temperature: float = 1.0,
        variant_gdas: bool = False,
    ):
        super().__init__()
        self.MODES = self.CAUSAL_MODES if causal else self.MODES
        resolved_attention_type = str(attention_type).lower()
        resolved_position_mode = str(position_mode).lower()
        if resolved_attention_type not in (*self.MODES, "auto"):
            raise ValueError(
                f"attention_type must be one of {(*self.MODES, 'auto')}, "
                f"got {resolved_attention_type!r}"
            )
        if resolved_position_mode not in (*self.POSITION_MODES, "auto"):
            raise ValueError(
                f"position_mode must be one of {(*self.POSITION_MODES, 'auto')}, "
                f"got {resolved_position_mode!r}"
            )
        if dim <= 0 or heads <= 0 or dim % heads:
            raise ValueError(
                f"dim {dim} and heads {heads} must be positive, with dim divisible by heads"
            )
        self.heads = heads
        self.dim = dim
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.causal = causal
        self.attention_type = resolved_attention_type
        self.searchable = resolved_attention_type == "auto"
        self.position_mode = resolved_position_mode
        self.position_searchable = resolved_position_mode == "auto"
        self.temperature = max(float(temperature), 1e-3)
        self.variant_gdas = bool(variant_gdas)

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self._probsparse_samples: tuple[int, torch.Tensor] | None = None
        self.dropout_p = dropout

        if self.searchable:
            self.register_parameter(
                "attn_alphas", nn.Parameter(0.01 * torch.randn(len(self.MODES)))
            )
        if self.position_searchable:
            self.register_parameter(
                "position_alphas",
                nn.Parameter(0.01 * torch.randn(len(self.POSITION_MODES))),
            )

        self.rotary_emb = RotaryPositionalEncoding(
            self.head_dim,
            max_seq_len=rope_max_seq_len,
            base=rope_base,
        )
        self.register_buffer(
            "alibi_slopes",
            _make_alibi_slopes(self.heads),
            persistent=False,
        )
        self.positional_scale = nn.Parameter(torch.tensor(1.0))
        # Learnable cosine inverse-temperature: for unit-norm Q/K, scores live
        # in [-1,1]; without rescaling the softmax is near-uniform. Init at
        # log(head_dim ** 0.5) so exp(.) matches the SDP scale at start.
        self.cos_log_scale = nn.Parameter(torch.tensor(math.log(self.head_dim**0.5)))

        # --- New position-encoding parameters (sinusoidal, learned, relative) ---
        # Learnable per-position embeddings (max_seq_len): for "learned" mode.
        self.learned_pos = nn.Parameter(
            torch.randn(rope_max_seq_len, self.head_dim) * 0.02
        )
        # Learnable relative-position bias table: (2*T-1) x heads
        # Scalar bias per relative displacement per head, added to scores.
        self.relative_pos_bias = nn.Parameter(
            torch.zeros(2 * rope_max_seq_len - 1, self.heads)
        )
        # ProbSparse sampling is seeded afresh per forward, so evaluating a
        # searched and fixed model uses the same sampled keys.

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Searches created while causal linear/ProbSparse were disabled have
        # three logits. Preserve those learned choices on load.
        key = prefix + "attn_alphas"
        saved = state_dict.get(key)
        if (
            self.causal
            and self.searchable
            and isinstance(saved, torch.Tensor)
            and saved.shape == (3,)
            and self.attn_alphas.shape == (5,)
        ):
            expanded = saved.new_full((5,), -30.0)
            expanded[[0, 3, 4]] = saved
            state_dict[key] = expanded
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _apply_learned_pos(
        self, q: torch.Tensor, k: torch.Tensor, query_len: int, key_len: int
    ) -> tuple:
        """Use the last learned embedding for positions beyond the table."""
        length = max(query_len, key_len)
        positions = self.learned_pos[:length].to(dtype=q.dtype)
        if length > positions.size(0):
            tail = positions[-1:].expand(length - positions.size(0), -1)
            positions = torch.cat((positions, tail), dim=0)
        return q + positions[:query_len], k + positions[:key_len], None

    def _relative_bias_indices(self, displacement: torch.Tensor) -> torch.Tensor:
        center = self.relative_pos_bias.size(0) // 2
        return (displacement + center).clamp(0, 2 * center)

    def _apply_relative_pos(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        query_len: int,
        key_len: int,
        device,
        dtype,
    ) -> tuple:
        """DeiT-style relative position bias (Touvron et al. 2021).

        Returns (q, k, bias) where bias has shape [1, heads, Q, K]
        for direct addition to attention scores.
        """
        bias = self._build_relative_bias("relative", query_len, key_len, device, dtype)
        return q, k, bias

    def _build_relative_bias(
        self,
        position_mode: str,
        query_len: int,
        key_len: int,
        device,
        dtype,
        query_rows=None,
        *,
        lag_offset=0,
    ) -> torch.Tensor | None:
        if position_mode == "relative":
            if query_len == 0 or key_len == 0:
                shape = (
                    (1, self.heads, query_len)
                    if query_rows is None
                    else query_rows.shape
                )
                return self.relative_pos_bias[:0].reshape(*shape, key_len).to(dtype)
            lags = torch.arange(
                1 - query_len + lag_offset, key_len + lag_offset, device=device
            )
            table = self.relative_pos_bias[self._relative_bias_indices(lags)].T
            return _expand_lag_table(table, key_len, query_rows).to(dtype)
        if position_mode == "alibi":
            return _alibi_relative_bias(
                self.alibi_slopes,
                query_len,
                key_len,
                device=device,
                dtype=dtype,
                query_rows=query_rows,
                lag_offset=lag_offset,
            )
        if position_mode == "seasonal":
            return _seasonal_relative_bias(
                query_len,
                key_len,
                self.heads,
                device=device,
                dtype=dtype,
                query_rows=query_rows,
                lag_offset=lag_offset,
            )
        return None

    def _apply_position_mode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_mode: str,
        *,
        materialize_bias: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        query_len = q.size(-2)
        key_len = k.size(-2)
        if position_mode == "rope":
            q, k = self.rotary_emb.apply_pair(q, k)
            return q, k, None
        if position_mode == "sinusoidal":
            q, k = _add_sinusoidal_positions(q, k, self.positional_scale)
            return q, k, None
        if position_mode == "learned":
            q, k, _ = self._apply_learned_pos(q, k, query_len, key_len)
            return q, k, None
        if position_mode == "relative":
            if not materialize_bias:
                return q, k, None
            return self._apply_relative_pos(q, k, query_len, key_len, q.device, q.dtype)
        if position_mode == "none":
            return q, k, None
        if position_mode == "seasonal":
            q, k = _add_sinusoidal_positions(q, k, self.positional_scale)
            bias = (
                self._build_relative_bias(
                    position_mode, query_len, key_len, q.device, q.dtype
                )
                if materialize_bias
                else None
            )
            return q, k, bias
        bias = (
            self._build_relative_bias(
                position_mode, query_len, key_len, q.device, q.dtype
            )
            if materialize_bias
            else None
        )
        return q, k, bias

    def _linear_lag_weights(
        self,
        position_mode: str,
        length: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Positive per-head lag weights for Toeplitz position biases."""
        lags = torch.arange(1 - length, length, device=device)
        if position_mode == "relative":
            bias = self.relative_pos_bias[self._relative_bias_indices(-lags)].transpose(
                0, 1
            )
            bias = bias.to(dtype=dtype)
        elif position_mode == "alibi":
            slopes = self.alibi_slopes.to(device=device, dtype=dtype)
            bias = -slopes[:, None] * lags.abs().to(dtype)[None, :]
        elif position_mode == "seasonal":
            bias = _seasonal_lag_bias(self.heads, lags, dtype)
        else:
            raise ValueError(f"No lag bias for position mode {position_mode!r}")
        if self.causal:
            bias = bias.masked_fill(lags[None, :] < 0, float("-inf"))
        return (bias - bias.amax(dim=-1, keepdim=True)).exp()

    def _lag_convolution(
        self, signal: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Sum a Toeplitz lag kernel over time with FFT convolution."""
        length = signal.size(2)
        if self.causal:
            # At each level only the left half of a block contributes to its
            # right half. A full-sequence FFT mixes future values into past
            # outputs through roundoff even when future lag weights are zero.
            batch, heads = signal.shape[:2]
            flat = signal.flatten(3)
            padded = 1 << (length - 1).bit_length()
            x = flat if padded == length else F.pad(flat, (0, 0, 0, padded - length))
            causal_weights = F.pad(weights[:, length - 1 :], (0, padded - length))
            result = x * causal_weights[:, :1].reshape(1, heads, 1, 1)
            half = 1
            while half < padded:
                blocks = x.reshape(batch, heads, -1, 2 * half, flat.size(-1))
                left = blocks[:, :, :, :half]
                if half <= 16:
                    pos = torch.arange(half, device=x.device)
                    kernel = causal_weights[:, half + pos[:, None] - pos[None, :]]
                    cross = kernel[None, :, None] @ left
                else:
                    spectrum = torch.fft.rfft(left, n=2 * half, dim=3)
                    kernel = torch.fft.rfft(causal_weights[:, : 2 * half], dim=1)
                    convolved = torch.fft.irfft(
                        spectrum * kernel[None, :, None, :, None], n=2 * half, dim=3
                    )
                    cross = convolved[:, :, :, half:]
                right = result.reshape_as(blocks)[:, :, :, half:]
                right.add_(cross)
                half *= 2
            return result[:, :, :length].reshape_as(signal)
        fft_size = 1 << (3 * length - 3).bit_length()
        signal_fft = torch.fft.rfft(signal, n=fft_size, dim=2)
        weight_fft = torch.fft.rfft(weights, n=fft_size, dim=1)
        weight_fft = weight_fft.reshape(
            1,
            weights.size(0),
            weight_fft.size(1),
            *([1] * (signal.dim() - 3)),
        )
        result = torch.fft.irfft(signal_fft * weight_fft, n=fft_size, dim=2)
        return result[:, :, length - 1 : 2 * length - 1]

    def _sdp_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        T: int,
        *,
        scale: float | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0
        if position_bias is None:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=self.causal,
                scale=self.scale if scale is None else scale,
            )
        attn_mask = position_bias
        if self.causal:
            mask = _causal_mask(T, q.device)
            fill = False if position_bias.dtype == torch.bool else float("-inf")
            attn_mask = position_bias.masked_fill(mask.reshape(1, 1, T, T), fill)
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
            scale=self.scale if scale is None else scale,
        )

    @staticmethod
    def _causal_relative_linear(q, k, v, lag_bias, prefix_peak):
        """Normalize extreme learned biases within each query's visible prefix."""
        length = q.size(2)
        positions = torch.arange(length, device=q.device)
        # A zero attention weight cannot suppress a nonfinite value in matmul.
        # Slice individual prefixes when keys or values contain such entries.
        valid = torch.isfinite(k).all(-1) & torch.isfinite(v).all(-1)
        has_invalid = not valid.all()
        safe_k = k.masked_fill(~valid.unsqueeze(-1), 0) if has_invalid else k
        safe_v = v.masked_fill(~valid.unsqueeze(-1), 0) if has_invalid else v
        block_size = 64
        outputs = []
        for start in range(0, length, block_size):
            end = min(start + block_size, length)
            lags = positions[start:end, None] - positions[None, :end]
            bias = lag_bias[:, lags.clamp_min(0)].masked_fill(lags < 0, -torch.inf)
            weights = (bias - prefix_peak[:, start:end, None]).exp()
            scores = q[:, :, start:end] @ safe_k[:, :, :end].transpose(-2, -1)
            scores = (scores * weights).masked_fill(lags < 0, 0)
            denom = scores.sum(-1, keepdim=True).clamp_min(1e-6)
            outputs.append((scores / denom) @ safe_v[:, :, :end])
        output = torch.cat(outputs, dim=2)
        if has_invalid:
            # Preserve IEEE propagation for rows that actually see a nonfinite
            # token, while clean prefixes use the identical batched reduction.
            contaminated = (~valid).cumsum(dim=2) > 0
            first = int((~valid).any(dim=(0, 1)).nonzero()[0, 0])
            tails = []
            for t in range(first, length):
                weights = (
                    lag_bias[:, : t + 1].flip((-1,)) - prefix_peak[:, t : t + 1]
                ).exp()
                scores = q[:, :, t : t + 1] @ k[:, :, : t + 1].transpose(-2, -1)
                scores = scores * weights[:, None, :]
                tails.append(
                    (scores / scores.sum(-1, keepdim=True).clamp_min(1e-6))
                    @ v[:, :, : t + 1]
                )
            tail = torch.where(
                contaminated[:, :, first:, None],
                torch.cat(tails, 2),
                output[:, :, first:],
            )
            output = torch.cat((output[:, :, :first], tail), dim=2)
        return output

    def _linear_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        T: int,
        position_mode: str | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0
        accum_dtype = (
            torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
        )
        # Autocast would otherwise downcast the FP32 matmul and einsum reductions.
        with torch.autocast(device_type=q.device.type, enabled=False):
            q_feat = F.elu(q.to(accum_dtype) * self.scale) + 1.0
            k_feat = F.elu(k.to(accum_dtype)) + 1.0
            values = v.to(accum_dtype)
            if position_mode in {"alibi", "seasonal", "relative"}:
                if not q.numel():
                    output = q_feat + k_feat + values
                    if position_mode == "relative":
                        output = output + self.relative_pos_bias[:0].sum()
                    return output.to(v.dtype)
                floor = 1e-6
                if self.causal and position_mode == "relative":
                    lags = torch.arange(T, device=q.device)
                    bias = self.relative_pos_bias[
                        self._relative_bias_indices(-lags)
                    ].T.to(accum_dtype)
                    prefix_peak = bias.cummax(dim=-1).values
                    shift = prefix_peak - prefix_peak[:, -1:]
                    # A large shift can underflow even before division. Use
                    # locally normalized rows for this exceptional parameter range.
                    if (shift[:, 0] < -16).any():
                        output = self._causal_relative_linear(
                            q_feat, k_feat, values, bias, prefix_peak
                        ).to(v.dtype)
                        return F.dropout(output, p=dropout_p) if dropout_p else output
                    floor = 1e-6 * shift.exp()
                lag_weights = self._linear_lag_weights(
                    position_mode, T, accum_dtype, q.device
                )
                key_sum = self._lag_convolution(k_feat, lag_weights)
                kv_sum = self._lag_convolution(
                    k_feat.unsqueeze(-1) * values.unsqueeze(-2), lag_weights
                )
                denom = (q_feat * key_sum).sum(dim=-1).clamp_min(floor)
                output = (q_feat.unsqueeze(-1) * kv_sum).sum(dim=-2)
                output = (output / denom.unsqueeze(-1)).to(v.dtype)
                return F.dropout(output, p=dropout_p) if dropout_p else output
            if position_bias is not None:
                # Public kernel callers can still supply an arbitrary pairwise
                # bias, which has no lag representation and requires pairwise work.
                scores = torch.matmul(q_feat, k_feat.transpose(-2, -1))
                causal_mask = _causal_mask(T, q.device) if self.causal else None
                weights = _biased_kernel_weights(scores, position_bias, causal_mask)
                if dropout_p:
                    weights = F.dropout(weights, p=dropout_p)
                return torch.matmul(weights, values).to(v.dtype)
            if self.causal:
                # Backward retains each triangular block. Inference releases it
                # immediately, so wider blocks can amortize kernel launches.
                chunk_size = min(128, self.head_dim) if torch.is_grad_enabled() else 128
                output = chunked_causal_linear_attn(
                    q_feat,
                    k_feat,
                    values,
                    chunk_size=chunk_size,
                    clamp_denominator=True,
                )
            else:
                kv = torch.einsum("bhtd,bhtv->bhdv", k_feat, values)
                key_sum = k_feat.sum(dim=2)
                denom = torch.einsum("bhtd,bhd->bht", q_feat, key_sum).clamp_min(1e-6)
                output = torch.einsum("bhtd,bhdv->bhtv", q_feat, kv) / denom.unsqueeze(
                    -1
                )
            output = output.to(v.dtype)
            return F.dropout(output, p=dropout_p) if dropout_p else output

    def _cosine_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        T: int,
    ) -> torch.Tensor:
        # True cosine attention: unit-norm Q/K, learnable inverse-temperature
        # (a la Swin-V2 / CosFormer). Without this rescaling, softmax on
        # cosine scores in [-1,1] is nearly uniform.
        dtype = torch.promote_types(q.dtype, torch.float32)
        qn = _cosine_unit_vector(q)
        kn = _cosine_unit_vector(k)
        scaled_q = qn * self.cos_log_scale.to(dtype).clamp_max(math.log(100.0)).exp()
        return self._sdp_kernel(
            scaled_q.to(q.dtype), kn.to(k.dtype), v, position_bias, T, scale=1.0
        )

    def _local_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        T: int,
        position_mode: str | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0
        pos = torch.arange(T, device=q.device)
        if self.causal:
            # Each query uses the same lookback it would have at the end of its prefix.
            window = ((pos + 1) * self.LOCAL_WINDOW_RATIO).long().clamp_min(4)
            lo, hi = pos - window // 2, pos
        else:
            window = max(4, int(T * self.LOCAL_WINDOW_RATIO))
            lo, hi = pos - window // 2, pos + window // 2
        if T == 0:
            if position_bias is None and position_mode in (
                "relative",
                "seasonal",
                "alibi",
            ):
                position_bias = self._build_relative_bias(
                    position_mode, T, T, q.device, q.dtype
                )
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=position_bias, dropout_p=dropout_p, scale=self.scale
            )
        if position_bias is not None:
            position_bias = position_bias.expand(*position_bias.shape[:-2], T, T)

        blocks = []
        for start in range(0, T, 64):
            end = min(start + 64, T)
            # The largest lookback in this block bounds every query's key range.
            extent = end if self.causal else T
            radius = max(4, int(extent * self.LOCAL_WINDOW_RATIO)) // 2
            left = max(0, start - radius)
            right = end if self.causal else min(T, end + radius)
            keys = pos[left:right]
            allowed = (keys >= lo[start:end, None]) & (keys <= hi[start:end, None])
            mask = allowed
            if position_bias is not None:
                bias = position_bias[..., start:end, left:right]
                mask = (
                    bias & allowed
                    if bias.dtype == torch.bool
                    else bias.masked_fill(~allowed, -torch.inf)
                )
            elif position_mode in ("relative", "alibi", "seasonal"):
                bias = self._build_relative_bias(
                    position_mode,
                    end - start,
                    right - left,
                    q.device,
                    q.dtype,
                    lag_offset=left - start,
                )
                mask = bias.masked_fill(~allowed, -torch.inf)
            blocks.append(
                F.scaled_dot_product_attention(
                    q[:, :, start:end],
                    k[:, :, left:right],
                    v[:, :, left:right],
                    attn_mask=mask,
                    dropout_p=dropout_p,
                    scale=self.scale,
                )
            )
        return blocks[0] if len(blocks) == 1 else torch.cat(blocks, dim=2)

    def _probsparse_value_reductions(self, q, k, v, position_bias, T, *, prefix=False):
        # Online softmax can accumulate unnormalized values up to T times
        # their magnitude. Widen only when float32 lacks that headroom.
        work_v = v
        if T > 1 and v.numel() and v.dtype in (torch.float32, torch.bfloat16):
            low, high = torch.aminmax(v.detach())
            if torch.maximum(-low, high) >= torch.finfo(torch.float32).max / T:
                work_v = v.double()
                q, k = q.double(), k.double()
                if position_bias is not None and position_bias.is_floating_point():
                    position_bias = position_bias.double()
        exact = self._sdp_kernel(q, k, work_v, position_bias, T).to(v.dtype)
        if not prefix:
            return exact, None
        counts = torch.arange(1, T + 1, device=v.device).view(1, 1, T, 1)
        dtype = torch.promote_types(work_v.dtype, torch.float32)
        means = (work_v.cumsum(dim=2, dtype=dtype) / counts).to(v.dtype)
        return exact, means

    def _probsparse_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        B: int,
        H: int,
        T: int,
        position_mode: str | None = None,
    ) -> torch.Tensor:
        dropout_p = self.dropout_p if self.training else 0.0
        n_top = min(T, max(1, int(self.PROBSPARSE_C * math.log(T + 1))))
        # Arbitrary key exclusions invalidate both sampled rankings and the lazy mean.
        if n_top == T or (
            position_bias is not None and position_bias.dtype == torch.bool
        ):
            if position_bias is None and position_mode in (
                "relative",
                "seasonal",
                "alibi",
            ):
                position_bias = self._build_relative_bias(
                    position_mode, T, T, q.device, q.dtype
                )
            exact, _ = self._probsparse_value_reductions(q, k, v, position_bias, T)
            return exact
        if self.causal:
            return self._causal_probsparse_kernel(q, k, v, position_bias, T)
        samples = self._probsparse_samples
        if (
            samples is None
            or samples[0] != T
            or samples[1].numel() != n_top
            or samples[1].device != q.device
        ):
            # Generate on CPU so the sampled keys agree across device types.
            permutation = torch.randperm(
                T, generator=torch.Generator().manual_seed(0xC0FFEE), device="cpu"
            )
            indices = permutation[:n_top].to(q.device, copy=True)
            samples = (T, indices)
            self._probsparse_samples = samples
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            k_sample = k[:, :, samples[1], :]
            top_idx = _probsparse_top_queries(q, k_sample, n_top)
        v, value_scale = _scale_probsparse_values(v)
        v_mean = v.mean(dim=2, keepdim=True).expand(B, H, T, self.head_dim)
        # Allocate in the output projection layout so merging heads is a view.
        out_sparse = v_mean.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        out_sparse = out_sparse.transpose(1, 2)
        idx_exp = top_idx.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        q_top = q.gather(2, idx_exp)
        top_bias = None
        if position_bias is not None:
            top_bias = _select_bias_rows(position_bias, top_idx, T)
        elif position_mode in ("relative", "seasonal", "alibi"):
            top_bias = self._build_relative_bias(
                position_mode, T, T, q.device, q.dtype, top_idx
            )
        out_top = F.scaled_dot_product_attention(
            q_top, k, v, attn_mask=top_bias, dropout_p=dropout_p, scale=self.scale
        )
        out_sparse.scatter_(2, idx_exp, out_top)
        if value_scale is not None:
            out_sparse = out_sparse * value_scale
        return out_sparse

    @staticmethod
    def _prefix_top_queries(scores, budgets, max_budget):
        """Rank each query within its own prefix, breaking ties by earlier position."""
        if scores.size(-1) == 0:
            return torch.empty_like(scores, dtype=torch.bool)
        leaders = None
        selected = []
        width = min(64, scores.size(-1))
        offsets = torch.arange(width, device=scores.device)
        earlier = offsets[:, None] > offsets[None, :]
        for start in range(0, scores.size(-1), 64):
            block = scores[..., start : start + 64]
            within_block = earlier[: block.size(-1), : block.size(-1)]
            current = block.unsqueeze(-1)
            ahead = ((block.unsqueeze(-2) >= current) & within_block).sum(
                -1, dtype=torch.int32
            )
            if leaders is not None:
                ahead += (leaders.unsqueeze(-2) >= current).sum(-1, dtype=torch.int32)
            selected.append(ahead < budgets[start : start + block.size(-1)])
            if start + block.size(-1) < scores.size(-1):
                # Later prefixes can have larger budgets than this block's.
                candidates = (
                    block if leaders is None else torch.cat((leaders, block), dim=-1)
                )
                leaders = candidates.topk(
                    min(max_budget, candidates.size(-1)), sorted=False
                ).values
        return selected[0] if len(selected) == 1 else torch.cat(selected, dim=-1)

    def _causal_probsparse_kernel(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        T: int,
    ) -> torch.Tensor:
        """Sparse exact queries over causal prefixes; lazy queries use prefix means.

        Each query samples only earlier keys and is selected using only earlier
        query sparsity scores. This makes outputs invariant to future tokens.
        """
        c = self.PROBSPARSE_C
        query_pos = torch.arange(T, device=q.device, dtype=torch.long)
        max_sample = min(T, max(1, int(c * math.log(T + 1))))
        sample_slots = torch.arange(max_sample, device=q.device, dtype=torch.long)
        sample_counts = torch.minimum(
            query_pos + 1,
            (c * torch.log(query_pos.to(torch.float64) + 2)).long().clamp_min(1),
        )
        rank_dtype = torch.promote_types(q.dtype, torch.float32)
        sparsity = q.new_empty(q.shape[:3], dtype=rank_dtype)
        bytes_per_query = (
            math.prod(q.shape[:2]) * q.size(-1) * max_sample * sparsity.element_size()
        )
        block_size = max(1, (8 << 20) // max(1, bytes_per_query))

        def rank_block(block):
            positions = query_pos[block, None]
            # Derive indices from absolute positions so extending the sequence
            # or changing the block size preserves every earlier sample.
            sample_idx = (
                (positions * 1013904223 + sample_slots * 2654435761) % (2**31)
            ) % (positions + 1)
            sampled_keys = k.detach()[:, :, sample_idx, :].to(rank_dtype)
            queries = q.detach()[:, :, block].to(rank_dtype)
            # Advanced indexing produced a private tensor, safe to reuse here.
            scores = sampled_keys.mul_(queries.unsqueeze(-2)).sum(dim=-1)
            valid = sample_slots < sample_counts[block, None]
            largest = scores.masked_fill(~valid, float("-inf")).amax(dim=-1)
            mean = (scores * valid).sum(dim=-1) / sample_counts[block]
            return largest - mean

        for start in range(0, T, block_size):
            block = slice(start, min(start + block_size, T))
            sparsity[:, :, block] = rank_block(block)

        active = self._prefix_top_queries(sparsity, sample_counts, max_sample)

        exact, prefix_mean = self._probsparse_value_reductions(
            q, k, v, position_bias, T, prefix=True
        )
        return torch.where(active.unsqueeze(-1), exact, prefix_mean)

    def _apply_kernel(
        self,
        mode: str,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        position_bias: torch.Tensor | None,
        B: int,
        H: int,
        T: int,
        position_mode: str | None = None,
    ) -> torch.Tensor:
        if mode == "sdp":
            return self._sdp_kernel(q, k, v, position_bias, T)
        if mode == "linear":
            return self._linear_kernel(
                q, k, v, position_bias, T, position_mode=position_mode
            )
        if mode == "cosine":
            return self._cosine_kernel(q, k, v, position_bias, T)
        if mode == "local":
            return self._local_kernel(q, k, v, position_bias, T, position_mode)
        if mode == "probsparse":
            return self._probsparse_kernel(
                q, k, v, position_bias, B, H, T, position_mode
            )
        raise ValueError(f"Unsupported attention mode: {mode!r}")

    def _attn_mix_weights(self, tau: float | None = None) -> torch.Tensor:
        """Soft weights over MODES; honours ``variant_gdas``.

        ``tau`` defaults to ``self.temperature``; pass an explicit value to
        override (matches ``AttentionBridge._attn_mix_weights`` signature).
        """
        eff_tau = max(
            float(tau if tau is not None else self.temperature),
            1e-3,
        )
        return architecture_weights(
            self.attn_alphas,
            eff_tau,
            sample=self.training,
            hard=self.variant_gdas,
        )

    def forward(self, x):
        B, T, D = x.shape
        H = self.heads

        qkv = self.to_qkv(x).reshape(B, T, 3, H, self.head_dim).permute(2, 0, 3, 1, 4)
        q_raw, k_raw, v = qkv.unbind(0)

        position_mode = self.position_mode
        pos_scalar = None
        hard_position = not self.training and self.variant_gdas
        if self.position_searchable and hard_position and not torch.is_grad_enabled():
            position_mode = self.resolve_position_mode()
        elif self.position_searchable:
            pos_weights = self._position_mix_weights()
            scores = pos_weights if self.training else self.position_alphas
            pos_idx = int(scores.detach().argmax().item())
            position_mode = self.POSITION_MODES[pos_idx]
            pos_scalar = pos_weights[pos_idx]
            if hard_position:
                pos_scalar = 1 + (pos_scalar - pos_scalar.detach())
        weights = self._attn_mix_weights() if self.searchable else None
        single_path = self.searchable and self.variant_gdas and self.training
        selected_idx = (
            int(torch.argmax(weights.detach()).item())
            if single_path and weights is not None
            else None
        )
        active_mode = (
            self.MODES[selected_idx]
            if selected_idx is not None
            else self.attention_type
            if not self.searchable
            else None
        )
        q, k, position_bias = self._apply_position_mode(
            q_raw,
            k_raw,
            position_mode,
            materialize_bias=active_mode not in ("linear", "local")
            and (active_mode != "probsparse" or self.causal),
        )

        if self.searchable:
            if single_path:
                # Single path: only the argmax kernel runs (~5x speedup). STE
                # gradient on alphas flows via the weights[idx] multiplier.
                idx = selected_idx
                out = weights[idx] * self._apply_kernel(
                    self.MODES[idx],
                    q,
                    k,
                    v,
                    position_bias,
                    B,
                    H,
                    T,
                    position_mode,
                )
            else:
                out = sum(
                    weights[i]
                    * self._apply_kernel(
                        self.MODES[i],
                        q,
                        k,
                        v,
                        position_bias,
                        B,
                        H,
                        T,
                        position_mode,
                    )
                    for i in range(len(self.MODES))
                )
        else:
            out = self._apply_kernel(
                self.attention_type,
                q,
                k,
                v,
                position_bias,
                B,
                H,
                T,
                position_mode,
            )

        if pos_scalar is not None:
            out = pos_scalar * out

        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)
