"""foreblocks.nn.embeddings.rotary.

Rotary Position Embeddings (RoPE) with optimized Triton kernels.

Implements RoPE from Su et al. (2021) with batched and cu_seqlens support.
Provides RotaryEmbedding, apply_rotary_emb functions, and Triton-accelerated
variants. Optimized for sequence lengths up to 8192 with caching.

Core API:
- RotaryEmbedding: RoPE module with cache support
- apply_rotary_emb: apply rotary embeddings to tensors
- rotate_half: rotate tensor halves for RoPE computation


# Copyright (c) 2025, Tri Dao
# Optimized version with improved performance (batched + cu_seqlens support)

"""

import math

import torch
from torch import Tensor

from .rotary_autograd import (
    ApplyRotaryEmb as ApplyRotaryEmb,
    ApplyRotaryEmbKV_ as ApplyRotaryEmbKV_,
    ApplyRotaryEmbQKV_ as ApplyRotaryEmbQKV_,
    _apply_rotary_emb_qkv as _apply_rotary_emb_qkv,
    apply_rotary_emb as apply_rotary_emb,
    apply_rotary_emb_func as apply_rotary_emb_func,
    apply_rotary_emb_kv_ as apply_rotary_emb_kv_,
    apply_rotary_emb_qkv_ as apply_rotary_emb_qkv_,
)
from .rotary_ops import (
    _TRITON_AVAILABLE as _TRITON_AVAILABLE,
    _apply_rotary_batch as _apply_rotary_batch,
    _apply_rotary_cu_seqlens as _apply_rotary_cu_seqlens,
    _prepare_cos_sin_batch as _prepare_cos_sin_batch,
    _rotate_selected_rows as _rotate_selected_rows,
    apply_rotary as apply_rotary,
    apply_rotary_emb_torch as apply_rotary_emb_torch,
    rotate_half as rotate_half,
    triton_apply_rope_bthd as triton_apply_rope_bthd,
)

# ---------------------------------------------------------------------------
# RotaryEmbedding module with caching (RoPE / XPos)
# ---------------------------------------------------------------------------


class RotaryEmbedding(torch.nn.Module):
    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        interleaved: bool = False,
        scale_base: float | None = None,
        device=None,
        scaling_type: str = "none",  # "none" | "yarn" | "ntk" | "linear"
        scaling_factor: float = 1.0,  # context scaling factor for frequency rotation
        original_context_length: int = 4096,
    ):
        super().__init__()
        if dim < 0:
            raise ValueError("rotary dimension must be nonnegative")
        # Each frequency rotates two channels. Leave any unpaired channel intact.
        self.dim = dim - dim % 2
        self.base = float(base)
        self.scaling_type = str(scaling_type)
        self.scaling_factor = float(scaling_factor)

        if scaling_type not in {"none", "yarn", "ntk", "linear"}:
            raise ValueError(
                f"scaling_type must be 'none'|'yarn'|'ntk'|'linear', got {scaling_type}"
            )

        if not math.isfinite(self.scaling_factor) or self.scaling_factor <= 0:
            raise ValueError("scaling_factor must be finite and positive")
        if original_context_length <= 0:
            raise ValueError("original_context_length must be positive")
        self.original_context_length = original_context_length
        self.attention_scale = 1.0
        if scaling_type == "yarn" and self.scaling_factor > 1:
            self.attention_scale += 0.1 * math.log(self.scaling_factor)

        inv_freq = self._compute_inv_freq(device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.interleaved = interleaved
        if scale_base is not None and (
            not math.isfinite(scale_base) or scale_base <= 0
        ):
            raise ValueError("scale_base must be finite and positive")
        self.scale_base = scale_base
        scale = self._compute_xpos_scale(device) if scale_base is not None else None
        self.register_buffer("scale", scale, persistent=False)

        self._clear_cache()

    def _clear_cache(self) -> None:
        self._seq_len_cached = 0
        self._xpos_center = None
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None
        self._cos_k_cached: Tensor | None = None
        self._sin_k_cached: Tensor | None = None

    def _apply(self, fn, recurse=True):
        # Derived tables can be large. Rebuild them on demand after module moves.
        self._clear_cache()
        previous_dtype = self.inv_freq.dtype
        super()._apply(fn, recurse=recurse)
        if previous_dtype != self.inv_freq.dtype and self.inv_freq.dtype in (
            torch.float32,
            torch.float64,
        ):
            # Widening rounded constants cannot recover their original values.
            device = self.inv_freq.device
            self.inv_freq = self._compute_inv_freq(device, self.inv_freq.dtype)
            if self.scale is not None:
                self.scale = self._compute_xpos_scale(device, self.inv_freq.dtype)
        return self

    def _compute_xpos_scale(self, device, dtype=torch.float32) -> Tensor:
        indices = torch.arange(0, self.dim, 2, device=device, dtype=dtype)
        return (indices + 0.4 * self.dim) / (1.4 * self.dim)

    def _compute_inv_freq(self, device=None, dtype=torch.float32) -> Tensor:
        indices = torch.arange(0, self.dim, 2, device=device, dtype=dtype)
        inv_freq = 1.0 / (self.base ** (indices / self.dim))
        if self.scaling_type == "none" or self.scaling_factor == 1:
            return inv_freq
        if self.scaling_type == "ntk" and self.dim > 2:
            # Static NTK base change, expressed per frequency pair.
            return inv_freq / (self.scaling_factor ** (indices / (self.dim - 2)))
        interpolated = inv_freq / self.scaling_factor
        if self.scaling_type == "yarn":
            # YaRN equations 17–20, with one and 32 rotations as thresholds.
            rotations = inv_freq * (self.original_context_length / (2 * math.pi))
            blend = ((rotations - 1) / 31).clamp(0, 1)
            return torch.lerp(interpolated, inv_freq, blend)
        return interpolated

    def _update_cos_sin_cache(
        self,
        seqlen: int,
        device=None,
        dtype=None,
        *,
        grow: bool = True,
        xpos_center: int | None = None,
    ) -> None:
        center = seqlen // 2 if xpos_center is None else xpos_center
        if (
            self._cos_cached is not None
            and self._cos_cached.device == device
            and self._cos_cached.dtype == dtype
        ):
            same_center = self.scale is None or center == self._xpos_center
            if seqlen <= self._seq_len_cached and same_center:
                return
            # With a fixed decode center, reserving additional XPos rows
            # leaves all requested rotations independent of capacity.
            if grow and same_center and (self.scale is None or xpos_center is not None):
                seqlen = max(seqlen, 2 * self._seq_len_cached)

        # Cached tables must be usable by autograd after an inference pass.
        with torch.inference_mode(False):
            phase_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            t = torch.arange(seqlen, device=device, dtype=phase_dtype)

            if self.inv_freq.dtype != phase_dtype:
                inv_freq = self._compute_inv_freq(device=device, dtype=phase_dtype)
            else:
                inv_freq = self.inv_freq.to(device)

            freqs = torch.outer(t, inv_freq)  # (seqlen, dim/2)
            cos, sin = freqs.cos(), freqs.sin()
            if self.attention_scale != 1.0:
                cos = cos * self.attention_scale
                sin = sin * self.attention_scale

            if self.scale is None:
                self._cos_cached = cos.to(dtype)
                self._sin_cached = sin.to(dtype)
                self._cos_k_cached = None
                self._sin_k_cached = None
            else:
                power = (t - center) / self.scale_base
                base_scale = (
                    self.scale.to(device)
                    if self.scale.dtype == phase_dtype
                    else self._compute_xpos_scale(device, phase_dtype)
                )
                scale = base_scale ** power[:, None]

                self._cos_cached = (cos * scale).to(dtype)
                self._sin_cached = (sin * scale).to(dtype)
                self._cos_k_cached = (cos / scale).to(dtype)
                self._sin_k_cached = (sin / scale).to(dtype)
            self._xpos_center = center
            self._seq_len_cached = seqlen

    def forward(
        self,
        qkv: Tensor,
        kv: Tensor | None = None,
        seqlen_offset: int | Tensor = 0,
        max_seqlen: int | None = None,
        num_heads_q: int | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        seqlen = qkv.shape[1]
        if max_seqlen is not None:
            self._update_cos_sin_cache(
                max_seqlen,
                grow=False,
                device=qkv.device,
                dtype=qkv.dtype,
            )
        elif isinstance(seqlen_offset, int):
            self._update_cos_sin_cache(
                seqlen + seqlen_offset,
                device=qkv.device,
                dtype=qkv.dtype,
            )
        else:
            # tensor offsets
            self._update_cos_sin_cache(
                seqlen
                + (int(seqlen_offset.max().item()) if seqlen_offset.numel() else 0),
                device=qkv.device,
                dtype=qkv.dtype,
            )

        cos_qk = self._cos_cached
        sin_qk = self._sin_cached
        cos_k = self._cos_k_cached if self.scale is not None else None
        sin_k = self._sin_k_cached if self.scale is not None else None

        if kv is None:
            # qkv includes Q and K
            return apply_rotary_emb_qkv_(
                qkv,
                cos_qk,
                sin_qk,
                cos_k,
                sin_k,
                interleaved=self.interleaved,
                seqlen_offsets=seqlen_offset,
                num_heads_q=num_heads_q,
            )
        else:
            # q and kv given separately
            q = apply_rotary_emb_func(
                qkv,
                cos_qk,
                sin_qk,
                interleaved=self.interleaved,
                inplace=True,
                seqlen_offsets=seqlen_offset,
            )
            kv = apply_rotary_emb_kv_(
                kv,
                cos_qk if self.scale is None else cos_k,
                sin_qk if self.scale is None else sin_k,
                interleaved=self.interleaved,
                seqlen_offsets=seqlen_offset,
            )
            return q, kv
