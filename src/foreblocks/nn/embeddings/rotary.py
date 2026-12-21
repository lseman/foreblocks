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
from functools import partial

import torch
from einops import rearrange, repeat
from torch import Tensor

try:
    from foreblocks.kernels.attention.rotary import (
        _TRITON_AVAILABLE,
        triton_apply_rope_bthd,
    )
except Exception:
    _TRITON_AVAILABLE = False
    triton_apply_rope_bthd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Basic rotary helpers
# ---------------------------------------------------------------------------


def rotate_half(x: Tensor, interleaved: bool = False) -> Tensor:
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    else:
        x1, x2 = x[..., ::2], x[..., 1::2]
        return rearrange(
            torch.stack((-x2, x1), dim=-1),
            "... d two -> ... (d two)",
            two=2,
        )


def apply_rotary_emb_torch(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
) -> Tensor:
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]

    cos_full = repeat(
        cos,
        "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
    )
    sin_full = repeat(
        sin,
        "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
    )

    x_rot = x[..., :ro_dim]
    rotated = x_rot * cos_full + rotate_half(x_rot, interleaved) * sin_full
    return torch.cat([rotated, x[..., ro_dim:]], dim=-1)


# ---------------------------------------------------------------------------
# Core rotary application used by custom autograd Functions
# ---------------------------------------------------------------------------


def apply_rotary(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: int | Tensor = 0,
    cu_seqlens: Tensor | None = None,
    max_seqlen: int | None = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
) -> Tensor:
    ro_dim = cos.shape[-1] * 2
    assert ro_dim <= x.shape[-1]

    if cu_seqlens is not None:
        return _apply_rotary_cu_seqlens(
            x,
            cos,
            sin,
            cu_seqlens,
            seqlen_offsets,
            ro_dim,
            interleaved,
            inplace,
            conjugate,
        )
    else:
        return _apply_rotary_batch(
            x,
            cos,
            sin,
            seqlen_offsets,
            max_seqlen,
            ro_dim,
            interleaved,
            inplace,
            conjugate,
        )


def _prepare_cos_sin_batch(
    cos: Tensor,
    sin: Tensor,
    batch: int,
    seqlen: int,
    ro_dim: int,
    seqlen_offsets: Tensor | None,
    max_seqlen: int | None,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor | None]:
    shared = cos.dim() == 2
    if shared:
        if max_seqlen is not None:
            cos, sin = cos[:max_seqlen], sin[:max_seqlen]
    elif cos.dim() != 3:
        raise ValueError("rotary tables must be shared or batched")
    if cos.shape != sin.shape or (not shared and cos.size(0) != batch) or cos.size(-1) * 2 != ro_dim:
        raise ValueError("rotary table shapes must match the batch and rotary dimension")
    if seqlen_offsets is None:
        return cos[..., :seqlen, :], sin[..., :seqlen, :], None

    indices = seqlen_offsets[:, None] + torch.arange(seqlen, device=device)
    length = cos.size(-2)
    valid = (indices >= 0) & (indices < length)
    if length == 0:
        shape = (batch, seqlen, ro_dim // 2)
        return cos.sum().expand(shape), sin.sum().expand(shape), valid
    indices = indices.clamp(0, length - 1)
    if shared:
        return cos[indices], sin[indices], valid
    indices = indices.unsqueeze(-1).expand(-1, -1, ro_dim // 2)
    return cos.gather(1, indices), sin.gather(1, indices), valid


def _apply_rotary_batch(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    seqlen_offsets: int | Tensor,
    max_seqlen: int | None,
    ro_dim: int,
    interleaved: bool,
    inplace: bool,
    conjugate: bool,
) -> Tensor:
    batch, seqlen, nheads, headdim = x.shape
    device = x.device

    if cos.ndim not in (2, 3) or sin.shape != cos.shape:
        raise ValueError("rotary tables must have matching shared or batched shapes")
    if cos.ndim == 3 and cos.size(0) != batch:
        raise ValueError("rotary table batch must match the input batch")
    if isinstance(seqlen_offsets, int):
        end = seqlen_offsets + seqlen
        if seqlen_offsets < 0 or end > cos.size(-2):
            raise ValueError("rotary position range exceeds the cached sequence")

    if cos.dim() == 2:
        if (
            x.is_cuda
            and _TRITON_AVAILABLE
            and triton_apply_rope_bthd is not None
            and cos.is_cuda
            and sin.is_cuda
            and x.dtype == cos.dtype
            and x.dtype == sin.dtype
            and not (torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad))
        ):
            try:
                return triton_apply_rope_bthd(
                    x,
                    cos,
                    sin,
                    seqlen_offset=seqlen_offsets,
                    interleaved=interleaved,
                    inplace=inplace,
                    conjugate=conjugate,
                )
            except Exception:
                pass

    # A shared scalar offset is a contiguous slice for either cache layout.
    if isinstance(seqlen_offsets, int) and seqlen_offsets != 0:
        cos = cos[..., seqlen_offsets:end, :]
        sin = sin[..., seqlen_offsets:end, :]
        seqlen_offsets = 0

    # Fast eager path for tables shared across the batch.
    if isinstance(seqlen_offsets, int) and seqlen_offsets == 0 and cos.dim() == 2:
        if conjugate:
            sin = -sin

        cos_ = cos[:seqlen].unsqueeze(0)  # (1, seqlen, d/2)
        sin_ = sin[:seqlen].unsqueeze(0)

        cos_full = repeat(
            cos_,
            "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
        )
        sin_full = repeat(
            sin_,
            "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
        )

        x_rot = x[..., :ro_dim]
        rotated = x_rot * cos_full + rotate_half(x_rot, interleaved) * sin_full

        if inplace:
            x[..., :ro_dim] = rotated
            return x
        if ro_dim == headdim:
            return rotated
        return torch.cat([rotated, x[..., ro_dim:]], dim=-1)

    # General path with offsets and/or 3D cos/sin
    if isinstance(seqlen_offsets, int):
        seqlen_offsets = None
    else:
        assert seqlen_offsets.dim() == 1 and seqlen_offsets.shape[0] == batch

    cos, sin, valid = _prepare_cos_sin_batch(
        cos,
        sin,
        batch,
        seqlen,
        ro_dim,
        seqlen_offsets,
        max_seqlen,
        device,
    )

    return _rotate_selected_rows(x, cos, sin, valid, ro_dim, interleaved, inplace, conjugate)


def _rotate_selected_rows(x, cos, sin, valid, ro_dim, interleaved, inplace, conjugate):
    if conjugate:
        sin = -sin

    cos_full = repeat(
        cos,
        "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
    )
    sin_full = repeat(
        sin,
        "... d -> ... 1 (2 d)" if not interleaved else "... d -> ... 1 (d 2)",
    )

    x_rot = x[..., :ro_dim]
    if valid is not None:
        valid = valid[..., None, None]
        # Excluded inputs and table entries must contribute no parameter gradients.
        source = torch.where(valid, x_rot, 0)
        cos_full = torch.where(valid, cos_full, 0)
        sin_full = torch.where(valid, sin_full, 0)
    else:
        source = x_rot
    rotated = source * cos_full + rotate_half(source, interleaved) * sin_full
    if valid is not None:
        rotated = torch.where(valid, rotated, x_rot)

    if inplace:
        x[..., :ro_dim] = rotated
        return x
    if ro_dim == x.size(-1):
        return rotated
    return torch.cat([rotated, x[..., ro_dim:]], dim=-1)


def _apply_rotary_cu_seqlens(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    cu_seqlens: Tensor,
    seqlen_offsets: int | Tensor,
    ro_dim: int,
    interleaved: bool,
    inplace: bool,
    conjugate: bool,
) -> Tensor:
    total_seqlen, nheads, headdim = x.shape
    assert cu_seqlens.dim() == 1 and cu_seqlens.dtype in (torch.int32, torch.int64)
    batch = cu_seqlens.shape[0] - 1
    device = x.device

    if not isinstance(seqlen_offsets, int):
        assert seqlen_offsets.dim() == 1 and seqlen_offsets.shape[0] == batch

    # Map packed token indices to rows without reading per-row lengths back
    # to the host. Repeated boundaries naturally skip empty sequences.
    boundaries = cu_seqlens.to(device=device)
    tokens = torch.arange(total_seqlen, device=device)
    batch_indices = torch.searchsorted(boundaries[1:], tokens, right=True)
    offsets = (
        seqlen_offsets
        if isinstance(seqlen_offsets, int)
        else seqlen_offsets.to(device=device)[batch_indices]
    )
    positions = tokens - boundaries[batch_indices] + offsets

    if cos.shape != sin.shape or cos.ndim not in (2, 3):
        raise ValueError("packed rotary tables must have matching shared or batched shapes")
    if cos.ndim == 3 and cos.size(0) != batch:
        raise ValueError("packed rotary table batch must match cu_seqlens")
    length = cos.size(-2)
    valid = None
    if not isinstance(seqlen_offsets, int):
        valid = (positions >= 0) & (positions < length)
        positions = positions.clamp(0, max(length - 1, 0))
    if length == 0 and valid is not None:
        shape = (total_seqlen, ro_dim // 2)
        cos, sin = cos.sum().expand(shape), sin.sum().expand(shape)
    elif cos.dim() == 2:
        cos, sin = cos[positions], sin[positions]
    else:
        cos, sin = cos[batch_indices, positions], sin[batch_indices, positions]
    return _rotate_selected_rows(x, cos, sin, valid, ro_dim, interleaved, inplace, conjugate)


# ---------------------------------------------------------------------------
# Autograd wrappers for rotary on x and qkv
# ---------------------------------------------------------------------------


class ApplyRotaryEmb(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleaved: bool = False,
        inplace: bool = False,
        seqlen_offsets: int | Tensor = 0,
        cu_seqlens: Tensor | None = None,
        max_seqlen: int | None = None,
    ):
        out = apply_rotary(
            x,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            interleaved=interleaved,
            inplace=inplace,
        )
        if isinstance(seqlen_offsets, int):
            ctx.save_for_backward(cos, sin, cu_seqlens)
            ctx.seqlen_offsets = seqlen_offsets
        else:
            ctx.save_for_backward(cos, sin, cu_seqlens, seqlen_offsets)
            ctx.seqlen_offsets = None
        ctx.interleaved = interleaved
        ctx.max_seqlen = max_seqlen
        return out if not inplace else x

    @staticmethod
    def backward(ctx, do: Tensor):
        seqlen_offsets = ctx.seqlen_offsets
        if seqlen_offsets is None:
            cos, sin, cu_seqlens, seqlen_offsets = ctx.saved_tensors
        else:
            cos, sin, cu_seqlens = ctx.saved_tensors

        dx = apply_rotary(
            do,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            cu_seqlens=cu_seqlens,
            max_seqlen=ctx.max_seqlen,
            interleaved=ctx.interleaved,
            inplace=False,
            conjugate=True,
        )
        return dx, None, None, None, None, None, None, None


def apply_rotary_emb(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    seqlen_offsets: int | Tensor = 0,
    cu_seqlens: Tensor | None = None,
    max_seqlen: int | None = None,
) -> Tensor:
    if torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad):
        # Autograd needs the original inputs to differentiate the rotation tables.
        result = apply_rotary(x.clone() if inplace else x, cos, sin, seqlen_offsets,
                              cu_seqlens, max_seqlen, interleaved)
        return x.copy_(result) if inplace else result
    return ApplyRotaryEmb.apply(
        x,
        cos,
        sin,
        interleaved,
        inplace,
        seqlen_offsets,
        cu_seqlens,
        max_seqlen,
    )


# For backward compatibility
apply_rotary_emb_func = apply_rotary_emb


def _apply_rotary_emb_qkv(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    cos_k: Tensor | None = None,
    sin_k: Tensor | None = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
    seqlen_offsets: int | Tensor = 0,
    num_heads_q: int | None = None,
) -> Tensor:
    apply_rotary_fn = partial(
        apply_rotary,
        interleaved=interleaved,
        inplace=inplace,
        conjugate=conjugate,
        seqlen_offsets=seqlen_offsets,
    )

    if cos_k is None and sin_k is None and qkv.is_contiguous():
        # Single-kernel path for contiguous qkv
        if qkv.dim() == 5:
            batch, seqlen, three, nheads, headdim = qkv.shape
            assert three == 3
            qk = qkv[:, :, :2].reshape(batch, seqlen, 2 * nheads, headdim)
            qk = apply_rotary_fn(qk, cos, sin)
        else:
            assert qkv.dim() == 4
            assert num_heads_q is not None
            num_heads_k = (qkv.shape[2] - num_heads_q) // 2
            assert qkv.shape[2] == num_heads_q + 2 * num_heads_k
            qk = qkv[:, :, : num_heads_q + num_heads_k]
            qk = apply_rotary_fn(qk, cos, sin)
        if not inplace:
            if qkv.dim() == 5:
                qkv = torch.cat(
                    [
                        rearrange(qk, "b s (t h) d -> b s t h d", t=2),
                        qkv[:, :, 2:],
                    ],
                    dim=2,
                )
            else:
                qkv = torch.cat(
                    [qk, qkv[:, :, num_heads_q + num_heads_k :]],
                    dim=2,
                )
    else:
        cos_k = cos if cos_k is None else cos_k
        sin_k = sin if sin_k is None else sin_k
        if qkv.dim() == 5:
            batch, seqlen, three, nheads, headdim = qkv.shape
            assert three == 3
            q, k = qkv[:, :, 0], qkv[:, :, 1]
        else:
            assert qkv.dim() == 4
            assert num_heads_q is not None
            num_heads_k = (qkv.shape[2] - num_heads_q) // 2
            assert qkv.shape[2] == num_heads_q + 2 * num_heads_k
            q = qkv[:, :, :num_heads_q]
            k = qkv[:, :, num_heads_q : num_heads_q + num_heads_k]

        q = apply_rotary_fn(q, cos, sin)
        k = apply_rotary_fn(k, cos_k, sin_k)

        if not inplace:
            if qkv.dim() == 5:
                qkv = torch.stack([q, k, qkv[:, :, 2]], dim=2)
            else:
                qkv = torch.cat(
                    [q, k, qkv[:, :, num_heads_q + num_heads_k :]],
                    dim=2,
                )
    return qkv


class ApplyRotaryEmbQKV_(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: Tensor,
        cos: Tensor,
        sin: Tensor,
        cos_k: Tensor | None = None,
        sin_k: Tensor | None = None,
        interleaved: bool = False,
        seqlen_offsets: int | Tensor = 0,
        num_heads_q: int | None = None,
    ):
        qkv = _apply_rotary_emb_qkv(
            qkv,
            cos,
            sin,
            cos_k,
            sin_k,
            interleaved=interleaved,
            inplace=True,
            seqlen_offsets=seqlen_offsets,
            num_heads_q=num_heads_q,
        )
        if isinstance(seqlen_offsets, int):
            ctx.save_for_backward(cos, sin, cos_k, sin_k)
            ctx.seqlen_offsets = seqlen_offsets
        else:
            ctx.save_for_backward(cos, sin, cos_k, sin_k, seqlen_offsets)
            ctx.seqlen_offsets = None
        ctx.interleaved = interleaved
        ctx.num_heads_q = num_heads_q
        return qkv

    @staticmethod
    def backward(ctx, dqkv: Tensor):
        seqlen_offsets = ctx.seqlen_offsets
        if seqlen_offsets is None:
            cos, sin, cos_k, sin_k, seqlen_offsets = ctx.saved_tensors
        else:
            cos, sin, cos_k, sin_k = ctx.saved_tensors

        dqkv = _apply_rotary_emb_qkv(
            dqkv,
            cos,
            sin,
            cos_k,
            sin_k,
            interleaved=ctx.interleaved,
            inplace=False,
            seqlen_offsets=seqlen_offsets,
            num_heads_q=ctx.num_heads_q,
            conjugate=True,
        )
        return dqkv, None, None, None, None, None, None, None


def apply_rotary_emb_qkv_(
    qkv: Tensor,
    cos: Tensor,
    sin: Tensor,
    cos_k: Tensor | None = None,
    sin_k: Tensor | None = None,
    interleaved: bool = False,
    seqlen_offsets: int | Tensor = 0,
    num_heads_q: int | None = None,
) -> Tensor:
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (cos, sin, cos_k, sin_k)):
        result = _apply_rotary_emb_qkv(qkv.clone(), cos, sin, cos_k, sin_k, interleaved,
                                       seqlen_offsets=seqlen_offsets, num_heads_q=num_heads_q)
        return qkv.copy_(result)
    return ApplyRotaryEmbQKV_.apply(
        qkv,
        cos,
        sin,
        cos_k,
        sin_k,
        interleaved,
        seqlen_offsets,
        num_heads_q,
    )


class ApplyRotaryEmbKV_(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        kv: Tensor,
        cos: Tensor,
        sin: Tensor,
        interleaved: bool = False,
        seqlen_offsets: int | Tensor = 0,
    ):
        batch, seqlen, two, nheads, headdim = kv.shape
        assert two == 2
        k = kv[:, :, 0]
        apply_rotary(
            k,
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            interleaved=interleaved,
            inplace=True,
        )
        if isinstance(seqlen_offsets, int):
            ctx.save_for_backward(cos, sin)
            ctx.seqlen_offsets = seqlen_offsets
        else:
            ctx.save_for_backward(cos, sin, seqlen_offsets)
            ctx.seqlen_offsets = None
        ctx.interleaved = interleaved
        return kv

    @staticmethod
    def backward(ctx, dkv: Tensor):
        seqlen_offsets = ctx.seqlen_offsets
        if seqlen_offsets is None:
            cos, sin, seqlen_offsets = ctx.saved_tensors
        else:
            cos, sin = ctx.saved_tensors
        dk = apply_rotary(
            dkv[:, :, 0],
            cos,
            sin,
            seqlen_offsets=seqlen_offsets,
            interleaved=ctx.interleaved,
            inplace=False,
            conjugate=True,
        )
        return torch.stack((dk, dkv[:, :, 1]), dim=2), None, None, None, None


def apply_rotary_emb_kv_(
    kv: Tensor,
    cos: Tensor,
    sin: Tensor,
    interleaved: bool = False,
    seqlen_offsets: int | Tensor = 0,
) -> Tensor:
    if torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad):
        key = kv[:, :, 0]
        result = apply_rotary(key.clone(), cos, sin, seqlen_offsets, interleaved=interleaved)
        key.copy_(result)
        return kv
    return ApplyRotaryEmbKV_.apply(kv, cos, sin, interleaved, seqlen_offsets)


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
        if scale_base is not None and (not math.isfinite(scale_base) or scale_base <= 0):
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
        if previous_dtype != self.inv_freq.dtype and self.inv_freq.dtype in (torch.float32, torch.float64):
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
        *, grow: bool = True, xpos_center: int | None = None,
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
                    self.scale.to(device) if self.scale.dtype == phase_dtype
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
                seqlen + (int(seqlen_offset.max().item()) if seqlen_offset.numel() else 0),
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
