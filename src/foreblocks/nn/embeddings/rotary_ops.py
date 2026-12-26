"""Apply rotary tables to batched and packed tensors, with optional Triton dispatch."""

# Copyright (c) 2025, Tri Dao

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
    if (
        cos.shape != sin.shape
        or (not shared and cos.size(0) != batch)
        or cos.size(-1) * 2 != ro_dim
    ):
        raise ValueError(
            "rotary table shapes must match the batch and rotary dimension"
        )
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
            and not (
                torch.is_grad_enabled() and (cos.requires_grad or sin.requires_grad)
            )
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

    return _rotate_selected_rows(
        x, cos, sin, valid, ro_dim, interleaved, inplace, conjugate
    )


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
        raise ValueError(
            "packed rotary tables must have matching shared or batched shapes"
        )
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
    return _rotate_selected_rows(
        x, cos, sin, valid, ro_dim, interleaved, inplace, conjugate
    )
