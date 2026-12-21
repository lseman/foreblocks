"""foreblocks.kernels.attention.rotary.

Triton-accelerated Rotary Position Embedding (RoPE) application.

Applies sinusoidal positional rotations to query and key tensors in a single kernel
launch, supporting both `[B, H, T, D]` and `[B, T, H, D]` layouts without intermediate
transposes. Supports contiguous and interleaved rotary dimensions, tensor seqlen
offsets, and conjugate mode. Use when you need RoPE with maximum throughput on
CUDA tensors.

Core API:
- triton_apply_rope: apply RoPE to q, k in [B, H, T, D] layout
- triton_apply_rope_bthd: apply RoPE to x in [B, T, H, D] layout without transposes

"""

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _rope_apply_kernel(
        X,
        COS,
        SIN,
        OUT,
        SEQLEN_OFFSETS,
        stride_offset,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_xd,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_cos_t,
        stride_cos_d,
        stride_sin_t,
        stride_sin_d,
        T: tl.constexpr,
        D: tl.constexpr,
        R: tl.constexpr,
        TR: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_R: tl.constexpr,
        IS_SEQLEN_OFFSETS_TENSOR: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        CONJUGATE: tl.constexpr,
    ):
        compute_dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_tb = tl.program_id(2)

        t_offs = pid_tb * BLOCK_T + tl.arange(0, BLOCK_T)
        if IS_SEQLEN_OFFSETS_TENSOR:
            cache_t_offs = t_offs + tl.load(SEQLEN_OFFSETS + pid_b * stride_offset)
        else:
            cache_t_offs = t_offs + SEQLEN_OFFSETS
        cache_valid = (cache_t_offs >= 0) & (cache_t_offs < TR)

        x_base = X + pid_b * stride_xb + pid_h * stride_xh
        out_base = OUT + pid_b * stride_ob + pid_h * stride_oh

        if not INTERLEAVED:
            r_offs = tl.arange(0, BLOCK_R)
            mask = (t_offs < T)[:, None] & (r_offs < R)[None, :]
            cache_mask = mask & cache_valid[:, None]
            cos = tl.load(
                COS
                + cache_t_offs[:, None] * stride_cos_t
                + r_offs[None, :] * stride_cos_d,
                mask=cache_mask,
                other=1.0,
            ).to(compute_dtype)
            sin = tl.load(
                SIN
                + cache_t_offs[:, None] * stride_sin_t
                + r_offs[None, :] * stride_sin_d,
                mask=cache_mask,
                other=0.0,
            ).to(compute_dtype)
            if CONJUGATE:
                sin = -sin

            x0_ptr = x_base + t_offs[:, None] * stride_xt + r_offs[None, :] * stride_xd
            x1_ptr = x0_ptr + R * stride_xd
            x0 = tl.load(x0_ptr, mask=mask, other=0.0).to(compute_dtype)
            x1 = tl.load(x1_ptr, mask=mask, other=0.0).to(compute_dtype)

            y0 = x0 * cos - x1 * sin
            y1 = x0 * sin + x1 * cos

            if IS_SEQLEN_OFFSETS_TENSOR:
                y0 = tl.where(cache_valid[:, None], y0, x0)
                y1 = tl.where(cache_valid[:, None], y1, x1)

            out0_ptr = (
                out_base + t_offs[:, None] * stride_ot + r_offs[None, :] * stride_od
            )
            out1_ptr = out0_ptr + R * stride_od

            tl.store(out0_ptr, y0, mask=mask)
            tl.store(out1_ptr, y1, mask=mask)
        else:
            d_offs = tl.arange(0, BLOCK_R * 2)
            d_swap = d_offs + ((d_offs + 1) % 2) * 2 - 1
            r_offs = d_offs // 2
            mask = (t_offs < T)[:, None] & (r_offs < R)[None, :]
            cache_mask = mask & cache_valid[:, None]
            cos = tl.load(
                COS
                + cache_t_offs[:, None] * stride_cos_t
                + r_offs[None, :] * stride_cos_d,
                mask=cache_mask,
                other=1.0,
            ).to(compute_dtype)
            sin = tl.load(
                SIN
                + cache_t_offs[:, None] * stride_sin_t
                + r_offs[None, :] * stride_sin_d,
                mask=cache_mask,
                other=0.0,
            ).to(compute_dtype)
            if CONJUGATE:
                sin = -sin

            x0 = tl.load(
                x_base + t_offs[:, None] * stride_xt + d_offs[None, :] * stride_xd,
                mask=mask,
                other=0.0,
            ).to(compute_dtype)
            x1 = tl.load(
                x_base + t_offs[:, None] * stride_xt + d_swap[None, :] * stride_xd,
                mask=mask,
                other=0.0,
            ).to(compute_dtype)
            y = tl.where(
                d_offs[None, :] % 2 == 0,
                x0 * cos - x1 * sin,
                x0 * cos + x1 * sin,
            )
            if IS_SEQLEN_OFFSETS_TENSOR:
                y = tl.where(cache_valid[:, None], y, x0)
            tl.store(
                out_base + t_offs[:, None] * stride_ot + d_offs[None, :] * stride_od,
                y,
                mask=mask,
            )


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _default_block_t(x: torch.Tensor, T: int) -> int:
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    return min(128, _next_power_of_2(triton.cdiv(T, max(sm_count, 1))))


def _launch_rope_bhtd(
    x: torch.Tensor,  # [B, H, T, D]
    cos: torch.Tensor,  # [T, D//2]
    sin: torch.Tensor,  # [T, D//2]
    seqlen_offset: int | torch.Tensor = 0,
    block_t: int | None = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
) -> torch.Tensor:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not x.is_cuda:
        raise RuntimeError("Triton RoPE requires CUDA tensors")

    B, H, T, D = x.shape
    if cos.dim() != 2 or sin.dim() != 2:
        raise ValueError("Triton RoPE expects 2D cos/sin caches")
    if cos.dtype != sin.dtype or x.dtype != cos.dtype:
        raise ValueError("x, cos, and sin must have matching dtypes")

    if cos.shape != sin.shape:
        raise ValueError("cos and sin caches must have matching shapes")
    if cos.device != x.device or sin.device != x.device:
        raise ValueError("x, cos, and sin must be on the same device")

    TR, R = cos.shape
    ro_dim = R * 2
    if ro_dim > D:
        raise ValueError("RoPE rotary dimension cannot exceed head_dim")
    if isinstance(seqlen_offset, torch.Tensor):
        if seqlen_offset.device != x.device:
            raise ValueError("tensor seqlen_offset must share the input device")
        if seqlen_offset.shape != (B,) or seqlen_offset.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("tensor seqlen_offset must have shape [B] and int dtype")
    elif seqlen_offset < 0:
        raise ValueError("seqlen_offset must be nonnegative")
    elif seqlen_offset + T > TR:
        raise ValueError("cos/sin cache is shorter than seqlen_offset + T")

    out = x if inplace else torch.empty_like(x)
    if ro_dim < D and not inplace:
        out[..., ro_dim:].copy_(x[..., ro_dim:])
    if x.numel() == 0 or ro_dim == 0:
        return out
    block_t = _default_block_t(x, T) if block_t is None else block_t
    block_r = _next_power_of_2(R)
    grid = (B, H, triton.cdiv(T, block_t))

    _rope_apply_kernel[grid](
        x,
        cos,
        sin,
        out,
        seqlen_offset,
        seqlen_offset.stride(0) if isinstance(seqlen_offset, torch.Tensor) else 0,
        stride_xb=x.stride(0),
        stride_xh=x.stride(1),
        stride_xt=x.stride(2),
        stride_xd=x.stride(3),
        stride_ob=out.stride(0),
        stride_oh=out.stride(1),
        stride_ot=out.stride(2),
        stride_od=out.stride(3),
        stride_cos_t=cos.stride(0),
        stride_cos_d=cos.stride(1),
        stride_sin_t=sin.stride(0),
        stride_sin_d=sin.stride(1),
        T=T,
        D=D,
        R=R,
        TR=TR,
        BLOCK_T=block_t,
        BLOCK_R=block_r,
        IS_SEQLEN_OFFSETS_TENSOR=isinstance(seqlen_offset, torch.Tensor),
        INTERLEAVED=interleaved,
        CONJUGATE=conjugate,
    )
    return out


class _TritonRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, offset, block_t, interleaved, inplace, conjugate):
        ctx.save_for_backward(
            cos, sin, offset if isinstance(offset, torch.Tensor) else None
        )
        ctx.offset = offset if isinstance(offset, int) else None
        ctx.block_t = block_t
        ctx.interleaved = interleaved
        ctx.conjugate = conjugate
        if inplace:
            ctx.mark_dirty(x)
        return _launch_rope_bhtd(
            x, cos, sin, offset, block_t, interleaved, inplace, conjugate
        )

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin, offsets = ctx.saved_tensors
        offset = ctx.offset if offsets is None else offsets
        # The transpose of a rotary transform changes only the sine's sign.
        # Reuse the stride-aware forward kernel and preserve unrotated channels.
        grad_x = _triton_apply_rope_single_bhtd(
            grad_output,
            cos,
            sin,
            offset,
            ctx.block_t,
            ctx.interleaved,
            False,
            not ctx.conjugate,
        )
        return grad_x, None, None, None, None, None, None, None


def _triton_apply_rope_single_bhtd(
    x,
    cos,
    sin,
    seqlen_offset=0,
    block_t=None,
    interleaved=False,
    inplace=False,
    conjugate=False,
):
    if torch.is_grad_enabled() and (
        x.requires_grad or cos.requires_grad or sin.requires_grad
    ):
        if cos.requires_grad or sin.requires_grad:
            raise ValueError("Triton RoPE requires fixed cosine/sine caches")
        if inplace and (
            (x.is_leaf and x.requires_grad)
            or (x._base is not None and x._base.is_leaf and x._base.requires_grad)
        ):
            raise RuntimeError(
                "inplace RoPE cannot modify a leaf tensor requiring gradients"
            )
        return _TritonRoPE.apply(
            x, cos, sin, seqlen_offset, block_t, interleaved, inplace, conjugate
        )
    return _launch_rope_bhtd(
        x, cos, sin, seqlen_offset, block_t, interleaved, inplace, conjugate
    )


def triton_apply_rope(
    q: torch.Tensor,  # [B, H, T, D]
    k: torch.Tensor,  # [B, Hkv, T, D]
    cos: torch.Tensor,  # [T_max, D//2]
    sin: torch.Tensor,  # [T_max, D//2]
    seqlen_offset: int | torch.Tensor = 0,
    block_t: int | None = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if cos.dim() != 2 or sin.dim() != 2:
        raise ValueError("triton_apply_rope expects 2D cos/sin caches")

    out_q = _triton_apply_rope_single_bhtd(
        q, cos, sin, seqlen_offset, block_t, interleaved, inplace, conjugate
    )
    out_k = _triton_apply_rope_single_bhtd(
        k, cos, sin, seqlen_offset, block_t, interleaved, inplace, conjugate
    )
    return out_q, out_k


def triton_apply_rope_pair(
    q: torch.Tensor,  # [B, Hq, T, D]
    k: torch.Tensor,  # [B, Hkv, T, D]
    cos_q: torch.Tensor,  # [T_max, D//2]
    sin_q: torch.Tensor,  # [T_max, D//2]
    cos_k: torch.Tensor,  # [T_max, D//2]
    sin_k: torch.Tensor,  # [T_max, D//2]
    seqlen_offset: int | torch.Tensor = 0,
    block_t: int | None = None,
    interleaved: bool = False,
    conjugate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q and k with potentially different cos/sin tables.

    Unlike triton_apply_rope (which applies the same cos/sin to both inputs),
    this function accepts separate cos/sin for q and k, making it suitable for
    scaled RoPE where k uses a different rotation schedule. Each tensor is
    processed in its own kernel launch with only the necessary cos/sin data,
    avoiding the 2x waste of applying both cos/sin pairs to both tensors.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if cos_q.dim() != 2 or sin_q.dim() != 2:
        raise ValueError("triton_apply_rope_pair expects 2D cos/sin caches")
    out_q = _triton_apply_rope_single_bhtd(
        q, cos_q, sin_q, seqlen_offset, block_t, interleaved, conjugate=conjugate
    )
    out_k = _triton_apply_rope_single_bhtd(
        k, cos_k, sin_k, seqlen_offset, block_t, interleaved, conjugate=conjugate
    )
    return out_q, out_k


def triton_apply_rope_bthd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offset: int | torch.Tensor = 0,
    block_t: int | None = None,
    interleaved: bool = False,
    inplace: bool = False,
    conjugate: bool = False,
) -> torch.Tensor:
    """Apply differentiable RoPE to [B, T, H, D] without copying layouts."""
    return _triton_apply_rope_single_bhtd(
        x.transpose(1, 2),
        cos,
        sin,
        seqlen_offset,
        block_t,
        interleaved,
        inplace,
        conjugate,
    ).transpose(1, 2)
