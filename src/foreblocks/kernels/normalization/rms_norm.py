"""foreblocks.kernels.normalization.rms_norm.

Triton RMSNorm, fused add+RMSNorm, and scale/bias kernels with full autograd.

Provides forward and backward for RMS normalization, a fused kernel that combines
residual addition with RMSNorm (saving one intermediate tensor), and scale/bias
helpers. Use when building Mamba2-style blocks that need RMSNorm with fused
residual connections, or when you need scale+bias on top of normalized output.

Core API:
- RMSNormTritonFunction: autograd RMSNorm with optional weight
- FusedAddRMSNormFunction: fused (residual + update) + RMSNorm in one kernel
- fused_add_rmsnorm: convenience wrapper for FusedAddRMSNormFunction
- triton_scale_bias: element-wise y = x * alpha + beta
- triton_fused_rmsnorm_scale_bias: RMSNorm + scale + bias in one kernel

"""

# rms_norm.py
# -----------------------------------------------------------------------------
# Triton kernels and autograd functions for RMS Normalization, fused
# add+RMSNorm, and scale/bias helpers.
# -----------------------------------------------------------------------------

import torch

from foreblocks.kernels._launch import num_warps_for_block as _num_warps_for_block

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False
    triton = None
    tl = None


def _should_use_triton(x: torch.Tensor, min_numel: int = 4096) -> bool:
    if not _supports_fused_row_width(x.shape[-1], x.element_size()):
        return False
    return (
        TRITON_AVAILABLE
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.numel() >= min_numel
        and not torch.jit.is_scripting()
    )


def _supports_fused_row_width(n_cols: int, element_size: int) -> bool:
    if not TRITON_AVAILABLE:
        return False
    return n_cols <= 65536 // element_size


def _block_size_for_num_cols(n_cols: int, element_size: int) -> int:
    max_fused_size = 65536 // element_size
    block_size = triton.next_power_of_2(n_cols)
    if block_size > max_fused_size:
        raise RuntimeError(
            f"Triton RMSNorm only supports feature dims up to {max_fused_size} "
            f"for element size {element_size}; got {n_cols}."
        )
    return block_size


# =============================== Triton kernels ===============================

if TRITON_AVAILABLE:

    @triton.jit
    def _row_inv_rms(x, n_cols, eps, WIDE_RANGE: tl.constexpr):
        if WIDE_RANGE:
            peak = tl.maximum(tl.max(tl.abs(x), axis=0), 1.0)
            scaled = x / peak
            ms = tl.sum(scaled * scaled, axis=0) / n_cols
            return tl.math.rsqrt(ms + eps / peak / peak) / peak
        else:
            return tl.math.rsqrt(tl.sum(x * x, axis=0) / n_cols + eps)

    @triton.jit
    def rmsnorm_fwd_kernel(
        X,
        Y,
        W,
        Rms,
        stride_x_row,
        stride_y_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SAVE_STATS: tl.constexpr = True,
    ):
        row_idx = tl.program_id(0)

        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        x_ptrs = X + row_idx * stride_x_row + col
        x_row = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

        rms = _row_inv_rms(x_row, n_cols, eps, X.dtype.element_ty != tl.float16)

        y = x_row * rms

        if HAS_WEIGHT:
            w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
            y = y * w

        y_ptrs = Y + row_idx * stride_y_row + col
        tl.store(y_ptrs, y, mask=mask)
        if SAVE_STATS:
            tl.store(Rms + row_idx, rms)

    @triton.jit
    def fused_add_rmsnorm_fwd_kernel(
        Residual,
        Update,
        Y,
        XSum,
        W,
        Rms,
        stride_row,
        stride_y_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SAVE_STATS: tl.constexpr = True,
    ):
        row_idx = tl.program_id(0)
        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        r = tl.load(Residual + row_idx * stride_row + col, mask=mask, other=0.0).to(
            tl.float32
        )
        u = tl.load(Update + row_idx * stride_row + col, mask=mask, other=0.0).to(
            tl.float32
        )
        x = r + u
        # Store the residual sum here so the host never re-reads r and u
        # for a separate elementwise add.
        if SAVE_STATS:
            tl.store(XSum + row_idx * stride_row + col, x, mask=mask)

        rms = _row_inv_rms(x, n_cols, eps, Update.dtype.element_ty != tl.float16)
        y = x * rms

        if HAS_WEIGHT:
            w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
            y = y * w

        tl.store(Y + row_idx * stride_y_row + col, y, mask=mask)
        if SAVE_STATS:
            tl.store(Rms + row_idx, rms)

    @triton.jit
    def rmsnorm_bwd_kernel(
        DY,
        X,
        W,
        Rms,
        DX,
        DWPartial,
        stride_dy_row,
        stride_x_row,
        stride_dx_row,
        stride_dw_row,
        n_rows,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        COMPUTE_DX: tl.constexpr = True,
    ):
        row_block = tl.program_id(0)
        row_start = row_block * ROWS_PER_PROGRAM
        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        if HAS_WEIGHT and COMPUTE_DX:
            w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
        if COMPUTE_DW:
            dw = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        for row_offset in range(0, ROWS_PER_PROGRAM):
            row_idx = row_start + row_offset
            row_mask = row_idx < n_rows

            dy = tl.load(
                DY + row_idx * stride_dy_row + col,
                mask=row_mask & mask,
                other=0.0,
            ).to(tl.float32)
            x = tl.load(
                X + row_idx * stride_x_row + col,
                mask=row_mask & mask,
                other=0.0,
            ).to(tl.float32)
            rms = tl.load(Rms + row_idx, mask=row_mask, other=0.0).to(tl.float32)

            if COMPUTE_DX:
                dy_scaled = dy * w if HAS_WEIGHT else dy
                normalized = x * rms
                projection = tl.sum(dy_scaled * normalized, axis=0) / n_cols
                dx = rms * (dy_scaled - normalized * projection)

                tl.store(
                    DX + row_idx * stride_dx_row + col,
                    dx,
                    mask=row_mask & mask,
                )
            if COMPUTE_DW:
                dw += tl.where(row_mask & mask, dy * (x * rms), 0.0)

        if COMPUTE_DW:
            tl.store(DWPartial + row_block * stride_dw_row + col, dw, mask=mask)

    @triton.jit
    def scale_bias_kernel(
        X,
        Y,
        Alpha,
        Beta,
        n_cols,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)

        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        base = row_idx * n_cols
        x = tl.load(X + base + col, mask=mask, other=0.0)
        alpha = tl.load(Alpha + col, mask=mask, other=1.0)

        y = x * alpha

        if HAS_BIAS:
            beta = tl.load(Beta + col, mask=mask, other=0.0)
            y = y + beta

        tl.store(Y + base + col, y, mask=mask)

    @triton.jit
    def fused_rmsnorm_scale_bias_kernel(
        X,
        Y,
        W,
        Alpha,
        Beta,
        stride_x_row,
        stride_y_row,
        stride_w,
        stride_alpha,
        stride_beta,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)

        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        x_ptrs = X + row_idx * stride_x_row + col
        x_row = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

        rms = _row_inv_rms(x_row, n_cols, eps, X.dtype.element_ty != tl.float16)
        y = x_row * rms

        if HAS_WEIGHT:
            w = tl.load(W + col * stride_w, mask=mask, other=1.0).to(tl.float32)
            y = y * w

        # Match the module output dtype between normalization, scaling, and bias.
        y = y.to(Y.dtype.element_ty).to(tl.float32)
        alpha = tl.load(Alpha + col * stride_alpha, mask=mask, other=1.0).to(tl.float32)
        y = y * alpha

        if HAS_BIAS:
            y = y.to(Y.dtype.element_ty).to(tl.float32)
            beta = tl.load(Beta + col * stride_beta, mask=mask, other=0.0).to(tl.float32)
            y = y + beta

        y_ptrs = Y + row_idx * stride_y_row + col
        tl.store(y_ptrs, y, mask=mask)


# ============================== Autograd functions ===========================


def _new_grad_weight_partials(
    weight: torch.Tensor,
    n_row_blocks: int,
) -> torch.Tensor:
    return torch.empty(
        (n_row_blocks, weight.numel()),
        device=weight.device,
        dtype=torch.float32,
    )


def _num_backward_row_blocks(x: torch.Tensor, n_rows: int) -> int:
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    return max(1, min(sm_count, n_rows))


class RMSNormTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        if not TRITON_AVAILABLE:
            raise RuntimeError(
                "RMSNormTritonFunction called but Triton is not available."
            )
        if weight is None:
            raise RuntimeError("RMSNormTritonFunction expects non-None weight.")

        weight = weight.contiguous()
        orig_shape = x.shape
        x = x.reshape(-1, x.shape[-1]).contiguous()
        M, N = x.shape

        y = torch.empty_like(x)
        save_stats = ctx is not None and any(ctx.needs_input_grad[:2])
        rms = torch.empty((M,), dtype=torch.float32, device=x.device) if save_stats else None

        BLOCK_SIZE = _block_size_for_num_cols(N, x.element_size())

        rmsnorm_fwd_kernel[(M,)](
            x,
            y,
            weight,
            rms,
            x.stride(0),
            y.stride(0),
            N,
            eps,
            True,
            BLOCK_SIZE,
            SAVE_STATS=save_stats,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        if save_stats:
            ctx.save_for_backward(x, weight, rms)
            ctx.orig_shape = orig_shape
            ctx.eps = eps
            ctx.N = N
        return y.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        if not TRITON_AVAILABLE:
            raise RuntimeError(
                "RMSNormTritonFunction backward called but Triton is not available."
            )

        x, weight, rms = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        eps = ctx.eps
        N = ctx.N

        grad_output = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        M = grad_output.shape[0]

        compute_dx = ctx.needs_input_grad[0]
        grad_input = torch.empty_like(x) if compute_dx else None

        BLOCK_SIZE = _block_size_for_num_cols(N, x.element_size())
        n_row_blocks = _num_backward_row_blocks(x, M)
        rows_per_program = triton.cdiv(M, n_row_blocks)
        compute_dw = ctx.needs_input_grad[1]
        grad_weight_partials = _new_grad_weight_partials(weight, n_row_blocks) if compute_dw else x
        rmsnorm_bwd_kernel[(n_row_blocks,)](
            grad_output,
            x,
            weight,
            rms,
            grad_input,
            grad_weight_partials,
            grad_output.stride(0),
            x.stride(0),
            grad_input.stride(0) if compute_dx else 0,
            grad_weight_partials.stride(0),
            M,
            N,
            eps,
            True,
            BLOCK_SIZE,
            rows_per_program,
            compute_dw,
            COMPUTE_DX=compute_dx,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        grad_weight = grad_weight_partials.sum(dim=0).to(weight.dtype) if compute_dw else None
        dx = grad_input.reshape(orig_shape) if compute_dx else None
        return dx, grad_weight, None


class FusedAddRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, update, weight, eps):
        if not TRITON_AVAILABLE:
            raise RuntimeError("FusedAddRMSNormFunction requires Triton.")
        if residual.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise RuntimeError(
                f"FusedAddRMSNormFunction only supports float16/bfloat16/float32, got {residual.dtype}"
            )

        if weight is not None:
            weight = weight.contiguous()
        orig_shape = residual.shape
        residual_2d = residual.reshape(-1, orig_shape[-1]).contiguous()
        update_2d = update.reshape(-1, orig_shape[-1]).contiguous()
        M, N = residual_2d.shape

        y = torch.empty_like(residual_2d)
        save_stats = ctx is not None and any(ctx.needs_input_grad[:3])
        out_2d = torch.empty_like(residual_2d, dtype=torch.float32) if save_stats else None
        rms = torch.empty((M,), dtype=torch.float32, device=residual.device) if save_stats else None

        BLOCK_SIZE = _block_size_for_num_cols(N, residual.element_size())

        fused_add_rmsnorm_fwd_kernel[(M,)](
            residual_2d,
            update_2d,
            y,
            out_2d,
            weight,
            rms,
            residual_2d.stride(0),
            y.stride(0),
            N,
            eps,
            weight is not None,
            BLOCK_SIZE,
            SAVE_STATS=save_stats,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        if save_stats:
            ctx.save_for_backward(out_2d, weight, rms)
            ctx.orig_shape = orig_shape
            ctx.N = N
            ctx.eps = eps
        return y.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        out_2d, weight, rms = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N = ctx.N
        eps = ctx.eps

        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        M = grad_output_2d.shape[0]

        compute_dx = any(ctx.needs_input_grad[:2])
        grad_input = torch.empty_like(grad_output_2d) if compute_dx else None

        BLOCK_SIZE = _block_size_for_num_cols(N, grad_output_2d.element_size())
        compute_dw = ctx.needs_input_grad[2]
        n_row_blocks = _num_backward_row_blocks(out_2d, M)
        rows_per_program = triton.cdiv(M, n_row_blocks)
        grad_weight_partials = (
            _new_grad_weight_partials(weight, n_row_blocks) if compute_dw else out_2d
        )

        rmsnorm_bwd_kernel[(n_row_blocks,)](
            grad_output_2d,
            out_2d,
            weight,
            rms,
            grad_input,
            grad_weight_partials,
            grad_output_2d.stride(0),
            out_2d.stride(0),
            grad_input.stride(0) if compute_dx else 0,
            grad_weight_partials.stride(0),
            M,
            N,
            eps,
            weight is not None,
            BLOCK_SIZE,
            rows_per_program,
            compute_dw,
            COMPUTE_DX=compute_dx,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        grad_weight = (
            grad_weight_partials.sum(dim=0).to(weight.dtype) if compute_dw else None
        )
        dx = grad_input.reshape(orig_shape) if compute_dx else None
        return dx, dx, grad_weight, None


# ============================== Python API ====================================


def _normalized_values(x: torch.Tensor, eps: float, dim: int | tuple[int, ...] = -1) -> torch.Tensor:
    value = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    if x.dtype == torch.float16 or value.numel() == 0:
        return value * torch.rsqrt(value.square().mean(dim, keepdim=True) + eps)
    peak = value.detach().abs().amax(dim, keepdim=True)
    peak = torch.where(peak > 1e10, peak, 1.0)
    scaled = value / peak
    return scaled * torch.rsqrt(scaled.square().mean(dim, keepdim=True) + eps / peak / peak)


def rms_norm_fallback(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return (_normalized_values(x, eps) * weight).to(torch.promote_types(x.dtype, weight.dtype))


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    min_numel: int = 4096,
) -> torch.Tensor:
    width = x.shape[-1]
    native = getattr(torch.nn.functional, "rms_norm", None)
    if (
        native is not None
        and x.is_cuda
        and x.is_contiguous()
        # CUDA autocast promotes native RMSNorm to FP32. The Triton path
        # returns the activation dtype, which downstream AMP callers expect.
        and not torch.is_autocast_enabled()
        and weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (width,)
        and x.dtype == torch.float16
        and width in (32, 64, 128)
        and 256 <= x.numel() // width <= 768
    ):
        return native(x, (width,), weight, eps)
    if (
        weight.device == x.device
        and weight.dtype == x.dtype
        and weight.shape == (width,)
        and weight.is_contiguous()
        and _should_use_triton(x, min_numel)
    ):
        if not torch.is_grad_enabled():
            return RMSNormTritonFunction.forward(None, x, weight, eps)
        return RMSNormTritonFunction.apply(x, weight, eps)
    return rms_norm_fallback(x, weight, eps)


def fused_add_rmsnorm(
    residual: torch.Tensor,
    update: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    if not (
        residual.shape == update.shape and residual.device == update.device
        and residual.dtype == update.dtype and _should_use_triton(residual, min_numel=1)
        and (weight is None or (
            weight.device == residual.device and weight.dtype == residual.dtype
            and weight.shape == residual.shape[-1:]
        ))
    ):
        output_dtype = torch.result_type(residual, update)
        if output_dtype in (torch.float16, torch.bfloat16):
            # Match the fused kernel: add in FP32 before normalization.
            added = residual.float() + update.float()
        else:
            added = residual + update
        normalized = _normalized_values(added, eps)
        if weight is not None:
            normalized = normalized * weight
            output_dtype = torch.promote_types(output_dtype, weight.dtype)
        return normalized.to(output_dtype)
    if not torch.is_grad_enabled():
        return FusedAddRMSNormFunction.forward(None, residual, update, weight, eps)
    return FusedAddRMSNormFunction.apply(residual, update, weight, eps)


def _can_fuse_affine(x: torch.Tensor, *params: torch.Tensor | None) -> bool:
    if not _should_use_triton(x, min_numel=1):
        return False
    return all(
        p is None or (p.shape == x.shape[-1:] and p.device == x.device and p.dtype == x.dtype)
        for p in params
    ) and not (
        torch.is_grad_enabled() and any(p is not None and p.requires_grad for p in (x, *params))
    )


def triton_scale_bias(
    x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor | None
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton_scale_bias called but Triton is not available.")

    *lead, H = x.shape
    if not _can_fuse_affine(x, alpha, beta):
        scaled = x * alpha
        return scaled if beta is None else scaled + beta
    alpha = alpha.contiguous()
    if beta is not None:
        beta = beta.contiguous()
    x_flat = x.reshape(-1, H).contiguous()
    y_flat = torch.empty_like(x_flat)

    BLOCK_SIZE = _block_size_for_num_cols(H, x.element_size())
    grid = (x_flat.shape[0],)

    scale_bias_kernel[grid](
        x_flat,
        y_flat,
        alpha,
        beta,
        H,
        beta is not None,
        BLOCK_SIZE,
        enable_fp_fusion=False,
        num_warps=_num_warps_for_block(BLOCK_SIZE),
    )

    return y_flat.reshape(*lead, H)


def triton_fused_rmsnorm_scale_bias(
    x: torch.Tensor,
    rms_weight: torch.Tensor | None,
    alpha: torch.Tensor,
    beta: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "triton_fused_rmsnorm_scale_bias called but Triton is not available."
        )

    *lead, H = x.shape
    if not _can_fuse_affine(x, rms_weight, alpha, beta):
        base = _normalized_values(x, eps)
        if rms_weight is None:
            base = base.to(x.dtype)
        else:
            base = (base * rms_weight).to(torch.promote_types(x.dtype, rms_weight.dtype))
        scaled = base * alpha
        return scaled if beta is None else scaled + beta
    x_flat = x.reshape(-1, H).contiguous()
    y_flat = torch.empty_like(x_flat)

    BLOCK_SIZE = _block_size_for_num_cols(H, x.element_size())
    grid = (x_flat.shape[0],)

    fused_rmsnorm_scale_bias_kernel[grid](
        x_flat,
        y_flat,
        rms_weight,
        alpha,
        beta,
        x_flat.stride(0),
        y_flat.stride(0),
        rms_weight.stride(0) if rms_weight is not None else 0,
        alpha.stride(0),
        beta.stride(0) if beta is not None else 0,
        H,
        eps,
        rms_weight is not None,
        beta is not None,
        BLOCK_SIZE,
        enable_fp_fusion=False,
        num_warps=_num_warps_for_block(BLOCK_SIZE),
    )

    return y_flat.reshape(*lead, H)


__all__ = [
    "TRITON_AVAILABLE",
    "_should_use_triton",
    "_supports_fused_row_width",
    "RMSNormTritonFunction",
    "rms_norm",
    "rms_norm_fallback",
    "FusedAddRMSNormFunction",
    "fused_add_rmsnorm",
    "fused_add_rmsnorm_fwd_kernel",
    "triton_scale_bias",
    "triton_fused_rmsnorm_scale_bias",
]
