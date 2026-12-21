"""foreblocks.kernels.normalization.layer_norm.

Triton Layer Normalization with full autograd support.

Implements forward and backward passes for LayerNorm with optional weight and bias
parameters. The backward uses block-reduced weight/bias accumulation to avoid
per-element atomics. Supports feature dims up to 64K (element-size dependent).
Use when you need a high-throughput, drop-in LayerNorm replacement.

Core API:
- LayerNormTritonFunction: autograd function, drop-in replacement for torch.nn.LayerNorm
- TRITON_AVAILABLE: whether Triton path is usable

"""

# layer_norm.py
# -----------------------------------------------------------------------------
# Triton kernels and autograd function for Layer Normalization.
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


def _block_size_for_num_cols(n_cols: int, element_size: int) -> int:
    max_fused_size = 65536 // element_size
    block_size = triton.next_power_of_2(n_cols)
    if block_size > max_fused_size:
        raise RuntimeError(
            f"Triton LayerNorm only supports feature dims up to {max_fused_size} "
            f"for element size {element_size}; got {n_cols}."
        )
    return block_size


# =============================== Triton kernels ===============================

if TRITON_AVAILABLE:

    @triton.jit
    def layernorm_fwd_kernel(
        X,
        Y,
        W,
        B,
        Mean,
        Rstd,
        stride_x_row,
        stride_y_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SAVE_STATS: tl.constexpr = True,
    ):
        row_idx = tl.program_id(0)

        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        x_ptrs = X + row_idx * stride_x_row + col
        x_row = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x_row, axis=0) / n_cols
        centered = tl.where(mask, x_row - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / n_cols
        rstd = tl.math.rsqrt(var + eps)

        y = centered * rstd

        if HAS_WEIGHT:
            w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(B + col, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        y_ptrs = Y + row_idx * stride_y_row + col
        tl.store(y_ptrs, y, mask=mask)

        if SAVE_STATS:
            tl.store(Mean + row_idx, mean)
            tl.store(Rstd + row_idx, rstd)

    @triton.jit
    def layernorm_bwd_kernel(
        DY,
        X,
        W,
        Mean,
        Rstd,
        DX,
        DWPartial,
        DBPartial,
        stride_dy_row,
        stride_x_row,
        stride_dx_row,
        stride_dw_row,
        stride_db_row,
        n_rows,
        n_cols,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        COMPUTE_DW: tl.constexpr = True,
        COMPUTE_DX: tl.constexpr = True,
    ):
        row_block = tl.program_id(0)
        row_start = row_block * ROWS_PER_PROGRAM
        col = tl.arange(0, BLOCK_SIZE)
        mask = col < n_cols

        if HAS_WEIGHT and COMPUTE_DX:
            w = tl.load(W + col, mask=mask, other=1.0).to(tl.float32)
        if HAS_WEIGHT and COMPUTE_DW:
            dw = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        if HAS_BIAS:
            db = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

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
            mean = tl.load(Mean + row_idx, mask=row_mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd + row_idx, mask=row_mask, other=0.0).to(tl.float32)
            x_normed = tl.where(mask, (x - mean) * rstd, 0.0)

            if COMPUTE_DX:
                dy_scaled = dy * w if HAS_WEIGHT else dy
                c1 = tl.sum(dy_scaled, axis=0) / n_cols
                c2 = tl.sum(dy_scaled * x_normed, axis=0) / n_cols
                dx = rstd * (dy_scaled - c1 - x_normed * c2)

                tl.store(
                    DX + row_idx * stride_dx_row + col,
                    dx,
                    mask=row_mask & mask,
                )
            if HAS_WEIGHT and COMPUTE_DW:
                dw += tl.where(row_mask & mask, dy * x_normed, 0.0)
            if HAS_BIAS:
                db += tl.where(row_mask & mask, dy, 0.0)

        if HAS_WEIGHT and COMPUTE_DW:
            tl.store(DWPartial + row_block * stride_dw_row + col, dw, mask=mask)
        if HAS_BIAS:
            tl.store(DBPartial + row_block * stride_db_row + col, db, mask=mask)


# ============================== Autograd function ============================


def _num_backward_row_blocks(x: torch.Tensor, n_rows: int) -> int:
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    return max(1, min(sm_count, n_rows))


class LayerNormTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        if not TRITON_AVAILABLE:
            raise RuntimeError(
                "LayerNormTritonFunction called but Triton is not available."
            )
        if weight is None or bias is None:
            raise RuntimeError(
                "LayerNormTritonFunction expects non-None weight and bias."
            )

        if x.ndim == 0:
            raise ValueError("LayerNorm requires an input with a feature dimension.")
        if weight.shape != x.shape[-1:] or bias.shape != x.shape[-1:]:
            raise ValueError("LayerNorm weight and bias must match the feature dimension.")
        if not x.is_cuda or weight.device != x.device or bias.device != x.device:
            raise ValueError("LayerNorm inputs must be on the same CUDA device.")

        weight = weight.contiguous()
        bias = bias.contiguous()
        orig_shape = x.shape
        x = x.reshape(-1, x.shape[-1]).contiguous()
        M, N = x.shape

        y = torch.empty_like(x)
        save_stats = ctx is not None and any(ctx.needs_input_grad[:2])
        mean = torch.empty((M,), dtype=torch.float32, device=x.device) if save_stats else None
        rstd = torch.empty_like(mean) if save_stats else None

        BLOCK_SIZE = _block_size_for_num_cols(N, x.element_size())

        layernorm_fwd_kernel[(M,)](
            x,
            y,
            weight,
            bias,
            mean,
            rstd,
            x.stride(0),
            y.stride(0),
            N,
            eps,
            True,
            True,
            BLOCK_SIZE,
            SAVE_STATS=save_stats,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        if ctx is not None:
            ctx.bias_dtype = bias.dtype
        if save_stats:
            ctx.weight_dtype = weight.dtype
            ctx.save_for_backward(x, weight if ctx.needs_input_grad[0] else None, mean, rstd)
            ctx.orig_shape = orig_shape
            ctx.N = N
        return y.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_output):
        if not TRITON_AVAILABLE:
            raise RuntimeError(
                "LayerNormTritonFunction backward called but Triton is not available."
            )

        need_dx, need_dw, need_db = ctx.needs_input_grad[:3]
        if not (need_dx or need_dw):
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(dim=0)
            return None, None, grad_bias.to(ctx.bias_dtype), None

        x, weight, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        N = ctx.N

        grad_output = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        M = grad_output.shape[0]

        grad_input = torch.empty_like(x) if need_dx else None
        BLOCK_SIZE = _block_size_for_num_cols(N, x.element_size())
        n_row_blocks = _num_backward_row_blocks(x, M)
        rows_per_program = triton.cdiv(M, n_row_blocks)
        shape = (n_row_blocks, N)
        grad_weight_partials = x.new_empty(shape, dtype=torch.float32) if need_dw else None
        grad_bias_partials = x.new_empty(shape, dtype=torch.float32) if need_db else None
        layernorm_bwd_kernel[(n_row_blocks,)](
            grad_output,
            x,
            weight,
            mean,
            rstd,
            grad_input,
            grad_weight_partials,
            grad_bias_partials,
            grad_output.stride(0),
            x.stride(0),
            grad_input.stride(0) if need_dx else 0,
            N if need_dw else 0,
            N if need_db else 0,
            M,
            N,
            True,
            need_db,
            BLOCK_SIZE,
            rows_per_program,
            COMPUTE_DW=need_dw,
            COMPUTE_DX=need_dx,
            num_warps=_num_warps_for_block(BLOCK_SIZE),
        )

        grad_weight = grad_weight_partials.sum(dim=0).to(ctx.weight_dtype) if need_dw else None
        grad_bias = grad_bias_partials.sum(dim=0).to(ctx.bias_dtype) if need_db else None
        return grad_input.reshape(orig_shape) if need_dx else None, grad_weight, grad_bias, None


__all__ = [
    "TRITON_AVAILABLE",
    "LayerNormTritonFunction",
    "_block_size_for_num_cols",
    "layernorm_fwd_kernel",
    "layernorm_bwd_kernel",
]
