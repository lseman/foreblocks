"""foreblocks.kernels.mamba.gating.

Triton kernels for dt preparation and RMSNormGated output — Mamba2 primitives.

Provides Triton-accelerated dt_prep (softplus + clamp for discretisation) and
fused_out (RMSNormGated: RMSNorm(y, weight, group_size) * silu(z)) with full
autograd support. Both include PyTorch fallbacks. Use when building Mamba2
blocks that need these primitives with maximum throughput.

Core API:
- dt_prep: softplus + clamp time-step preparation (Triton or fallback)
- dt_prep_triton: Triton forward only
- fused_out: RMSNormGated — rms_norm(y, weight, group_size) * silu(z)
- fused_out_triton: Triton forward only

"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _dt_prep_kernel(
        x_ptr,
        bias_ptr,
        y_ptr,
        n_elements,
        D,
        dt_min,
        dt_max,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d_idx = offs % D
        b = tl.load(bias_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)

        v = x + b
        y = tl.where(v > 20.0, v, libdevice.log1p(tl.exp(v)))
        y = tl.maximum(y, dt_min)
        y = tl.minimum(y, dt_max)

        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit
    def _fused_out_kernel(
        y_ptr,
        z_ptr,
        w_ptr,
        out_ptr,
        M,
        D,
        eps,
        weight_stride,
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        row = tl.program_id(0)
        g = tl.program_id(1)
        lane = tl.arange(0, BLOCK_G)
        col = g * GROUP_SIZE + lane
        mask = (lane < GROUP_SIZE) & (col < D)

        row_off = row * D + col

        y = tl.load(y_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + col * weight_stride, mask=mask, other=1.0).to(tl.float32)

        mean_sq = tl.sum(y * y, axis=0) / GROUP_SIZE
        inv_rms = tl.rsqrt(mean_sq + eps)
        y_normed = y * inv_rms * w

        sig = 1.0 / (1.0 + tl.exp(-z))
        out = y_normed * z * sig
        tl.store(out_ptr + row_off, out, mask=mask)

    @triton.jit
    def _dt_prep_bwd_kernel(
        dy_ptr,
        x_ptr,
        b_ptr,
        dx_ptr,
        n_elements,
        D,
        dt_min,
        dt_max,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        d_idx = offs % D
        b = tl.load(b_ptr + d_idx, mask=mask, other=0.0).to(tl.float32)

        v = x + b
        # softplus with stable computation
        sp = tl.where(v > 20.0, v, libdevice.log1p(tl.exp(v)))
        pass_through = (sp >= dt_min) & (sp <= dt_max)

        # sigmoid (numerically stable)
        sigmoid_v = tl.where(
            v >= 0,
            1.0 / (1.0 + tl.exp(-v)),
            tl.exp(v) / (1.0 + tl.exp(v)),
        )

        dv = dy * pass_through * sigmoid_v

        tl.store(dx_ptr + offs, dv, mask=mask)

    @triton.jit
    def _fused_out_bwd_kernel(
        dy_ptr,
        y_ptr,
        z_ptr,
        w_ptr,
        ddy_ptr,
        ddz_ptr,
        dw_partial_ptr,  # [n_row_blocks, D] fp32
        M,
        D,
        eps,
        weight_stride,
        GROUP_SIZE: tl.constexpr,
        BLOCK_G: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
    ):
        row_block = tl.program_id(0)
        g = tl.program_id(1)
        lane = tl.arange(0, BLOCK_G)
        col = g * GROUP_SIZE + lane
        cmask = (lane < GROUP_SIZE) & (col < D)

        w = tl.load(w_ptr + col * weight_stride, mask=cmask, other=1.0).to(tl.float32)
        if COMPUTE_DW:
            dw = tl.zeros((BLOCK_G,), dtype=tl.float32)

        row_start = row_block * ROWS_PER_PROGRAM
        for r in range(ROWS_PER_PROGRAM):
            row = row_start + r
            rmask = row < M
            mask = rmask & cmask
            row_off = row * D + col

            dy = tl.load(dy_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + row_off, mask=mask, other=0.0).to(tl.float32)

            mean_sq = tl.sum(y * y, axis=0) / GROUP_SIZE
            inv_rms = tl.rsqrt(mean_sq + eps)
            x_hat = y * inv_rms

            sig = tl.sigmoid(z)
            s = z * sig  # silu(z)

            # gradient into RMSNorm output
            dx_hat = dy * w * s
            mean_dhx_xh = tl.sum(dx_hat * x_hat, axis=0) / GROUP_SIZE
            dy_out = (dx_hat - mean_dhx_xh * x_hat) * inv_rms
            tl.store(ddy_ptr + row_off, dy_out, mask=mask)

            # gradient into silu gate
            ds = dy * x_hat * w
            dz = ds * (sig + z * sig * (1.0 - sig))
            tl.store(ddz_ptr + row_off, dz, mask=mask)

            if COMPUTE_DW:
                dw += tl.where(mask, dy * x_hat * s, 0.0)

        if COMPUTE_DW:
            tl.store(dw_partial_ptr + row_block * D + col, dw, mask=cmask)


def dt_prep_fallback(
    dt_raw: torch.Tensor,
    bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    return F.softplus(dt_raw + bias.view(1, 1, -1)).clamp(dt_min, dt_max)


def _dt_prep_bwd_fallback(
    grad_out: torch.Tensor,
    dt_raw: torch.Tensor,
    bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
    compute_bias_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    v = dt_raw + bias.view(1, 1, -1)
    softplus_v = F.softplus(v)
    pass_through = (softplus_v >= dt_min) & (softplus_v <= dt_max)
    grad = grad_out * pass_through * torch.sigmoid(v)
    d_bias = grad.sum_to_size(bias.view(1, 1, -1).shape).reshape_as(bias) if compute_bias_grad else None
    return grad.sum_to_size(dt_raw.shape), d_bias


def _can_use_dt_prep_kernel(dt_raw: torch.Tensor, bias: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE and dt_raw.is_cuda and bias.device == dt_raw.device
        and dt_raw.ndim == 3 and bias.shape == (dt_raw.shape[-1],)
        and dt_raw.dtype == bias.dtype and dt_raw.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and dt_raw.numel() > 0
    )


def dt_prep_bwd_triton(
    grad_out: torch.Tensor,
    dt_raw: torch.Tensor,
    bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
    compute_bias_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not (_can_use_dt_prep_kernel(dt_raw, bias) and grad_out.device == dt_raw.device):
        return _dt_prep_bwd_fallback(
            grad_out,
            dt_raw,
            bias,
            dt_min=dt_min,
            dt_max=dt_max,
            compute_bias_grad=compute_bias_grad,
        )

    # Ensure contiguous for kernel
    grad_out = grad_out.contiguous()
    dt_raw = dt_raw.contiguous()
    bias = bias.contiguous()

    B, T, D = grad_out.shape
    n = dt_raw.numel()
    BLOCK = 1024

    d_dt_raw = torch.empty_like(grad_out)

    grid = (triton.cdiv(n, BLOCK),)
    _dt_prep_bwd_kernel[grid](
        grad_out,
        dt_raw,
        bias,
        d_dt_raw,
        n,
        D,
        dt_min,
        dt_max,
        BLOCK=BLOCK,
    )
    d_bias = d_dt_raw.sum(dim=(0, 1)) if compute_bias_grad else None
    return d_dt_raw, d_bias


def fused_out_fallback(
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    output_dtype = torch.promote_types(torch.promote_types(y.dtype, z.dtype), norm_weight.dtype)
    work = y.float() if y.dtype in (torch.float16, torch.bfloat16) else y
    if group_size is not None and group_size != y.shape[-1]:
        work = work.unflatten(-1, (-1, group_size))
    normalized = work * torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + eps)
    gate = z.float() if z.dtype in (torch.float16, torch.bfloat16) else z
    output = normalized.reshape_as(y) * norm_weight.view(1, 1, -1) * F.silu(gate)
    return output.to(output_dtype)


def _fused_out_bwd_fallback(
    grad_out: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    compute_norm_weight_grad: bool = True,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    calc_dtype = torch.float64 if grad_out.dtype == torch.float64 else torch.float32
    grad32 = grad_out.to(calc_dtype)
    y32 = y.to(calc_dtype)
    z32 = z.to(calc_dtype)
    w32 = norm_weight.to(calc_dtype).view(1, 1, -1)

    # Forward recomputation (per-group RMS statistic when group_size set)
    D = y32.shape[-1]
    gs = group_size if (group_size is not None and group_size != D) else D
    yg = y32.view(*y32.shape[:-1], D // gs, gs)
    inv_rms_g = torch.rsqrt((yg * yg).mean(dim=-1, keepdim=True) + eps)
    inv_rms = inv_rms_g.expand_as(yg).reshape(y32.shape)
    x_hat = y32 * inv_rms  # normalized y
    sig = torch.sigmoid(z32)
    s = z32 * sig  # silu(z)

    # dx_hat = grad * w * s (gradient into RMSNorm output)
    dx_hat = (grad32 * w32 * s).sum_to_size(y.shape)

    # RMSNorm backward (per-group mean when grouped)
    dhx = (dx_hat * x_hat).view(*y32.shape[:-1], D // gs, gs)
    mean_dhx_xh = dhx.mean(dim=-1, keepdim=True).expand_as(dhx).reshape(y32.shape)
    dy_out = (dx_hat - mean_dhx_xh * x_hat) * inv_rms

    # d_w = sum(grad * x_hat * s, dim=(0,1))
    if compute_norm_weight_grad:
        dw = (grad32 * x_hat * s).sum_to_size(w32.shape).reshape_as(norm_weight).to(norm_weight.dtype)
    else:
        dw = None

    # d_z = grad * x_hat * w * silu'(z)
    ds = grad32 * x_hat * w32
    dsilu = sig + z32 * sig * (1.0 - sig)
    dz = (ds * dsilu).sum_to_size(z.shape)

    return (dy_out.to(y.dtype), dz.to(z.dtype), dw)


def _can_fuse_out(y, z, weight, group_size) -> bool:
    if not (TRITON_AVAILABLE and y.is_cuda and y.ndim == 3 and y.numel() > 0):
        return False
    width = y.shape[-1]
    group = width if group_size is None else group_size
    return (
        0 < group <= 4096 and width % group == 0
        and z.shape == y.shape and weight.shape == (width,)
        and y.device == z.device == weight.device
        and y.dtype == z.dtype == weight.dtype
        and y.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def fused_out_bwd_triton(
    grad_out: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    compute_norm_weight_grad: bool = True,
    group_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if not (
        _can_fuse_out(y, z, norm_weight, group_size)
        and grad_out.device == y.device
    ):
        return _fused_out_bwd_fallback(
            grad_out,
            y,
            z,
            norm_weight,
            eps=eps,
            compute_norm_weight_grad=compute_norm_weight_grad,
            group_size=group_size,
        )

    B, T, D = grad_out.shape
    M = B * T
    gs = group_size if (group_size is not None and group_size != D) else D
    if D % gs != 0:
        raise ValueError(f"group_size {gs} must divide D {D}")
    n_groups = D // gs

    dy2 = grad_out.contiguous().view(M, D)
    y2 = y.contiguous().view(M, D)
    z2 = z.contiguous().view(M, D)

    ddy2 = torch.empty_like(dy2)
    ddz2 = torch.empty_like(dy2)

    sm_count = torch.cuda.get_device_properties(y.device).multi_processor_count
    n_row_blocks = max(1, min(sm_count, M))
    rows_per_program = triton.cdiv(M, n_row_blocks)
    dw_partial = torch.empty(
        (n_row_blocks, D) if compute_norm_weight_grad else (1, 1),
        dtype=torch.float32,
        device=y.device,
    )

    BLOCK_G = min(max(triton.next_power_of_2(gs), 16), 4096)

    _fused_out_bwd_kernel[(n_row_blocks, n_groups)](
        dy2,
        y2,
        z2,
        norm_weight,
        ddy2,
        ddz2,
        dw_partial,
        M,
        D,
        eps,
        norm_weight.stride(0),
        GROUP_SIZE=gs,
        BLOCK_G=BLOCK_G,
        ROWS_PER_PROGRAM=rows_per_program,
        COMPUTE_DW=compute_norm_weight_grad,
    )

    ddw = (
        dw_partial.sum(dim=0).to(norm_weight.dtype)
        if compute_norm_weight_grad
        else None
    )
    return (ddy2.view(B, T, D), ddz2.view(B, T, D), ddw)


class _DtPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dt_raw, bias, dt_min: float, dt_max: float):
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max
        ctx.save_for_backward(dt_raw, bias)
        return dt_prep_triton(dt_raw, bias, dt_min=dt_min, dt_max=dt_max)

    @staticmethod
    def backward(ctx, grad_out):
        dt_raw, bias = ctx.saved_tensors
        needs = ctx.needs_input_grad
        d_dt_raw, d_bias = dt_prep_bwd_triton(
            grad_out,
            dt_raw,
            bias,
            dt_min=ctx.dt_min,
            dt_max=ctx.dt_max,
            compute_bias_grad=needs[1],
        )
        return d_dt_raw if needs[0] else None, d_bias, None, None


class _FusedOutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, z, norm_weight, eps: float, group_size: int | None = None):
        ctx.eps = eps
        ctx.group_size = group_size
        ctx.save_for_backward(y, z, norm_weight)
        return fused_out_triton(y, z, norm_weight, eps=eps, group_size=group_size)

    @staticmethod
    def backward(ctx, grad_out):
        y, z, norm_weight = ctx.saved_tensors
        needs = ctx.needs_input_grad
        dy, dz, d_norm_weight = fused_out_bwd_triton(
            grad_out,
            y,
            z,
            norm_weight,
            eps=ctx.eps,
            compute_norm_weight_grad=needs[2],
            group_size=ctx.group_size,
        )
        return (
            dy if needs[0] else None,
            dz if needs[1] else None,
            d_norm_weight,
            None,
            None,
        )


def dt_prep_triton(
    dt_raw: torch.Tensor,
    bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    if not _can_use_dt_prep_kernel(dt_raw, bias):
        return dt_prep_fallback(dt_raw, bias, dt_min=dt_min, dt_max=dt_max)
    assert dt_raw.ndim == 3
    _, _, D = dt_raw.shape
    dt_raw = dt_raw.contiguous()
    bias = bias.contiguous()
    out = torch.empty_like(dt_raw)
    n = dt_raw.numel()
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _dt_prep_kernel[grid](
        dt_raw,
        bias,
        out,
        n,
        D,
        dt_min,
        dt_max,
        BLOCK=BLOCK,
    )
    return out


def fused_out_triton(
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    if not _can_fuse_out(y, z, norm_weight, group_size):
        return fused_out_fallback(y, z, norm_weight, eps=eps, group_size=group_size)
    assert y.shape == z.shape
    assert y.ndim == 3

    B, T, D = y.shape
    M = B * T
    gs = group_size if (group_size is not None and group_size != D) else D
    if D % gs != 0:
        raise ValueError(f"group_size {gs} must divide D {D}")
    n_groups = D // gs

    y2 = y.contiguous().view(M, D)
    z2 = z.contiguous().view(M, D)

    out = torch.empty_like(y2)
    BLOCK_G = min(max(triton.next_power_of_2(gs), 16), 4096)

    _fused_out_kernel[(M, n_groups)](
        y2,
        z2,
        norm_weight,
        out,
        M,
        D,
        eps,
        norm_weight.stride(0),
        GROUP_SIZE=gs,
        BLOCK_G=BLOCK_G,
    )
    return out.view(B, T, D)


def dt_prep(
    dt_raw: torch.Tensor,
    bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    if _can_use_dt_prep_kernel(dt_raw, bias):
        return _DtPrepFn.apply(dt_raw, bias, dt_min, dt_max)
    return dt_prep_fallback(dt_raw, bias, dt_min=dt_min, dt_max=dt_max)


def fused_out(
    y: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    group_size: int | None = None,
) -> torch.Tensor:
    if _can_fuse_out(y, z, norm_weight, group_size):
        return _FusedOutFn.apply(y, z, norm_weight, eps, group_size)
    return fused_out_fallback(y, z, norm_weight, eps, group_size=group_size)
