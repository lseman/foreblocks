"""foreblocks.kernels.mamba.fused_dt.

Fused dt_proj + softplus + clamp kernel.

Fuses the optional low-rank linear projection (dt_hidden → dt) with softplus
discretisation and range clamping into a single Triton kernel. When
`dt_proj_weight is None`, treats dt_hidden as already projected [B, T, H] —
only bias + softplus + clamp. Use when building Mamba2/Mamba3 models that
need the dt projection step with maximum throughput.

Core API:
- fused_dt: main entry, auto-selects Triton or fallback
- fused_dt_triton: Triton forward (falls back to PyTorch if no projection)
- fused_dt_fallback: PyTorch reference

"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    FUSED_DT_TRITON_AVAILABLE = True
except Exception:
    triton = tl = None
    FUSED_DT_TRITON_AVAILABLE = False


if FUSED_DT_TRITON_AVAILABLE:

    @triton.jit
    def _fused_dt_kernel(
        dt_hidden_ptr,
        dt_proj_weight_ptr,
        dt_bias_ptr,
        out_ptr,
        B,
        T,
        dt_rank,
        num_heads,
        dt_min,
        dt_max,
        sb, st, sj, wh, wj, bh,
        BLOCK_DT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        stride = T * num_heads
        b = pid // stride
        rem = pid % stride
        t = rem // num_heads
        h = rem % num_heads

        b_mask = b < B
        t_mask = t < T
        h_mask = h < num_heads
        if not (b_mask and t_mask and h_mask):
            return

        j = tl.arange(0, BLOCK_DT)
        mask_j = j < dt_rank
        dt_h = tl.load(
            dt_hidden_ptr + (b * sb + t * st + j * sj), mask=mask_j, other=0.0
        ).to(tl.float32)
        w = tl.load(dt_proj_weight_ptr + (h * wh + j * wj), mask=mask_j, other=0.0).to(
            tl.float32
        )

        v = tl.sum(dt_h * w)
        bias = tl.load(dt_bias_ptr + h * bh, mask=h_mask, other=0.0).to(tl.float32)
        v += bias

        sp = tl.where(v > 20.0, v, libdevice.log1p(tl.exp(v)))
        v = tl.maximum(sp, dt_min)
        v = tl.minimum(v, dt_max)

        tl.store(out_ptr + pid, v, mask=(b_mask & t_mask & h_mask))


def fused_dt_fallback(
    dt_hidden: torch.Tensor,
    dt_proj_weight: torch.Tensor | None,
    dt_bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    if dt_proj_weight is None:
        dt_raw = dt_hidden  # already [B, T, H]
    else:
        dt_raw = F.linear(dt_hidden, dt_proj_weight)
    return F.softplus(dt_raw + dt_bias.view(1, 1, -1)).clamp(dt_min, dt_max)


def fused_dt_bwd_fallback(
    grad_out: torch.Tensor,
    dt_hidden: torch.Tensor,
    dt_proj_weight: torch.Tensor | None,
    dt_bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
    compute_w_grad: bool = True,
    compute_bias_grad: bool = True,
    compute_input_grad: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if dt_proj_weight is None:
        dt_raw = dt_hidden  # already [B, T, H]
    else:
        dt_raw = F.linear(dt_hidden, dt_proj_weight)
    v = dt_raw + dt_bias.view(1, 1, -1)
    sp = F.softplus(v)
    pass_through = ((sp >= dt_min) & (sp <= dt_max)).to(grad_out.dtype)
    grad = grad_out * pass_through * torch.sigmoid(v)
    d_dt_raw = grad.sum_to_size(dt_raw.shape).to(dt_raw.dtype)

    if dt_proj_weight is None:
        d_dt_hidden = d_dt_raw if compute_input_grad else None
        d_dt_proj_weight = None
    else:
        d_dt_hidden = F.linear(d_dt_raw, dt_proj_weight.T) if compute_input_grad else None
        d_dt_proj_weight = (
            torch.einsum("bth,btj->hj", d_dt_raw, dt_hidden) if compute_w_grad else None
        )
    d_dt_bias = None
    if compute_bias_grad:
        d_dt_bias = grad.sum_to_size(dt_bias.view(1, 1, -1).shape).reshape_as(dt_bias).to(dt_bias.dtype)

    return d_dt_hidden, d_dt_proj_weight, d_dt_bias


def _can_fuse_dt(hidden, weight, bias) -> bool:
    return (
        FUSED_DT_TRITON_AVAILABLE
        and weight is not None
        and hidden.is_cuda
        and hidden.device == weight.device == bias.device
        and hidden.dtype == weight.dtype == bias.dtype
        and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and hidden.ndim == 3
        and weight.ndim == 2
        and hidden.numel() > 0
        and weight.numel() > 0
        and hidden.shape[-1] == weight.shape[1] <= 256
        and bias.shape == (weight.shape[0],)
    )


def fused_dt_triton(
    dt_hidden: torch.Tensor,
    dt_proj_weight: torch.Tensor | None,
    dt_bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    if not _can_fuse_dt(dt_hidden, dt_proj_weight, dt_bias):
        return fused_dt_fallback(dt_hidden, dt_proj_weight, dt_bias, dt_min, dt_max)

    B, T, dt_rank = dt_hidden.shape
    num_heads = dt_proj_weight.shape[0]
    out = torch.empty(B, T, num_heads, device=dt_hidden.device, dtype=dt_hidden.dtype)

    n_elements = B * T * num_heads
    BLOCK_DT = min(max(triton.next_power_of_2(dt_rank), 16), 256)
    num_warps = 4 if BLOCK_DT >= 64 else 2
    _fused_dt_kernel[(n_elements,)](
        dt_hidden,
        dt_proj_weight,
        dt_bias,
        out,
        B,
        T,
        dt_rank,
        num_heads,
        dt_min,
        dt_max,
        *dt_hidden.stride(), *dt_proj_weight.stride(), dt_bias.stride(0),
        BLOCK_DT=BLOCK_DT,
        num_warps=num_warps,
    )
    return out


def fused_dt_bwd_triton(
    grad_out: torch.Tensor,
    dt_hidden: torch.Tensor,
    dt_proj_weight: torch.Tensor | None,
    dt_bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
    compute_w_grad: bool = True,
    compute_bias_grad: bool = True,
    compute_input_grad: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    return fused_dt_bwd_fallback(
        grad_out,
        dt_hidden,
        dt_proj_weight,
        dt_bias,
        dt_min,
        dt_max,
        compute_w_grad,
        compute_bias_grad,
        compute_input_grad,
    )


class _FusedDtFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dt_hidden, dt_proj_weight, dt_bias, dt_min, dt_max):
        ctx.dt_min = dt_min
        ctx.dt_max = dt_max
        ctx.save_for_backward(dt_hidden, dt_proj_weight, dt_bias)
        return fused_dt_triton(dt_hidden, dt_proj_weight, dt_bias, dt_min, dt_max)

    @staticmethod
    def backward(ctx, grad_out):
        dt_hidden, dt_proj_weight, dt_bias = ctx.saved_tensors
        needs = ctx.needs_input_grad
        d_dt_hidden, d_dt_proj_weight, d_dt_bias = fused_dt_bwd_triton(
            grad_out,
            dt_hidden,
            dt_proj_weight,
            dt_bias,
            dt_min=ctx.dt_min,
            dt_max=ctx.dt_max,
            compute_input_grad=needs[0],
            compute_w_grad=needs[1],
            compute_bias_grad=needs[2],
        )
        return (
            d_dt_hidden if needs[0] else None,
            d_dt_proj_weight if needs[1] else None,
            d_dt_bias if needs[2] else None,
            None,
            None,
        )


def fused_dt(
    dt_hidden: torch.Tensor,
    dt_proj_weight: torch.Tensor | None,
    dt_bias: torch.Tensor,
    dt_min: float = 1e-4,
    dt_max: float = 1.0,
) -> torch.Tensor:
    if _can_fuse_dt(dt_hidden, dt_proj_weight, dt_bias):
        return _FusedDtFn.apply(dt_hidden, dt_proj_weight, dt_bias, dt_min, dt_max)
    return fused_dt_fallback(dt_hidden, dt_proj_weight, dt_bias, dt_min, dt_max)
