"""Fused inference recurrence for Kimi Delta Attention."""

import torch

from foreblocks.kernels.attention.linear import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _kimi_scan(
        Q,
        K,
        V,
        Alpha,
        Beta,
        Initial,
        Out,
        Final,
        T,
        DK: tl.constexpr,
        DV: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        head = tl.program_id(0)
        keys = tl.arange(0, BK)
        vals = tl.program_id(1) * BV + tl.arange(0, BV)
        tile = (head * DK + keys[:, None]) * DV + vals[None, :]
        mask = (keys[:, None] < DK) & (vals[None, :] < DV)
        state = tl.load(Initial + tile, mask, 0).to(tl.float32)
        dtype = Initial.dtype.element_ty
        for t in range(T):
            token = head * T + t
            q = tl.load(Q + token * DK + keys, keys < DK, 0).to(tl.float32)
            k = tl.load(K + token * DK + keys, keys < DK, 0).to(tl.float32)
            a = tl.load(Alpha + token * DK + keys, keys < DK, 0).to(tl.float32)
            v = tl.load(V + token * DV + vals, vals < DV, 0).to(tl.float32)
            beta = tl.load(Beta + token).to(tl.float32)
            # Keep eager's rounding points so splitting the scan at a cache
            # boundary preserves low-precision recurrent state.
            state = (state * a[:, None]).to(dtype).to(tl.float32)
            prediction = tl.sum(state * k[:, None], 0).to(dtype).to(tl.float32)
            error = (v - prediction).to(dtype).to(tl.float32)
            delta = (beta * error).to(dtype).to(tl.float32)
            update = (k[:, None] * delta[None, :]).to(dtype).to(tl.float32)
            state = (state + update).to(dtype).to(tl.float32)
            y = tl.sum(q[:, None] * state, 0)
            tl.store(Out + token * DV + vals, y, vals < DV)
        tl.store(Final + tile, state, mask)


def supports_scan_dtypes(state, *inputs):
    """Autocast projections can feed FP32 memory without downcasting the state."""
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if state.dtype == torch.float32:
        return all(t.dtype in supported for t in inputs)
    return state.dtype in supported and all(t.dtype == state.dtype for t in inputs)


def kimi_scan(q, k, v, alpha, beta, state):
    """Inference scan over flattened heads, accepting strided inputs."""
    heads, length, dv = v.shape
    dk = q.shape[-1]
    inputs = (q, k, v, alpha, beta, state)
    if not HAS_TRITON or not q.is_cuda:
        raise RuntimeError("Kimi scan requires Triton and CUDA")
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        raise RuntimeError("Kimi scan is inference-only")
    if any(t.device != q.device for t in inputs):
        raise ValueError("Kimi inputs must share a device")
    if not supports_scan_dtypes(state, q, k, v, alpha, beta):
        raise ValueError(
            "Kimi scan requires matching FP16/BF16 inputs or FP32 memory with FP16/BF16/FP32 inputs"
        )
    if (
        min(heads, length, dk, dv) <= 0
        or q.shape != k.shape
        or q.shape[-2:] != (length, dk)
        or q.numel() != heads * length * dk
        or alpha.shape != (heads, length, dk)
        or beta.shape not in ((heads, length), (heads, length, 1))
        or state.shape != (heads, dk, dv)
    ):
        raise ValueError("incompatible Kimi scan input shapes")
    v, state = v.contiguous(), state.contiguous()
    out = torch.empty_like(v, dtype=state.dtype)
    final = torch.empty_like(state)
    # A single warp keeps both reductions local at every recurrent step.
    bv = min(8, triton.next_power_of_2(dv))
    with torch.cuda.device(q.device):
        _kimi_scan[(heads, triton.cdiv(dv, bv))](
            q.contiguous(),
            k.contiguous(),
            v,
            alpha.contiguous(),
            beta.contiguous(),
            state,
            out,
            final,
            length,
            dk,
            dv,
            triton.next_power_of_2(dk),
            bv,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return out, final
