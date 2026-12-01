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


def kimi_scan(q, k, v, alpha, beta, state):
    """Scan contiguous head-major buffers after the module's dispatch checks."""
    heads, length, dv = v.shape
    dk = q.shape[-1]
    out = torch.empty_like(v)
    final = torch.empty_like(state)
    bv = min(16, triton.next_power_of_2(dv))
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
        enable_fp_fusion=False,
    )
    return out, final
