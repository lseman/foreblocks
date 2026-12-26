"""Checkpointed CUDA delta-rule training with separate read and write keys."""

import torch

from foreblocks.kernels.attention.linear import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _forward(
        Q,
        K,
        W,
        V,
        A,
        B,
        S,
        Y,
        Final,
        Errors,
        Checkpoints,
        T,
        D: tl.constexpr,
        VW: tl.constexpr,
        BV: tl.constexpr,
        C: tl.constexpr,
        CHANNEL: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, D)
        j = tl.program_id(1) * BV + tl.arange(0, BV)
        offsets = (h * D + i[:, None]) * VW + j[None, :]
        s = tl.load(S + offsets)
        for t in range(T):
            u = h * T + t
            if t % C == 0:
                tl.store(
                    Checkpoints + (u // C) * D * VW + i[:, None] * VW + j[None, :], s
                )
            if CHANNEL:
                s = s * tl.load(A + u * D + i)[:, None]
            else:
                s = s * tl.load(A + u)
            k = tl.load(K + u * D + i)
            err = tl.load(V + u * VW + j) - tl.sum(k[:, None] * s, 0)
            tl.store(Errors + u * VW + j, err)
            s = s + tl.load(W + u * D + i)[:, None] * (tl.load(B + u) * err)[None, :]
            tl.store(Y + u * VW + j, tl.sum(tl.load(Q + u * D + i)[:, None] * s, 0))
        tl.store(Final + offsets, s)

    @triton.jit
    def _backward(
        Q,
        K,
        W,
        A,
        B,
        Errors,
        Checkpoints,
        DY,
        DFinal,
        DQ,
        DK,
        DW,
        DV,
        DA,
        DB,
        DS,
        T,
        D: tl.constexpr,
        VW: tl.constexpr,
        BV: tl.constexpr,
        C: tl.constexpr,
        CHANNEL: tl.constexpr,
    ):
        h = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        i = tl.arange(0, D)
        j = tile * BV + tl.arange(0, BV)
        offsets = (h * D + i[:, None]) * VW + j[None, :]
        ds = tl.load(DFinal + offsets)
        for block in range(T // C):
            start = (h + 1) * T - (block + 1) * C
            s = tl.load(
                Checkpoints + (start // C) * D * VW + i[:, None] * VW + j[None, :]
            )
            states = (s,)
            # Replay the forward writes without dividing by decay or beta.
            for n in tl.static_range(C):
                u = start + n
                if CHANNEL:
                    s = s * tl.load(A + u * D + i)[:, None]
                else:
                    s = s * tl.load(A + u)
                delta = tl.load(B + u) * tl.load(Errors + u * VW + j)
                s = s + tl.load(W + u * D + i)[:, None] * delta[None, :]
                states += (s,)
            for n in tl.static_range(C):
                u = start + C - 1 - n
                p = tile * tl.num_programs(0) * T + u
                prev = states[C - 1 - n]
                dy = tl.load(DY + u * VW + j)
                tl.store(DQ + p * D + i, tl.sum(states[C - n] * dy[None, :], 1))
                ds = ds + tl.load(Q + u * D + i)[:, None] * dy[None, :]
                err = tl.load(Errors + u * VW + j)
                beta = tl.load(B + u)
                ddelta = tl.sum(ds * tl.load(W + u * D + i)[:, None], 0)
                dv = ddelta * beta
                tl.store(DV + u * VW + j, dv)
                tl.store(DB + p, tl.sum(ddelta * err, 0))
                dw = tl.sum(ds * (beta * err)[None, :], 1)
                if CHANNEL:
                    a = tl.load(A + u * D + i)
                    dk = -tl.sum(prev * dv[None, :], 1) * a
                    tl.store(DK + p * D + i, dk + dw)
                else:
                    scalar = tl.load(A + u)
                    tl.store(DK + p * D + i, -tl.sum(prev * dv[None, :], 1) * scalar)
                    tl.store(DW + p * D + i, dw)
                ds = ds - tl.load(K + u * D + i)[:, None] * dv[None, :]
                da = tl.sum(ds * prev, 1)
                if CHANNEL:
                    tl.store(DA + p * D + i, da)
                    ds = ds * a[:, None]
                else:
                    tl.store(DA + p, tl.sum(da, 0))
                    ds = ds * scalar
        tl.store(DS + offsets, ds)


_C = 8
_BV = 32


def can_train_delta(q, k, v, a, b, s, w=None):
    if (
        not HAS_TRITON
        or q.ndim != 3
        or v.ndim != 3
        or not q.is_cuda
        or not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return False
    h, t, d = q.shape
    return (
        h > 0
        and 64 <= t <= (2048 if w is None else 1024)
        and t % _C == 0
        and d in (16, 32, 64)
        and v.shape[:2] == (h, t)
        and 0 < v.size(2) <= 128
        and v.size(2) % _BV == 0
        and k.shape == q.shape
        and s.shape == (h, d, v.size(2))
        and b.shape == (h, t, 1)
        and (
            a.shape == q.shape
            if w is None
            else w.shape == q.shape and a.shape == b.shape
        )
        and all(
            x.device == q.device
            and x.dtype == torch.float32
            and x.layout == torch.strided
            for x in (q, k, v, a, b, s, w)
            if x is not None
        )
    )


class _Delta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, s, w):
        h, t, d = q.shape
        vw = v.size(-1)
        y, errors, final = torch.empty_like(v), torch.empty_like(v), torch.empty_like(s)
        checkpoints = s.new_empty(h, t // _C, d, vw)
        ctx.grid = (h, vw // _BV)
        ctx.options = dict(
            D=d,
            VW=vw,
            BV=_BV,
            C=_C,
            CHANNEL=w is None,
            num_warps=4,
            enable_fp_fusion=False,
        )
        with torch.cuda.device(q.device):
            _forward[ctx.grid](
                q,
                k,
                k if w is None else w,
                v,
                a,
                b,
                s,
                y,
                final,
                errors,
                checkpoints,
                t,
                **ctx.options,
            )
        ctx.save_for_backward(q, k, w, a, b, errors, checkpoints)
        return y, final

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dfinal):
        q, k, w, a, b, errors, checkpoints = ctx.saved_tensors
        tiles = ctx.grid[1]

        # Value tiles own disjoint dV and dS columns. Reduce the remaining
        # gradients in a fixed order instead of racing atomic additions.
        def partial(x):
            return x.new_empty(tiles, *x.shape)

        dq, dk, da, db = map(partial, (q, k, a, b))
        dw = partial(w) if w is not None else None
        dv, ds = (
            torch.empty_like(errors),
            torch.empty_like(dfinal, memory_format=torch.contiguous_format),
        )
        with torch.cuda.device(q.device):
            _backward[ctx.grid](
                q,
                k,
                k if w is None else w,
                a,
                b,
                errors,
                checkpoints,
                dy.contiguous(),
                dfinal.contiguous(),
                dq,
                dk,
                dw,
                dv,
                da,
                db,
                ds,
                q.size(1),
                **ctx.options,
            )
        return (
            dq.sum(0),
            dk.sum(0),
            dv,
            da.sum(0),
            db.sum(0),
            ds,
            None if dw is None else dw.sum(0),
        )


def train_delta(q, k, v, a, b, s, w=None):
    """Try the first-order FP32 scan, returning None for unsupported layouts.

    q, k, v, a, b are head-major [BH,T,D], with a singleton last dimension
    for scalar gates. Kimi ties read/write keys and supplies channel decay.
    PGDN supplies separate write keys and scalar decay.
    """
    if not can_train_delta(q, k, v, a, b, s, w):
        return None
    return _Delta.apply(
        *(x.contiguous() if x is not None else None for x in (q, k, v, a, b, s, w))
    )
