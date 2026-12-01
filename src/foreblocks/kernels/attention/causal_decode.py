"""Split-K causal decode with optional ALiBi for a single query per head."""

import torch

from foreblocks.kernels.attention.linear import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _partial(
        Q,
        K,
        V,
        Offset,
        Slope,
        Pad,
        Partial,
        Stats,
        length,
        splits,
        sqb,
        sqh,
        skb,
        skh,
        skt,
        svb,
        svh,
        svt,
        so,
        ss,
        spb,
        spt,
        HEADS: tl.constexpr,
        GROUP: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
        SCALE: tl.constexpr,
        PADDED: tl.constexpr,
        ALIBI: tl.constexpr,
    ):
        tile, bh = tl.program_id(0), tl.program_id(1)
        batch, head = (bh // HEADS).to(tl.int64), (bh % HEADS).to(tl.int64)
        kv_head = head // GROUP
        dims = tl.arange(0, D)
        keys = (tile * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
        offset = tl.load(Offset + batch * so)
        valid = (keys < length) & (keys <= offset)
        if PADDED:
            valid &= ~tl.load(Pad + batch * spb + keys * spt, keys < length, 1)
        q = tl.load(Q + batch * sqb + head * sqh + dims).to(tl.float32)
        k = tl.load(
            K + batch * skb + kv_head * skh + keys[:, None] * skt + dims[None, :],
            valid[:, None],
            0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], 1) * SCALE
        if ALIBI:
            slope = tl.load(Slope + head * ss).to(tl.float32)
            scores -= slope * (offset - keys).to(tl.float32)
        scores = tl.where(valid, scores, -float("inf"))
        peak = tl.max(scores, 0)
        mass = tl.exp(scores - tl.where(peak == -float("inf"), 0.0, peak))
        denom = tl.sum(mass, 0)
        v = tl.load(
            V + batch * svb + kv_head * svh + keys[:, None] * svt + dims[None, :],
            valid[:, None],
            0,
        ).to(tl.float32)
        numerator = tl.sum(mass[:, None] * v, 0)
        row = bh * splits + tile
        tl.store(Partial + row * D + dims, numerator)
        tl.store(Stats + row * 2, peak)
        tl.store(Stats + row * 2 + 1, denom)

    @triton.jit
    def _merge(Partial, Stats, Out, splits, D: tl.constexpr, S: tl.constexpr):
        bh = tl.program_id(0)
        tiles, dims = tl.arange(0, S), tl.arange(0, D)
        rows = bh * splits + tiles
        z = tl.load(Stats + rows * 2, tiles < splits, -float("inf"))
        tile_mass = tl.load(Stats + rows * 2 + 1, tiles < splits, 0.0)
        peak = tl.max(z, 0)
        mass = tl.exp(z - tl.where(peak == -float("inf"), 0.0, peak))
        values = tl.load(
            Partial + rows[:, None] * D + dims[None, :], tiles[:, None] < splits, 0.0
        )
        denom = tl.sum(mass * tile_mass, 0)
        out = tl.sum(mass[:, None] * values, 0) / tl.where(denom == 0, 1.0, denom)
        tl.store(Out + bh * D + dims, out)


def can_use_causal_decode(q, k, v, padding):
    batch, heads, length, dim = k.shape
    return (
        HAS_TRITON
        and q.is_cuda
        and not torch.is_grad_enabled()
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype
        and q.device == k.device == v.device
        and k.shape == v.shape
        and q.shape[0] == batch
        and q.shape[2:] == (1, dim)
        and dim in (32, 64, 128)
        and heads > 0
        and q.size(1) % heads == 0
        and 0 < batch * q.size(1) <= 65535
        and 128 <= length <= 8192
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and (
            padding is None
            or (
                padding.dtype == torch.bool
                and padding.device == q.device
                and padding.shape == (batch, length)
            )
        )
    )


def merge_softmax_partials(partial, stats, out):
    """Merge contiguous [..., splits, dim] numerators and [..., splits, 2] statistics."""
    splits, dim = partial.shape[-2:]
    rows = out.numel() // dim
    _merge[(rows,)](partial, stats, out, splits, dim, triton.next_power_of_2(splits))


def causal_decode(q, k, v, offsets, slopes, padding, scale):
    """Return [B,H,1,D] using FP32 softmax statistics across key tiles."""
    batch, heads, _, dim = q.shape
    length = k.size(2)
    block = 64
    splits = triton.cdiv(length, block)
    partial = q.new_empty((batch * heads, splits, dim), dtype=torch.float32)
    stats = q.new_empty((batch * heads, splits, 2), dtype=torch.float32)
    out = q.new_empty(q.shape)
    with torch.cuda.device(q.device):
        _partial[(splits, batch * heads)](
            q,
            k,
            v,
            offsets,
            slopes if slopes is not None else offsets,
            padding if padding is not None else offsets,
            partial,
            stats,
            length,
            splits,
            *q.stride()[:2],
            *k.stride()[:3],
            *v.stride()[:3],
            offsets.stride(0),
            slopes.stride(1) if slopes is not None else 0,
            *(padding.stride() if padding is not None else (0, 0)),
            heads,
            heads // k.size(1),
            dim,
            block,
            scale,
            padding is not None,
            slopes is not None,
        )
        merge_softmax_partials(partial, stats, out)
    return out
