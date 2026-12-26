"""Short-sequence inference scan for preconditioned Gated DeltaNet."""

import math

import torch

from foreblocks.kernels.attention.linear import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _pgdn_step(
        Q,
        K,
        V,
        G,
        Beta,
        GAtk,
        BetaAtk,
        Memory,
        Statistic,
        Center,
        Output,
        NextMemory,
        NextStatistic,
        T: tl.constexpr,
        H: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        EPS: tl.constexpr,
        LOG_BOUND: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
    ):
        head = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        keys = tl.arange(0, BK)
        vals = tile * BV + tl.arange(0, BV)
        key_pos = head * DK + keys
        mem_pos = key_pos[:, None] * DV + vals[None, :]
        mask = (keys[:, None] < DK) & (vals[None, :] < DV)

        stat = tl.load(Statistic + key_pos, keys < DK, 0)
        memory = tl.load(Memory + mem_pos, mask, 0)
        center = tl.load(Center + head % H).to(tl.float32)
        for t in range(T):
            token = head * T + t
            key = tl.load(K + token * DK + keys, keys < DK, 0)
            stat = tl.exp(tl.load(GAtk + token)) * stat + tl.load(BetaAtk + token) * (
                key * key
            )
            residual = tl.log(stat + EPS) - center
            write_key = key * tl.exp(-LOG_BOUND * residual / (1 + tl.abs(residual)))
            memory *= tl.exp(tl.load(G + token))
            value = tl.load(V + token * DV + vals, vals < DV, 0)
            delta = tl.load(Beta + token) * (value - tl.sum(key[:, None] * memory, 0))
            memory += write_key[:, None] * delta[None, :]
            query = tl.load(Q + token * DK + keys, keys < DK, 0)
            tl.store(
                Output + token * DV + vals,
                tl.sum(query[:, None] * memory, 0),
                vals < DV,
            )
        if tile == 0:
            tl.store(NextStatistic + key_pos, stat, keys < DK)
        tl.store(NextMemory + mem_pos, memory, mask)


def pgdn_step(q, k, v, g, beta, g_atk, beta_atk, memory, statistic, center, eps, bound):
    """Scan FP32 head-major inputs, leaving the supplied recurrent state intact."""
    batch, heads, length, dk = q.shape
    dv = v.size(-1)
    gates = (g, beta, g_atk, beta_atk)
    inputs = (q, k, v, *gates, memory, statistic, center)
    if not HAS_TRITON or not q.is_cuda:
        raise RuntimeError("PGDN scan requires Triton and CUDA")
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        raise RuntimeError("PGDN scan is inference-only")
    if any(t.device != q.device for t in inputs):
        raise ValueError("PGDN inputs must share a device")
    if any(t.dtype != torch.float32 for t in inputs[:-1]):
        raise ValueError("PGDN scan requires FP32 inputs and state")
    if (
        min(batch, heads, length, dk, dv) <= 0
        or k.shape != q.shape
        or v.shape != (batch, heads, length, dv)
        or any(t.shape != q.shape[:3] for t in gates)
        or memory.shape != (batch, heads, dk, dv)
        or statistic.shape != (batch, heads, dk)
        or center.shape != (heads,)
    ):
        raise ValueError("incompatible PGDN scan input shapes")
    memory, statistic = memory.contiguous(), statistic.contiguous()
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    next_memory = torch.empty_like(memory)
    next_statistic = torch.empty_like(statistic)
    bv = min(16, triton.next_power_of_2(dv))
    with torch.cuda.device(q.device):
        _pgdn_step[(batch * heads, triton.cdiv(dv, bv))](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            beta.contiguous(),
            g_atk.contiguous(),
            beta_atk.contiguous(),
            memory,
            statistic,
            center.contiguous(),
            output,
            next_memory,
            next_statistic,
            length,
            heads,
            dk,
            dv,
            eps,
            math.log(bound),
            triton.next_power_of_2(dk),
            bv,
            enable_fp_fusion=False,
        )
    return output, (next_memory, next_statistic)
