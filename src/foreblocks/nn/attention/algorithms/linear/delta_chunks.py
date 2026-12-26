"""Batched triangular solves for delta rules with scalar or channel decay."""

import torch
import torch.nn.functional as F


def delta_chunks(
    state, q, k, erase, target, chunk_size, *, log_decay=None, channel_decay=None
):
    """Apply S' = diag(alpha) S + k (target - erase @ diag(alpha) S).

    Inputs are [batch*heads, time, channels]. Each chunk's updates are
    affine in its incoming state, so solve both terms for all chunks at once.
    Pass scalar log-decays or per-key multiplicative gates. Omit both for
    ordinary DeltaNet. The caller controls accumulation precision.
    """
    length = q.size(1)
    width = min(chunk_size, length)
    pad = -length % width

    def chunks(x, value=0):
        if pad:
            x = F.pad(x, (0, 0, 0, pad), value=value)
        return x.unflatten(1, (-1, width))

    q, k, erase, target = map(chunks, (q, k, erase, target))
    if log_decay is None and channel_decay is None:
        carry = k
        interaction = erase @ k.mT
        scores = q @ k.mT
        decay = None
    elif log_decay is not None:
        log_decay = chunks(log_decay).squeeze(-1).cumsum(-1)
        prefix = log_decay.exp().unsqueeze(-1)
        ratio = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).tril().exp()
        carry = k * ratio[..., -1, :, None]
        interaction = (erase @ k.mT) * ratio
        scores = (q @ k.mT) * ratio
    else:
        alpha = chunks(channel_decay, 1)
        # Product from j+1 through i. No inverse prefixes, even for zero decay.
        steps = torch.arange(width, device=q.device)
        factors = torch.where(
            (steps[:, None] > steps[None, :])[..., None], alpha.unsqueeze(-2), 1.0
        )
        weighted = factors.cumprod(-3) * k.unsqueeze(-3)
        prefix = alpha.cumprod(-2)
        carry = weighted[..., -1, :, :]
        interaction = (erase.unsqueeze(-2) * weighted).sum(-1)
        scores = (q.unsqueeze(-2) * weighted).sum(-1)

    if log_decay is not None or channel_decay is not None:
        decay = prefix[..., -1:, :].mT
        q = prefix * q
        erase = prefix * erase
    rhs = torch.cat((target, erase), dim=-1)
    solved = torch.linalg.solve_triangular(
        interaction.tril(-1), rhs, upper=False, unitriangular=True
    )
    values, reads = solved.split((target.size(-1), k.size(-1)), dim=-1)
    blocks = (values, reads, q, scores.tril(), carry.mT)
    decays = decay.unbind(1) if decay is not None else None
    outputs = []
    for i, (v, r, query, score, keys) in enumerate(zip(*(x.unbind(1) for x in blocks))):
        updates = torch.baddbmm(v, r, state, alpha=-1)
        outputs.append(torch.baddbmm(query @ state, score, updates))
        state = torch.baddbmm(
            state if decays is None else decays[i] * state, keys, updates
        )
    return torch.cat(outputs, dim=1)[:, :length], state


def gated_delta_chunks(state, q, k, v, erase, write, alpha, out, chunk_size):
    """Shared native accumulation policy for Gated DeltaNet and GDN2."""
    if not q.numel():
        return state
    work = torch.promote_types(state.dtype, torch.float32)
    with torch.autocast(q.device.type, enabled=False):
        k = k.to(work)
        scalar = alpha.size(-1) == 1 or alpha.stride(-1) == 0
        gates = alpha[..., :1].to(work) if scalar else alpha.to(work)
        values, final = delta_chunks(
            state.to(work),
            q.to(work),
            k,
            erase.to(work) * k,
            write.to(work) * v.to(work),
            chunk_size,
            log_decay=gates.clamp_min(1e-12).log() if scalar else None,
            channel_decay=None if scalar else gates,
        )
    out.copy_(values)
    return final.to(state.dtype)
