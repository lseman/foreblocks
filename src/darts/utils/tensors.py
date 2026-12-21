"""Small tensor utilities shared across DARTS subsystems."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def hard_one_hot(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Return an argmax one-hot tensor without a device-to-host synchronization."""
    if probs.numel() == 0:
        return torch.zeros_like(probs)
    if probs.ndim:
        dim %= probs.ndim
    index = probs.argmax(dim=dim, keepdim=True)
    return torch.zeros_like(probs).scatter_(dim, index, 1)


def architecture_weights(
    logits: torch.Tensor, temperature: float, *, dim: int = 0, sample: bool = False, hard: bool = False
) -> torch.Tensor:
    """Mix architecture choices along the requested axis, optionally sampling during search."""
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    centered = work - work.amax(dim=dim, keepdim=True).detach()
    if sample:
        weights = F.gumbel_softmax(centered, tau=temperature, hard=hard, dim=dim)
    else:
        weights = F.softmax(centered / temperature, dim=dim)
    return weights.to(logits.dtype)


def as_probability_vector(
    alpha_like: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Interpret normalized inputs as probabilities, otherwise as logits."""
    if alpha_like.numel() == 0:
        return alpha_like

    if not alpha_like.is_floating_point() and not alpha_like.is_complex():
        alpha_like = alpha_like.to(torch.get_default_dtype())

    work = (
        alpha_like.float() if alpha_like.dtype in (torch.float16, torch.bfloat16) else alpha_like
    )
    # A unit-mass row can gain or lose half an input epsilon when quantized.
    mass_tolerance = max(1e-4, torch.finfo(alpha_like.dtype).eps / 2)
    with torch.no_grad():
        normalized = (
            (work.amin(dim=-1, keepdim=True) >= -1e-6)
            & (work.amax(dim=-1, keepdim=True) <= 1.0 + 1e-6)
            & ((work.sum(dim=-1, keepdim=True) - 1.0).abs() <= mass_tolerance)
        )

    temperature = max(float(temperature), 1e-6)
    # Substitute a safe value for logit rows before probability normalization.
    positive = torch.where(normalized, work, 1.0).clamp_min(1e-8)
    if abs(temperature - 1.0) <= 1e-8:
        probs = positive / positive.sum(dim=-1, keepdim=True)
        result = torch.where(normalized, probs, F.softmax(work, dim=-1))
    else:
        logits = torch.where(normalized, positive.log(), work)
        centered = logits - logits.amax(dim=-1, keepdim=True).detach()
        result = F.softmax(centered / temperature, dim=-1)
    return result.to(alpha_like.dtype)
