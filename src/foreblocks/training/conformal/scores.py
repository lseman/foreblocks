"""Tensor shape, quantile, weighting and residual buffer operations."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _to_tensor(x, device: str) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return torch.tensor(x, dtype=torch.float32, device=device)


def _ensure_3d_pred(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return x[:, None, None]
    if x.ndim == 2:
        return x[:, :, None]
    if x.ndim == 3:
        return x
    raise ValueError(
        f"Expected preds with ndim in {{1,2,3}}, got {x.ndim} and shape {tuple(x.shape)}"
    )


def _ensure_3d_y(y: torch.Tensor, like_pred: torch.Tensor) -> torch.Tensor:
    y3 = _ensure_3d_pred(y)
    # Broadcast D if needed and safe:
    if y3.shape[2] == 1 and like_pred.shape[2] > 1:
        y3 = y3.expand(y3.shape[0], y3.shape[1], like_pred.shape[2])
    return y3


def _softmax_if_logits(z: torch.Tensor) -> torch.Tensor:
    if z.ndim != 2:
        raise ValueError(f"Expected [N,K] state/features, got {tuple(z.shape)}")
    row_sum = z.sum(dim=1, keepdim=True)
    if (z.min() < 0) or (z.max() > 1) or (torch.mean(torch.abs(row_sum - 1.0)) > 1e-2):
        return torch.softmax(z, dim=1)
    return z


def _conformal_quantile_level(n: int, alpha: float) -> float:
    return min(1.0, float(np.ceil((n + 1) * (1 - alpha)) / n))


def _finite_q_level(n: int, q: float) -> float:
    return min(1.0, float(np.ceil((n + 1) * q) / n))


def _exact_quantile_higher(
    values: torch.Tensor, q: float, dim: int = 0
) -> torch.Tensor:
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be in [0,1]")
    v = values
    if dim != 0:
        v = v.transpose(0, dim)
    n = v.shape[0]
    idx = int(np.ceil(q * n) - 1)
    idx = max(0, min(n - 1, idx))
    v_sorted, _ = torch.sort(v, dim=0)
    out = v_sorted[idx]
    return out


def _exact_quantile_higher_np(
    values: np.ndarray, q: float, axis: int = 0
) -> np.ndarray:
    if not (0.0 <= q <= 1.0):
        raise ValueError("q must be in [0,1]")
    v = np.asarray(values)
    if axis != 0:
        v = np.moveaxis(v, axis, 0)
    n = v.shape[0]
    idx = int(np.ceil(q * n) - 1)
    idx = max(0, min(n - 1, idx))
    v_sorted = np.sort(v, axis=0)
    return v_sorted[idx]


def weighted_quantile(
    values: torch.Tensor, q: float, weights: torch.Tensor | None, dim: int = 0
) -> torch.Tensor:
    if weights is None:
        return _exact_quantile_higher(values, q, dim=dim)

    v = values.transpose(0, dim)
    w = weights.transpose(0, dim)
    K = v.shape[0]
    batch = int(np.prod(v.shape[1:])) if v.ndim > 1 else 1

    v2 = v.reshape(K, batch)
    w2 = w.reshape(K, batch).clamp_min(0.0)

    idx = torch.argsort(v2, dim=0)
    v_sorted = torch.gather(v2, 0, idx)
    w_sorted = torch.gather(w2, 0, idx)

    w_sum = w_sorted.sum(dim=0, keepdim=True).clamp_min(1e-12)
    w_norm = w_sorted / w_sum

    cdf = torch.cumsum(w_norm, dim=0) - 0.5 * w_norm

    ge = cdf >= q
    pos = ge.float().argmax(dim=0)
    pos = torch.where(ge.any(dim=0), pos, torch.full_like(pos, K - 1))

    out = v_sorted[pos, torch.arange(batch, device=v_sorted.device)]
    out = out.reshape(v.shape[1:])
    return out


def _pairwise_attention_weights(
    attn: nn.Module, z_test: torch.Tensor, z_cal: torch.Tensor, tau: float = 1.0
) -> torch.Tensor:
    B, Fdim = z_test.shape
    T = z_cal.shape[0]
    zt = z_test[:, None, :].expand(B, T, Fdim)
    zc = z_cal[None, :, :].expand(B, T, Fdim)
    pair = torch.cat([zt, zc], dim=-1)
    logits = attn(pair).squeeze(-1)
    logits = logits / max(tau, 1e-8)
    return torch.softmax(logits, dim=1)


def _make_oob_mask_from_boot_indices(
    boot_indices: torch.Tensor, N: int
) -> torch.Tensor:
    B = boot_indices.shape[0]
    oob = torch.ones((B, N), dtype=torch.bool, device=boot_indices.device)
    for b in range(B):
        oob[b, boot_indices[b]] = False
    return oob


def _rolling_clip(t: torch.Tensor, maxlen: int) -> torch.Tensor:
    if t.shape[0] <= maxlen:
        return t
    return t[-maxlen:]
