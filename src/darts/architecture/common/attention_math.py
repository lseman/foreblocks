"""Tensor helpers shared by DARTS attention implementations."""

from __future__ import annotations

import math
from functools import lru_cache

import torch

__all__ = [
    "_make_alibi_slopes",
    "_alibi_relative_bias",
    "_causal_mask",
    "_sinusoidal_features",
    "_seasonal_relative_bias",
]


def _biased_kernel_weights(scores, bias, causal_mask=None):
    logits = scores.clamp_min(1e-12).log()
    if bias.dtype == torch.bool:
        logits = logits.masked_fill(~bias, -torch.inf)
    else:
        logits = logits + bias.to(logits.dtype)
    if causal_mask is not None:
        logits = logits.masked_fill(causal_mask, -torch.inf)
    empty = logits.isneginf().all(dim=-1, keepdim=True)
    return logits.masked_fill(empty, 0).softmax(dim=-1).masked_fill(empty, 0)


def _probsparse_top_queries(q, sampled_keys, count):
    """Rank queries with a bounded temporary score matrix."""
    dtype = torch.promote_types(q.dtype, torch.float32)
    keys = sampled_keys.to(dtype).transpose(-1, -2)
    # The query cast and its matmul output can coexist. For wide FP16/BF16
    # heads the cast can be the larger of these two temporary tensors.
    cast_width = q.size(-1) if q.dtype != dtype else 0
    row_bytes = math.prod(q.shape[:2]) * (cast_width + keys.size(-1)) * keys.element_size()
    block = max(1, (8 << 20) // max(1, row_bytes))

    def rank(queries):
        scores = queries.to(dtype) @ keys
        return scores.amax(dim=-1) - scores.mean(dim=-1)

    if q.size(2) <= block:
        ranks = rank(q)
    else:
        ranks = q.new_empty(q.shape[:3], dtype=dtype)
        for start in range(0, q.size(2), block):
            ranks[:, :, start:start + block] = rank(q[:, :, start:start + block])
    return ranks.topk(count, dim=-1).indices


def _scale_probsparse_values(values: torch.Tensor):
    """Leave room for the source-length accumulation in means and online softmax."""
    if values.dtype == torch.float16 or values.size(2) < 2:
        return values, None
    divisor = 2 ** (values.size(2) - 1).bit_length()
    peak = values.detach().abs().amax(dim=2, keepdim=True)
    scale = torch.where(peak >= torch.finfo(values.dtype).max / divisor, divisor, 1).to(values.dtype)
    return values / scale, scale


def _cosine_unit_vector(vector: torch.Tensor) -> torch.Tensor:
    work = vector.to(torch.promote_types(vector.dtype, torch.float32))
    # Rescale before squaring so finite BF16/FP32 inputs retain their direction.
    # The scale cancels in normalization and is constant in the epsilon region.
    if vector.dtype == torch.float16:
        norm = torch.linalg.vector_norm(work, dim=-1, keepdim=True)
        zero = norm == 0
    else:
        peak = work.detach().abs().amax(dim=-1, keepdim=True)
        work = work / peak.clamp_min(1)
        norm = torch.linalg.vector_norm(work, dim=-1, keepdim=True)
        zero = peak == 0
    # A zero vector has no direction. Choose a zero derivative there, so
    # a mixed-precision backward pass cannot amplify it by 1 / eps.
    direction = work / norm.clamp_min(1e-12)
    return torch.where(zero, 0.0, direction)


def _make_alibi_slopes(num_heads: int) -> torch.Tensor:
    """Canonical ALiBi slopes from Press et al. (2021): 1 / 2^(8 i / H)."""
    num_heads = max(1, int(num_heads))

    # For non-power-of-two head counts, fall back to interpolated slopes
    # (same recipe as the reference ALiBi implementation).
    def _pow2_slopes(n: int) -> list[float]:
        start = 2.0 ** (-8.0 / n)
        return [start ** (i + 1) for i in range(n)]

    if math.log2(num_heads).is_integer():
        slopes = _pow2_slopes(num_heads)
    else:
        closest = 2 ** int(math.floor(math.log2(num_heads)))
        slopes = _pow2_slopes(closest)
        extra = _pow2_slopes(2 * closest)[0::2][: num_heads - closest]
        slopes = slopes + extra
    return torch.tensor(slopes, dtype=torch.float32)


def _alibi_relative_bias(slopes, query_len, key_len, *, device, dtype, query_rows=None, lag_offset=0):
    work_dtype = torch.promote_types(dtype, torch.float32)
    if query_len == 0 or key_len == 0:
        shape = (1, slopes.numel(), query_len) if query_rows is None else query_rows.shape
        return slopes.to(device=device, dtype=dtype).view(1, -1, 1, 1).expand(*shape, key_len)
    lags = torch.arange(1 - query_len + lag_offset, key_len + lag_offset, device=device, dtype=work_dtype)
    table = -slopes.to(device=device, dtype=work_dtype)[:, None] * lags.abs()
    return _expand_lag_table(table.to(dtype), key_len, query_rows)


def _expand_lag_table(table: torch.Tensor, key_len: int, query_rows=None) -> torch.Tensor:
    """Map ascending key-minus-query lags to a [1, heads, queries, keys] bias."""
    windows = table.unfold(-1, key_len, 1)
    if query_rows is None:
        return windows.flip((1,)).unsqueeze(0)
    heads = torch.arange(table.size(0), device=table.device)[None, :, None]
    if table.requires_grad:
        # Index the table directly to keep its gradient proportional to lag count.
        keys = torch.arange(key_len, device=table.device)
        offsets = (windows.size(1) - 1 - query_rows).unsqueeze(-1) + keys
        return table[heads.unsqueeze(-1), offsets]
    return windows[heads, windows.size(1) - 1 - query_rows]


def _select_bias_rows(bias, rows, key_len):
    """Select per-head query rows while preserving broadcast dimensions in backward."""
    batch, heads, _ = rows.shape
    bias = bias.reshape((1,) * (4 - bias.ndim) + bias.shape)
    batches = torch.arange(batch, device=rows.device)[:, None, None] if bias.size(0) != 1 else 0
    head_ids = torch.arange(heads, device=rows.device)[None, :, None] if bias.size(1) != 1 else 0
    query_ids = rows if bias.size(2) != 1 else torch.zeros_like(rows)
    return bias[batches, head_ids, query_ids].expand(*rows.shape, key_len)


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Reuse causal masks up to 4 MiB per device. Larger requests are transient."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    mask = _causal_mask_cache.get(device)
    if mask is None or mask.size(0) < seq_len:
        capacity = seq_len
        if mask is not None and seq_len <= 2048:
            capacity = min(2048, max(seq_len, 2 * mask.size(0)))
        # A mask created during inference must also be saveable for backward.
        with torch.inference_mode(False):
            positions = torch.arange(capacity, device=device)
            mask = positions[None, :] > positions[:, None]
        if capacity <= 2048:
            _causal_mask_cache[device] = mask
    return mask[:seq_len, :seq_len]


_causal_mask_cache: dict[torch.device, torch.Tensor] = {}


def _sinusoidal_features(
    seq_len: int,
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> torch.Tensor:
    seq_len = int(max(0, seq_len))
    dim = int(max(1, dim))
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    # Bound retained storage while reusing typical forecasting windows.
    if seq_len * dim * dtype.itemsize <= 2 << 20:
        return _cached_sinusoidal_features(seq_len, dim, device, dtype, base)
    return _build_sinusoidal_features(seq_len, dim, device, dtype, base)


@lru_cache(maxsize=4)
def _cached_sinusoidal_features(seq_len, dim, device, dtype, base):
    # Position tables can be saved for the learned scale's backward pass.
    with torch.inference_mode(False):
        return _build_sinusoidal_features(seq_len, dim, device, dtype, base)


def _build_sinusoidal_features(seq_len, dim, device, dtype, base):
    half = max(1, dim // 2)
    work_dtype = torch.float32 if device.type == "mps" else torch.float64
    frequencies = torch.arange(half, device=device, dtype=work_dtype)
    frequencies = (frequencies * (-math.log(base) / half)).exp()
    features = torch.empty(seq_len, dim, device=device, dtype=dtype)
    if dim > 2 * half:
        features[:, -1].zero_()
    # Bound the angle and trigonometric temporaries for long contexts.
    rows = max(1, (2 << 20) // (half * work_dtype.itemsize))
    for start in range(0, seq_len, rows):
        end = min(start + rows, seq_len)
        position = torch.arange(start, end, device=device, dtype=work_dtype)
        angles = position[:, None] * frequencies
        features[start:end, :half] = angles.sin()
        if dim > 1:
            features[start:end, half:2 * half] = angles.cos()
    return features


def _add_sinusoidal_positions(q, k, scale):
    """Apply one shared position table to query and key prefixes."""
    q_len, k_len = q.size(-2), k.size(-2)
    features = _sinusoidal_features(
        max(q_len, k_len), q.size(-1), device=q.device, dtype=q.dtype
    )
    positions = scale.to(dtype=q.dtype) * features
    return q + positions[:q_len], k + positions[:k_len]


@lru_cache(maxsize=32)
def _seasonal_cycle(num_heads, device, dtype):
    # All five periods divide 48. Build one cycle in double precision so
    # long sequence offsets never enter the trigonometric argument.
    with torch.inference_mode(False):
        phase = torch.arange(48, dtype=torch.float64)
        periods = phase.new_tensor([4, 8, 16, 24, 48])
        wave = (2 * torch.pi * phase[:, None] / periods).cos().mean(-1)
        slopes = _make_alibi_slopes(num_heads).double()
        return (0.1 * slopes[:, None] * wave).to(device=device, dtype=dtype)


def _seasonal_lag_bias(num_heads, lags, dtype):
    return _seasonal_cycle(num_heads, lags.device, dtype)[:, lags.remainder(48)]


def _seasonal_relative_bias(
    query_len: int,
    key_len: int,
    num_heads: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    query_rows=None,
    lag_offset=0,
) -> torch.Tensor:
    if query_len == 0 or key_len == 0:
        shape = (1, num_heads, query_len) if query_rows is None else query_rows.shape
        return torch.empty(*shape, key_len, device=device, dtype=dtype)
    lags = torch.arange(1 - query_len + lag_offset, key_len + lag_offset, device=device)
    table = _seasonal_lag_bias(num_heads, lags, dtype)
    return _expand_lag_table(table, key_len, query_rows)
