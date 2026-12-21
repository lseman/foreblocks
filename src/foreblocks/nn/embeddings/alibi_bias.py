"""foreblocks.nn.embeddings.alibi_bias.

ALiBi (Attention with Linear Biases) positional encoding.

Implements ALiBi from Press et al. (2022) — a position-independent
positional encoding that applies a linear distance penalty to attention
scores per head. Compatible with chunked attention and linear attention
backends. Provides length extrapolation without position limit.

Core API:
- ALiBiPositionalBias: ALiBi positional bias layer

"""

from __future__ import annotations

import torch
import torch.nn as nn


class ALiBiPositionalBias(nn.Module):
    def __init__(
        self,
        num_heads: int,
        max_seq_len: int = 4096,
        slopes: list[float] | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len

        if slopes is None:
            # Standard ALiBi slopes: 2^(-8*h/H)
            slopes = [2.0 ** (-(8 + h) / num_heads) for h in range(num_heads)]
        self.register_buffer(
            "slopes",
            torch.tensor(slopes, dtype=torch.float32).view(1, num_heads, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "bias_buffer",
            torch.empty(0, 0, 0, 0),  # lazily allocated
            persistent=False,
        )

        self._cached_slopes = None

    def _apply(self, fn, recurse=True):
        # Rebuild derived biases after dtype/device moves from the current slopes.
        self._cached_slopes = None
        self.bias_buffer = self.bias_buffer.new_empty(0, 0, 0, 0)
        return super()._apply(fn, recurse=recurse)

    def _get_bias(self, seqlen_q: int, seqlen_k: int, device: torch.device) -> torch.Tensor:
        cached = self.bias_buffer
        cacheable = not self.slopes.requires_grad and not self.slopes.is_inference()
        source = self._cached_slopes
        if (
            cacheable and source is not None
            and source[0] is self.slopes and source[1] == self.slopes._version
            and cached.numel() > 0
            and cached.shape[-2] >= seqlen_q
            and cached.shape[-1] >= seqlen_k
            and cached.device == device
        ):
            return cached[:, :, :seqlen_q, :seqlen_k]

        # Attention may reuse this buffer for backward after inference.
        grad_enabled = torch.is_grad_enabled()
        with torch.inference_mode(False), torch.set_grad_enabled(grad_enabled):
            work_dtype = torch.promote_types(self.slopes.dtype, torch.float32)
            q = torch.arange(seqlen_q, device=device, dtype=work_dtype)
            k = torch.arange(seqlen_k, device=device, dtype=work_dtype)
            bias = self._distance_bias(q.unsqueeze(0), k)
            # Keep occasional long-context requests out of per-layer cache storage.
            if cacheable and bias.numel() * bias.element_size() <= 4 << 20:
                self.bias_buffer = bias
                self._cached_slopes = (self.slopes, self.slopes._version)
            return bias

    def _distance_bias(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        batch, length = q.shape
        dtype = torch.promote_types(self.slopes.dtype, torch.float32)
        slopes = -self.slopes.to(q.device)
        row_bytes = batch * k.numel() * max(q.element_size(), k.element_size(), dtype.itemsize)
        rows = max(1, (2 << 20) // max(1, row_bytes))
        if length <= rows or slopes.requires_grad or q.requires_grad:
            distance = (q[..., None] - k).abs_().to(dtype)
            return slopes * distance[:, None]

        bias = torch.empty(batch, self.num_heads, length, k.numel(), device=q.device, dtype=dtype)
        for start in range(0, length, rows):
            stop = min(start + rows, length)
            distance = (q[:, start:stop, None] - k).abs_().to(dtype)
            torch.mul(slopes, distance[:, None], out=bias[:, :, start:stop])
            del distance
        return bias

    def forward(
        self,
        seqlen_q: int,
        seqlen_k: int,
        device: torch.device | None = None,
        *,
        query_offset: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        if device is None:
            device = self.slopes.device
        else:
            device = torch.device(device)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
        if query_offset is not None:
            q = torch.as_tensor(query_offset, device=device)
            if q.ndim == 0:
                q = q.reshape(1)
            if q.ndim == 1:
                q = q[:, None] + torch.arange(seqlen_q, device=device)
            elif q.ndim != 2 or q.size(1) != seqlen_q:
                raise ValueError("query_offset must be scalar, [batch], or [batch, seqlen_q]")
            k = torch.arange(seqlen_k, device=device)
            return self._distance_bias(q, k)
        return self._get_bias(seqlen_q, seqlen_k, device)

    def extra_repr(self) -> str:
        return (
            f"num_heads={self.num_heads}, max_seq_len={self.max_seq_len}, "
            f"slopes={self.slopes.squeeze().tolist()}"
        )
