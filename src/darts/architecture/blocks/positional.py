"""Positional encodings: RotaryPositionalEncoding, PositionalEncoding."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.tensors import architecture_weights

__all__ = ["RotaryPositionalEncoding", "PositionalEncoding"]


class RotaryPositionalEncoding(nn.Module):
    """Rotary positional encoding with odd-dim support and per-device dynamic caches."""

    def __init__(self, dim: int, max_seq_len: int = 1024, base: float = 500000.0):
        super().__init__()
        self.dim = int(dim)
        self.rotary_dim = int(self.dim - (self.dim % 2))
        self.max_seq_len = int(max_seq_len) * 2
        self.base = float(base)

        # Integer indices survive module.half() and module.bfloat16() exactly.
        self.register_buffer(
            "_frequency_indices", torch.arange(0, self.rotary_dim, 2), persistent=False
        )

        self._device_cache: dict[str, dict[str, torch.Tensor]] = {}
        self._init_cache(self.max_seq_len)

    def _apply(self, fn, recurse=True):
        # Device and dtype conversions visit buffers but not the expanded tables.
        self._device_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _cache_key(self, device: torch.device) -> str:
        if device.type == "cuda":
            index = (
                torch.cuda.current_device() if device.index is None else device.index
            )
            return f"cuda:{index}"
        return device.type

    def _compute_chunk(
        self,
        start: int,
        end: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rotary_dim == 0:
            empty = torch.zeros(end - start, 0, device=device, dtype=dtype)
            return empty, empty

        t = torch.arange(start, end, device=device, dtype=dtype)
        indices = self._frequency_indices.to(device=device, dtype=dtype)
        inv_freq = 1.0 / (self.base ** (indices / self.rotary_dim))
        freqs = t[:, None] * inv_freq
        cos = freqs.cos()
        sin = freqs.sin()
        return cos, sin

    @torch.inference_mode(False)
    def _init_cache(self, max_len: int) -> None:
        cos, sin = self._compute_chunk(0, int(max_len), self._frequency_indices.device)
        self.register_buffer("cached_cos", cos, persistent=False)
        self.register_buffer("cached_sin", sin, persistent=False)
        key = self._cache_key(self._frequency_indices.device)
        self._device_cache[key] = {"cos": self.cached_cos, "sin": self.cached_sin}

    def _ensure_cache(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = self._cache_key(device)

        if key not in self._device_cache:
            with torch.inference_mode(False):
                dtype = torch.promote_types(self.cached_cos.dtype, torch.float32)
                base_cos, base_sin = self._compute_chunk(
                    0, self.max_seq_len, device, dtype
                )
            self._device_cache[key] = {"cos": base_cos, "sin": base_sin}

        cache = self._device_cache[key]
        cos = cache["cos"]
        sin = cache["sin"]
        cached_len = int(cos.size(0))

        if seq_len > cached_len:
            new_len = max(seq_len, cached_len * 2)
            with torch.inference_mode(False):
                add_cos, add_sin = self._compute_chunk(
                    cached_len, new_len, device, cos.dtype
                )
                cos = torch.cat([cos, add_cos], dim=0)
                sin = torch.cat([sin, add_sin], dim=0)
            cache["cos"] = cos
            cache["sin"] = sin

        return cache["cos"][:seq_len], cache["sin"][:seq_len]

    def forward(
        self, seq_len: int, device: torch.device = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if device is None:
            device = self._frequency_indices.device
        return self._ensure_cache(int(seq_len), device)

    def apply_rotary_pos_emb(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply RoPE to the largest even sub-dimension and passthrough any tail dims."""
        seq_len = x.size(-2)
        head_dim = x.size(-1)
        rotary_dim = min(self.rotary_dim, head_dim - (head_dim % 2))
        if rotary_dim <= 0:
            return x

        half = rotary_dim // 2
        cos = cos[:seq_len, :half].reshape(1, 1, seq_len, half).to(dtype=x.dtype)
        sin = sin[:seq_len, :half].reshape(1, 1, seq_len, half).to(dtype=x.dtype)

        x_rot = x[..., :rotary_dim]
        x_even = x_rot[..., :half]
        x_odd = x_rot[..., half:rotary_dim]
        rotated = torch.cat(
            [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos], dim=-1
        )

        if rotary_dim < head_dim:
            return torch.cat([rotated, x[..., rotary_dim:]], dim=-1)
        return rotated

    def apply_pair(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rotary_dim == 0:
            return q, k
        cos, sin = self.get_embeddings_for_length(max(q.size(-2), k.size(-2)), q.device)
        if q.dtype == k.dtype:
            cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        return self.apply_rotary_pos_emb(q, cos, sin), self.apply_rotary_pos_emb(
            k, cos, sin
        )

    def get_embeddings_for_length(
        self, seq_len: int, device: torch.device = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(seq_len, device)


class PositionalEncoding(nn.Module):
    """Optimized positional encoding"""

    def __init__(self, d_model: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        self.d_model = d_model

        if d_model % 2 != 0:
            raise ValueError(f"d_model {d_model} must be even for positional encoding")

        self.base = base
        table = self._compute_extended_pe(max_len, None, torch.float32)
        self.register_buffer("pe", table, persistent=False)

    def _apply(self, fn, recurse=True):
        previous_dtype = self.pe.dtype
        super()._apply(fn, recurse=recurse)
        if self.pe.dtype != previous_dtype:
            # Rebuild from FP32 to avoid carrying rounding from a previous dtype.
            self.pe = self._compute_extended_pe(
                self.pe.size(1), self.pe.device, self.pe.dtype
            )
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            pe_extended = self._compute_extended_pe(seq_len, x.device, x.dtype)
            return x + pe_extended[:, :seq_len]
        pe_slice = self.pe[:, :seq_len]
        if pe_slice.device != x.device or pe_slice.dtype != x.dtype:
            pe_slice = pe_slice.to(device=x.device, dtype=x.dtype)
        return x + pe_slice

    def _compute_extended_pe(
        self, seq_len: int, device: torch.device | None, dtype: torch.dtype
    ) -> torch.Tensor:
        pe = torch.zeros(seq_len, self.d_model, device=device, dtype=torch.float32)
        position = torch.arange(
            0, seq_len, dtype=torch.float32, device=device
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device)
            * -(math.log(self.base) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0).to(dtype)

    def extend_max_len(self, new_max_len: int):
        if new_max_len > self.pe.size(1):
            device = self.pe.device
            dtype = self.pe.dtype
            new_pe = self._compute_extended_pe(new_max_len, device, dtype)
            self.register_buffer("pe", new_pe, persistent=False)


class PositionRouting(nn.Module):
    """Search and freeze positional choices for self and cross attention."""

    def set_temperature(self, temperature: float) -> None:
        self.temperature = max(float(temperature), 1e-3)

    def set_variant_gdas(self, enabled: bool) -> None:
        self.variant_gdas = bool(enabled)

    def _position_mix_weights(self, tau=None, hard=None) -> torch.Tensor:
        """Soft (differentiable) weights over POSITION_MODES.

        When searchable + training, use Gumbel-Softmax (hard when
        ``variant_gdas`` is set, with straight-through gradient) so
        ``position_alphas`` receives gradient signal. When not searchable,
        returns a one-hot vector on ``self.position_mode``.
        """
        if not self.position_searchable or not hasattr(self, "position_alphas"):
            return self.get_position_mode_probs()
        tau = max(float(self.temperature if tau is None else tau), 1e-3)
        return architecture_weights(
            self.position_alphas,
            tau,
            sample=self.training,
            hard=self.variant_gdas if hard is None else hard,
        )

    def get_position_mode_probs(self) -> torch.Tensor:
        if self.position_searchable and hasattr(self, "position_alphas"):
            return F.softmax(self.position_alphas.detach(), dim=0)
        ref = next(self.parameters())
        probs = ref.new_zeros(len(self.POSITION_MODES))
        resolved = (
            self.position_mode if self.position_mode in self.POSITION_MODES else "rope"
        )
        probs[self.POSITION_MODES.index(resolved)] = 1.0
        return probs

    def resolve_position_mode(self) -> str:
        if self.position_searchable:
            return self.POSITION_MODES[int(self.position_alphas.argmax().item())]
        return self.position_mode

    def freeze_position_mode(self, position_mode: str) -> None:
        resolved = str(position_mode).lower()
        self.position_mode = resolved if resolved in self.POSITION_MODES else "rope"
        self.position_searchable = False
        if hasattr(self, "position_alphas"):
            del self.position_alphas
