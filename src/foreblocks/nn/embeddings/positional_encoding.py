"""foreblocks.nn.embeddings.positional_encoding.

Sinusoidal positional encoding for sequence models.

Implements the fixed sine/cosine positional encoding from "Attention Is All
You Need" with cache support and optional explicit position input. Designed
for transformer-based architectures where positional information must be
injected into token embeddings.

Core API:
- PositionalEncoding: sinusoidal positional encoding with cache

"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        dropout: float = 0.1,
        max_len: int = 10000,
        scale: float = 1.0,
        cache_limit: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.scale = scale
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        self.cache_limit = cache_limit

        self.register_buffer(
            "pe", self._build_table(d_model, max_len), persistent=False
        )
        self._pe_cache: dict[int, torch.Tensor] = {}

    def _apply(self, fn, recurse=True):
        previous_dtype = self.pe.dtype
        super()._apply(fn, recurse=recurse)
        self._pe_cache.clear()
        if self.pe.dtype != previous_dtype:
            self.pe = self._build_table(
                self.d_model, self.pe.size(1), device=self.pe.device,
                dtype=torch.promote_types(self.pe.dtype, torch.float32),
                output_dtype=self.pe.dtype,
            )
        return self

    @staticmethod
    def _build_table(
        D: int,
        T: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        output_dtype: torch.dtype | None = None,
    ):
        positions = torch.arange(T, dtype=dtype, device=device)
        return PositionalEncoding._encode_positions(D, positions, output_dtype).unsqueeze(0)

    @staticmethod
    def _encode_positions(
        D: int, positions: torch.Tensor, output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        device, dtype = positions.device, positions.dtype
        # The final channel of an odd-width embedding is reserved as zero.
        pairs = D // 2
        pe = torch.empty(positions.numel(), D, dtype=output_dtype or dtype, device=device)
        if D % 2:
            pe[:, -1].zero_()
        if pairs == 0:
            return pe
        div = torch.exp(
            torch.arange(0, 2 * pairs, 2, dtype=dtype, device=device)
            * (-math.log(10000.0) / D)
        )
        rows = max(1, (2 << 20) // (pairs * positions.element_size()))
        for start in range(0, positions.numel(), rows):
            end = min(start + rows, positions.numel())
            angles = positions[start:end, None] * div
            pe[start:end, :2 * pairs:2] = angles.sin()
            pe[start:end, 1::2] = angles.cos()
        return pe

    def _ensure_table(self, D: int, T: int, device: torch.device) -> torch.Tensor:
        if self.d_model == D and self.pe.size(1) >= T:
            return self.pe[:, :T].to(device=device)
        cached = self._pe_cache.get(D, None)
        if cached is None or cached.size(1) < T:
            tbl = self._build_table(
                D, max(T, 8), device=device, dtype=torch.promote_types(self.pe.dtype, torch.float32),
                output_dtype=self.pe.dtype,
            )
            if D <= 2048 and self.cache_limit > 0:
                if cached is None and len(self._pe_cache) >= self.cache_limit:
                    self._pe_cache.pop(next(iter(self._pe_cache)))
                self._pe_cache[D] = tbl
            return tbl[:, :T]
        return cached[:, :T].to(device=device)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | int | None = None) -> torch.Tensor:
        B, T, D = x.shape
        device, dtype = x.device, x.dtype

        # Integer offsets in cached decoding describe a contiguous range.
        # Slice directly when that range is resident, avoiding a device max/item.
        if isinstance(pos, int):
            if pos < 0:
                raise IndexError("Position IDs must be nonnegative")
            end = pos + T
            table = self.pe if D == self.d_model and end <= self.pe.size(1) else self._pe_cache.get(D)
            if table is not None and end <= table.size(1) and end <= 2**24:
                pe = table[:, pos:end].to(device=device)
            elif pos == 0 and end <= 2**24:
                pe = self._ensure_table(D, T, device)
            else:
                # The bounds are already known on the host. Encode each row once.
                phase_dtype = torch.promote_types(self.pe.dtype, torch.float32)
                split = max(pos, min(end, 2**24))
                ids = torch.arange(pos, split, device=device, dtype=phase_dtype)
                pe = self._encode_positions(D, ids, self.pe.dtype)
                if split < end:
                    phase_device = "cpu" if device.type == "mps" else device
                    ids = torch.arange(split, end, device=phase_device, dtype=torch.int64)
                    wide = self._encode_positions(D, ids.double(), self.pe.dtype).to(device)
                    pe = torch.cat((pe, wide)) if split > pos else wide
        elif pos is not None:
            pos = pos.broadcast_to((B, T))
            if B > 1 and pos.stride(0) == 0:
                pos = pos[:1]
            if T > 1 and pos.stride(1) == 0:
                pos = pos[:, :1]
            max_idx = int(pos.max().item()) if pos.numel() else -1
            ids = pos.to(device=device, dtype=torch.long)
            cached = self._pe_cache.get(D)
            covered = (D == self.d_model and max_idx < self.pe.size(1)) or (
                cached is not None and max_idx < cached.size(1)
            )
            # Beyond 2**24, consecutive integer positions can round to the same FP32 value.
            wide_positions = max_idx >= 2**24
            if wide_positions or (max_idx + 1 > ids.numel() and not covered):
                if (ids < 0).any():
                    raise IndexError("Position IDs must be nonnegative")
                positions, inverse = ids.unique(return_inverse=True)
                phase_dtype = torch.promote_types(self.pe.dtype, torch.float32)
                values = self._encode_positions(D, positions.to(phase_dtype), self.pe.dtype)
                if wide_positions and phase_dtype != torch.float64:
                    wide = positions >= 2**24
                    # MPS has no FP64 arithmetic. Only transfer the distinct large IDs.
                    phase_device = "cpu" if device.type == "mps" else device
                    precise = positions[wide].to(device=phase_device, dtype=torch.float64)
                    values[wide] = self._encode_positions(D, precise, self.pe.dtype).to(device=device)
                pe = F.embedding(inverse, values)
            else:
                base = self._ensure_table(D, max_idx + 1, device).squeeze(0)
                pe = F.embedding(ids, base)
        else:
            pe = self._ensure_table(D, T, device)

        pe = pe.to(dtype)
        out = x + pe * self.scale
        return self.dropout(out) if self.dropout else out


__all__ = ["PositionalEncoding"]
