"""foreblocks.nn.embeddings.learnable_positional_encoding.

Learnable absolute positional encoding for sequence models.

Implements learnable position embeddings (BERT/GPT-style) with optional
low-rank factorization for parameter efficiency. Supports multiple
initialization strategies, layer norm integration, and per-head scaling.

Core API:
- LearnablePositionalEncoding: learnable absolute position embeddings

"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnablePositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        initialization: str = "normal",
        scale_strategy: str = "fixed",
        scale_value: float | None = None,
        use_layer_norm: bool = True,
        norm_strategy: str = "pre_add",
        low_rank_dim: int | None = None,
        per_head_scale: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.low_rank_dim = low_rank_dim
        self.norm_strategy = norm_strategy

        if low_rank_dim is None:
            self.pe = nn.Parameter(self._init_pe(initialization, (max_len, d_model)))
        else:
            self.U = nn.Parameter(
                self._init_pe(initialization, (max_len, low_rank_dim))
            )
            self.V = nn.Parameter(
                self._init_pe(initialization, (low_rank_dim, d_model))
            )

        if scale_strategy == "learnable":
            init_scale = math.sqrt(d_model) if scale_value is None else scale_value
            self.scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        elif scale_strategy == "fixed":
            self.register_buffer(
                "scale",
                torch.tensor(math.sqrt(d_model) if scale_value is None else scale_value, dtype=torch.float32),
            )
        else:
            self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

        self.layer_norm = nn.LayerNorm(d_model) if use_layer_norm else None
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

        self.per_head_scale = (
            nn.Parameter(torch.ones(d_model)) if per_head_scale else None
        )

    def _init_pe(self, mode: str, shape: tuple) -> torch.Tensor:
        if mode == "normal":
            return torch.randn(shape) * math.sqrt(2.0 / shape[-1])
        if mode == "uniform":
            bound = math.sqrt(6.0 / shape[-1])
            return torch.empty(shape).uniform_(-bound, bound)
        if mode == "zero":
            return torch.zeros(shape)
        return torch.randn(shape) * 0.02

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor | int | None = None
    ) -> torch.Tensor:
        B, T, _ = x.shape
        device, dtype = x.device, x.dtype

        if positions is None and T > self.max_len:
            raise ValueError(f"Sequence length {T} exceeds positional table length {self.max_len}")
        table = self.pe if self.low_rank_dim is None else self.U
        if positions is None or isinstance(positions, int):
            start = 0 if positions is None else positions
            if B and T and (start < 0 or start + T > self.max_len):
                raise IndexError("Position IDs exceed the learned positional table")
            if B == 0:
                pe = table[:0, None, :]
            else:
                pe = table[start:start + T].unsqueeze(0)
        else:
            positions = positions.broadcast_to((B, T))
            # A shared position schedule needs one lookup and projection.
            if B > 1 and positions.stride(0) == 0:
                positions = positions[:1]
            if T > 1 and positions.stride(1) == 0:
                positions = positions[:, :1]
            pe = F.embedding(positions.to(device=device, dtype=torch.long), table)
        if self.low_rank_dim is not None:
            pe = pe @ self.V

        pe = pe.to(device=device, dtype=dtype)
        if self.per_head_scale is not None:
            pe = pe * self.per_head_scale.to(dtype=dtype, device=device)

        if self.layer_norm and self.norm_strategy == "pre_add":
            x = self.layer_norm(x)

        scale = self.scale.to(dtype=dtype, device=device)
        x = x + pe * scale

        if self.layer_norm and self.norm_strategy == "post_add":
            x = self.layer_norm(x)

        return self.dropout(x) if self.dropout else x


__all__ = ["LearnablePositionalEncoding"]
