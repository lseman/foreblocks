"""SOFTS with stochastic pooling during training and weighted pooling at inference."""

import torch
from torch import nn

from ._window import WindowModel


class _STAR(nn.Module):
    def __init__(self, width, core, dropout):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, core)
        )
        self.fuse = nn.Sequential(
            nn.Linear(width + core, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
        )
        self.out = nn.LayerNorm(width)

    def forward(self, x):
        values = self.encode(x)
        weights = values.softmax(dim=1)
        if self.training:
            # Draw one series independently for each core coordinate.
            rows = weights.transpose(1, 2).flatten(0, 1)
            index = torch.multinomial(rows, 1).reshape(x.size(0), 1, -1)
            core = values.gather(1, index)
        else:
            core = (weights * values).sum(dim=1, keepdim=True)
        fused = self.fuse(torch.cat((x, core.expand(-1, x.size(1), -1)), dim=-1))
        x = self.norm(x + fused)
        return self.out(x + self.ff(x))


class SOFTS(WindowModel):
    """Aggregate channel tokens into a shared core and redistribute it."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        hidden: int = 64,
        core_dim: int = 16,
        depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__(input_len, pred_len, in_channels)
        if min(hidden, core_dim, depth) < 1:
            raise ValueError("hidden, core_dim and depth must be positive")
        self.net = nn.Sequential(
            nn.Linear(input_len, hidden),
            *[_STAR(hidden, core_dim, dropout) for _ in range(depth)],
            nn.Linear(hidden, pred_len),
        )

    def forecast(self, x):
        return self.net(x.transpose(1, 2)).transpose(1, 2)
