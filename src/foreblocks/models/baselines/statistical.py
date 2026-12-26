"""Parameter-free seasonal persistence and fixed-alpha simple smoothing."""

import torch
from torch import nn


class SeasonalNaive(nn.Module):
    """Repeat the last observed season. A period of one gives persistence."""

    def __init__(self, pred_len: int, period: int = 1):
        super().__init__()
        if min(pred_len, period) < 1:
            raise ValueError("pred_len and period must be positive")
        self.period = period
        self.pred_len = pred_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(1) < self.period:
            raise ValueError(
                "Expected [batch, time, channels] containing a full season"
            )
        return x[:, -self.period :].repeat(
            1, (self.pred_len + self.period - 1) // self.period, 1
        )[:, : self.pred_len]


class ETS(nn.Module):
    """ETS(A,N,N) point forecast with first-observation initialization."""

    def __init__(self, pred_len: int, alpha: float = 0.2):
        super().__init__()
        if pred_len < 1 or not 0 < alpha <= 1:
            raise ValueError("Use positive pred_len and alpha in (0, 1]")
        self.alpha = alpha
        self.pred_len = pred_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or not x.size(1):
            raise ValueError("Expected nonempty [batch, time, channels]")
        level = x[:, 0]
        for observation in x[:, 1:].unbind(1):
            level = torch.lerp(level, observation, self.alpha)
        return level.unsqueeze(1).expand(-1, self.pred_len, -1)
