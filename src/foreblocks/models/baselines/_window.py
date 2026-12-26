"""Shared checks and channel-wise scaling for fixed-window forecasters."""

import torch
from torch import nn


def standardize(x):
    var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=True)
    scale = (var + 1e-5).sqrt()
    return (x - mean) / scale, mean, scale


def restore_channels(y, mean, scale):
    """Restore levels for both point and channel-major quantile projections."""
    shape = y.shape
    grouped = y.unflatten(-1, (mean.size(-1), -1))
    return (grouped * scale.unsqueeze(-1) + mean.unsqueeze(-1)).reshape(shape)


class WindowModel(nn.Module):
    def __init__(self, input_len: int, pred_len: int, in_channels: int):
        super().__init__()
        if min(input_len, pred_len, in_channels) < 1:
            raise ValueError("Window lengths and channel count must be positive")
        self.normalize = True
        self.input_len = input_len
        self.pred_len = pred_len
        self.in_channels = in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.input_len, self.in_channels):
            raise ValueError(
                f"Expected [batch, {self.input_len}, {self.in_channels}], got {tuple(x.shape)}"
            )
        if not self.normalize:
            return self.forecast(x)
        z, mean, scale = standardize(x)
        return self.forecast(z) * scale + mean

    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
