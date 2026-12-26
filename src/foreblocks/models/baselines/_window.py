"""Shared checks and channel-wise scaling for fixed-window forecasters."""

import torch
from torch import nn


def standardize(x, *, detach_scale=True):
    mean = x.mean(dim=1, keepdim=True).detach()
    centered = x - mean
    scale = (centered.var(dim=1, correction=0, keepdim=True) + 1e-5).sqrt()
    if detach_scale:
        scale = scale.detach()
    return centered / scale, mean, scale


class WindowModel(nn.Module):
    def __init__(self, input_len: int, pred_len: int, in_channels: int):
        super().__init__()
        if min(input_len, pred_len, in_channels) < 1:
            raise ValueError("Window lengths and channel count must be positive")
        self.normalize = True
        self.input_len = input_len
        self.pred_len = pred_len
        self.in_channels = in_channels

    def _validate(self, x: torch.Tensor) -> None:
        if x.ndim != 3 or x.shape[1:] != (self.input_len, self.in_channels):
            raise ValueError(
                f"Expected [batch, {self.input_len}, {self.in_channels}], got {tuple(x.shape)}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate(x)
        if not self.normalize:
            return self.forecast(x)
        z, mean, scale = standardize(x)
        return self.forecast(z) * scale + mean

    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
