"""Forecasting components adapted from THUML layers/StandardNorm.py. See package license."""

import torch
import torch.nn as nn


class Normalize(nn.Module):
    """Keep window statistics local to the current forecast."""

    def __init__(self, channels, non_norm=False):
        super().__init__()
        self.non_norm = non_norm
        self.eps = 1e-5
        self.affine_weight = nn.Parameter(torch.ones(channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        if self.non_norm:
            return x, None
        mean = x.mean(1, keepdim=True).detach()
        scale = (x.var(1, keepdim=True, correction=0) + self.eps).sqrt().detach()
        return (x - mean) / scale * self.affine_weight + self.affine_bias, (mean, scale)

    def restore(self, x, stats):
        if stats is None:
            return x
        mean, scale = stats
        return (x - self.affine_bias) / (
            self.affine_weight + self.eps**2
        ) * scale + mean
