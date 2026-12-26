"""Forecasting components adapted from THUML layers/AutoCorrelation.py. See package license."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoCorrelation(nn.Module):
    """
    AutoCorrelation Mechanism with the following two phases:
    (1) period-based dependencies discovery
    (2) time delay aggregation
    This block can replace the self-attention family mechanism seamlessly.
    """

    def __init__(
        self,
        mask_flag=True,
        factor=1,
        scale=None,
        attention_dropout=0.1,
        output_attention=False,
    ):
        super().__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        length = queries.size(1)
        # Compare lags on the query time grid, padding shorter memories with zeros.
        if keys.size(1) < length:
            padding = (0, 0, 0, 0, 0, length - keys.size(1))
            keys = F.pad(keys, padding)
            values = F.pad(values, padding)
        q = queries.permute(0, 2, 3, 1)
        k = keys[:, :length].permute(0, 2, 3, 1)
        v = values[:, :length].permute(0, 2, 3, 1)
        corr = torch.fft.irfft(torch.fft.rfft(q) * torch.fft.rfft(k).conj(), n=length)
        scores = corr.mean(1).mean(1)
        count = min(length, max(1, int(self.factor * math.log(length))))
        if self.training:
            # The training pass shares lag selection across the minibatch.
            delay = scores.mean(0).topk(count).indices.expand(len(scores), -1)
        else:
            delay = scores.topk(count).indices
        weights = scores.gather(1, delay).softmax(-1)
        grid = torch.arange(length, device=v.device)
        total = torch.zeros_like(v)
        for offset, weight in zip(delay.unbind(1), weights.unbind(1), strict=True):
            index = (grid + offset[:, None]) % length
            shifted = v.gather(-1, index[:, None, None, :].expand_as(v))
            total = total + shifted * weight[:, None, None, None]
        return total.permute(0, 3, 1, 2).contiguous(), None


class AutoCorrelationLayer(nn.Module):
    def __init__(self, correlation, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or d_model // n_heads
        d_values = d_values or d_model // n_heads
        self.inner_correlation = correlation
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        out, attn = self.inner_correlation(queries, keys, values, attn_mask)
        out = out.view(B, L, -1)
        return (self.out_projection(out), attn)
