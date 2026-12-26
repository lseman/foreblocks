"""MultiPatchFormer forecasting adapted from THUML. See package license."""

import torch
from torch import nn

from ._layers.attention import AttentionLayer, FullAttention
from ._window import standardize
from .base import Forecast


class _Encoder(nn.Module):
    def __init__(self, cfg, channel=False):
        super().__init__()
        width = cfg.d_model
        self.conv = nn.Conv1d(width, width, 1) if channel else None
        self.attention = AttentionLayer(
            FullAttention(mask_flag=True), width, cfg.n_heads
        )
        self.ff = nn.Sequential(
            nn.Linear(width, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, width)
        )
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        kv = x if self.conv is None else self.conv(x.mT).mT
        update, _ = self.attention(x, kv, kv, attn_mask=None)
        x = self.norm1(x + self.dropout(update))
        return self.norm2(x + self.dropout(self.ff(x)))


class MultiPatchFormer(Forecast):
    """Four convolutional patch scales, causal temporal and channel attention, eight forecast chunks."""

    def _build(self, cfg):
        scales = ((8, 8, 0), (16, 8, 8), (24, 7, 7), (32, 6, 6))
        counts = {
            (cfg.seq_len + pad - width) // stride + 1 for width, stride, pad in scales
        }
        if len(counts) != 1 or min(counts) < 1:
            raise ValueError(
                "MultiPatchFormer requires aligned patch counts across scales (use seq_len=96)"
            )
        if cfg.d_model % 4 or cfg.pred_len < 8:
            raise ValueError("Use d_model divisible by four and pred_len >= 8")
        count = counts.pop()
        self.scales = nn.ModuleList(
            nn.Sequential(
                nn.ReplicationPad1d((0, pad)),
                nn.Conv1d(1, cfg.d_model // 4, width, stride=stride),
            )
            for width, stride, pad in scales
        )
        # The exponent uses twice the even feature index in this architecture.
        angle = torch.arange(count)[:, None] / (
            10000.0 ** (torch.arange(0, cfg.d_model, 2) * 2 / cfg.d_model)
        )
        self.register_buffer(
            "pe", torch.stack((angle.sin(), angle.cos()), -1).flatten(1)[None]
        )
        self.temporal = nn.Sequential(*[_Encoder(cfg) for _ in range(cfg.e_layers)])
        self.embedding_channel = nn.Conv1d(count * cfg.d_model, cfg.d_model, 1)
        self.channel = _Encoder(cfg, channel=True)
        chunk, remainder = divmod(cfg.pred_len, 8)
        self.heads = nn.ModuleList(
            nn.Linear(cfg.d_model + i * chunk, chunk + (remainder if i == 7 else 0))
            for i in range(8)
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        normalized, mean, scale = standardize(x_enc, detach_scale=False)
        rows = normalized.mT.flatten(0, 1)[:, None]
        tokens = torch.cat([layer(rows) for layer in self.scales], dim=1).mT
        encoded = self.temporal(tokens + self.pe.to(tokens.dtype))
        channels = encoded.reshape(len(x_enc), self.config.enc_in, -1)
        context = self.channel(self.embedding_channel(channels.mT).mT)
        outputs = []
        for head in self.heads:
            outputs.append(head(torch.cat([context, *outputs], dim=-1)))
        return torch.cat(outputs, dim=-1).mT * scale + mean
