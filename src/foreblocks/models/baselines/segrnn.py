"""Segment-level recurrent forecasting with parallel horizon decoding."""

import torch
from torch import nn


class SegRNN(nn.Module):
    """Encode nonoverlapping segments and decode channel and position queries."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        seg_len: int = 8,
        hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if min(input_len, pred_len, in_channels, seg_len, hidden) < 1 or hidden % 2:
            raise ValueError("Use positive dimensions and an even hidden size")
        if input_len % seg_len or pred_len % seg_len:
            raise ValueError("Both input_len and pred_len must be divisible by seg_len")
        self.input_len = input_len
        self.pred_len = pred_len
        self.in_channels = in_channels
        self.seg_len = seg_len
        self.embed = nn.Sequential(nn.Linear(seg_len, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.position = nn.Parameter(torch.randn(pred_len // seg_len, hidden // 2))
        self.channel = nn.Parameter(torch.randn(in_channels, hidden // 2))
        self.readout = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, seg_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.input_len, self.in_channels):
            raise ValueError(f"Expected [batch, {self.input_len}, {self.in_channels}]")
        b, _, c = x.shape
        level = x[:, -1:].detach()
        chunks = (x - level).transpose(1, 2).reshape(b * c, -1, self.seg_len)
        _, state = self.gru(self.embed(chunks))
        steps = self.position.size(0)
        queries = torch.cat(
            (
                self.position.expand(c, -1, -1),
                self.channel[:, None].expand(-1, steps, -1),
            ),
            dim=-1,
        )
        queries = queries.expand(b, -1, -1, -1).reshape(b * c * steps, 1, -1)
        decoded, _ = self.gru(queries, state.repeat_interleave(steps, dim=1))
        return (
            self.readout(decoded).reshape(b, c, self.pred_len).transpose(1, 2) + level
        )
