"""SOFTS forecasting with STAR pooling and optional historical covariates."""

import torch
from torch import nn
from torch.nn import functional as F

from ._layers.embedding import DataEmbedding_inverted
from ._layers.transformer import Encoder, EncoderLayer
from ._window import WindowModel, standardize


class _STAR(nn.Module):
    def __init__(self, width, core):
        super().__init__()
        self.gen1 = nn.Linear(width, width)
        self.gen2 = nn.Linear(width, core)
        self.gen3 = nn.Linear(width + core, width)
        self.gen4 = nn.Linear(width, width)

    def forward(self, x, *args, **kwargs):
        values = self.gen2(F.gelu(self.gen1(x)))
        weights = values.softmax(dim=1)
        if self.training:
            # Draw one series independently for each core coordinate.
            rows = weights.transpose(1, 2).flatten(0, 1)
            index = torch.multinomial(rows, 1).reshape(x.size(0), 1, -1)
            core = values.gather(1, index)
        else:
            core = (weights * values).sum(dim=1, keepdim=True)
        fused = torch.cat((x, core.expand(-1, x.size(1), -1)), dim=-1)
        return self.gen4(F.gelu(self.gen3(fused))), None


class SOFTS(WindowModel):
    """Aggregate channel tokens into a shared core and redistribute it.

    Historical features are additional series tokens. Only the observed
    target channels are normalized and returned in the prediction.
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        hidden: int = 64,
        core_dim: int = 16,
        depth: int = 2,
        dropout: float = 0.1,
        *,
        d_ff: int | None = None,
        use_norm: bool = True,
        activation: str = "gelu",
    ):
        super().__init__(input_len, pred_len, in_channels)
        if min(hidden, core_dim, depth) < 1 or (d_ff is not None and d_ff < 1):
            raise ValueError("Widths and depth must be positive")
        if activation not in ("gelu", "relu"):
            raise ValueError("Use gelu or relu activation")
        self.normalize = use_norm
        self.enc_embedding = DataEmbedding_inverted(input_len, hidden, dropout=dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    _STAR(hidden, core_dim),
                    hidden,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(depth)
            ]
        )
        self.projection = nn.Linear(hidden, pred_len)

    def forward(
        self, x: torch.Tensor, *, past_features: torch.Tensor | None = None
    ) -> torch.Tensor:
        self._validate(x)
        if past_features is not None and (
            past_features.ndim != 3 or past_features.shape[:2] != x.shape[:2]
        ):
            raise ValueError("Expected past_features aligned with the input window")
        if self.normalize:
            x, mean, scale = standardize(x, detach_scale=False)
        prediction = self.forecast(x, past_features)
        if self.normalize:
            return prediction * scale + mean
        return prediction

    def forecast(self, x, past_features=None):
        encoded, _ = self.encoder(self.enc_embedding(x, past_features))
        return self.projection(encoded[:, : self.in_channels]).transpose(1, 2)
