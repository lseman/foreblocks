"""Target-only TiDE for histories without known future covariates."""

from torch import nn

from ._window import WindowModel


class _Residual(nn.Module):
    def __init__(self, n_in, hidden, n_out, dropout):
        super().__init__()
        self.skip = nn.Linear(n_in, n_out)
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_out),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(n_out) if n_out > 1 else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x) + self.skip(x))


class TiDE(WindowModel):
    """Share a dense encoder, temporal decoder and linear skip across channels."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        hidden: int = 64,
        decoder_dim: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__(input_len, pred_len, in_channels)
        if min(hidden, decoder_dim) < 1:
            raise ValueError("hidden and decoder_dim must be positive")
        self.encoder = _Residual(input_len, hidden, hidden, dropout)
        self.decoder = _Residual(hidden, hidden, pred_len * decoder_dim, dropout)
        self.temporal = _Residual(decoder_dim, hidden, 1, dropout)
        self.skip = nn.Linear(input_len, pred_len)

    def forecast(self, x):
        series = x.transpose(1, 2)
        decoded = self.decoder(self.encoder(series)).unflatten(-1, (self.pred_len, -1))
        return (self.temporal(decoded).squeeze(-1) + self.skip(series)).transpose(1, 2)
