"""Google TSMixer basic model with LayerNorm over the time and channel axes."""

from torch import nn

from ._window import WindowModel


class _Mixer(nn.Module):
    def __init__(self, length, channels, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm((length, channels), eps=1e-3)
        self.time = nn.Sequential(
            nn.Linear(length, length), nn.ReLU(), nn.Dropout(dropout)
        )
        self.features = nn.Sequential(
            nn.LayerNorm((length, channels), eps=1e-3),
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.time(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.features(x)


class TSMixer(WindowModel):
    """Mix time and channels independently, then project time to the horizon."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        hidden: int = 64,
        depth: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__(input_len, pred_len, in_channels)
        if min(hidden, depth) < 1:
            raise ValueError("hidden and depth must be positive")
        self.normalize = False
        self.blocks = nn.Sequential(
            *[_Mixer(input_len, in_channels, hidden, dropout) for _ in range(depth)]
        )
        self.head = nn.Linear(input_len, pred_len)

    def forecast(self, x):
        return self.head(self.blocks(x).transpose(1, 2)).transpose(1, 2)
