"""Single-stage ModernTCN with depthwise time and grouped pointwise convolutions."""

from torch import nn
from torch.nn import functional as F

from ._window import WindowModel


def _mix(size, groups, dropout):
    return nn.Sequential(
        nn.Conv1d(size, 2 * size, 1, groups=groups),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Conv1d(2 * size, size, 1, groups=groups),
    )


class _Block(nn.Module):
    def __init__(self, channels, width, kernel, dropout):
        super().__init__()
        size = channels * width
        self.time = nn.Sequential(
            nn.Conv1d(size, size, kernel, padding=kernel // 2, groups=size),
            nn.BatchNorm1d(size),
        )
        self.features = _mix(size, channels, dropout)
        self.variables = _mix(size, width, dropout)

    def forward(self, x):
        b, c, d, n = x.shape
        z = self.features(self.time(x.flatten(1, 2))).reshape(b, c, d, n)
        z = self.variables(z.transpose(1, 2).flatten(1, 2))
        return x + z.reshape(b, d, c, n).transpose(1, 2)


class ModernTCN(WindowModel):
    """Patch each variable, then mix time, features and variables in sequence."""

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        width: int = 8,
        depth: int = 2,
        kernel: int = 13,
        patch_len: int = 8,
        stride: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__(input_len, pred_len, in_channels)
        if (
            min(width, depth, kernel, patch_len, stride) < 1
            or kernel % 2 == 0
            or stride > patch_len
        ):
            raise ValueError(
                "Use positive dimensions, an odd kernel and stride <= patch_len"
            )
        n = 1 + (max(0, input_len - patch_len) + stride - 1) // stride
        self.pad = (n - 1) * stride + patch_len - input_len
        self.stem = nn.Conv1d(1, width, patch_len, stride=stride)
        self.blocks = nn.Sequential(
            *[_Block(in_channels, width, kernel, dropout) for _ in range(depth)]
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * n, pred_len))

    def forecast(self, x):
        b, _, c = x.shape
        z = F.pad(x.transpose(1, 2), (self.pad, 0), mode="replicate")
        z = self.stem(z.reshape(b * c, 1, -1)).unflatten(0, (b, c))
        return self.head(self.blocks(z).flatten(2)).transpose(1, 2)
