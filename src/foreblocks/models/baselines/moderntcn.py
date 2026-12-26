"""Single-stage ModernTCN following luodhhh/ModernTCN's ETTh1 recipe."""

from torch import nn
from torch.nn import functional as F

from ._window import WindowModel


def _depthwise(size, kernel):
    return nn.Sequential(
        nn.Conv1d(size, size, kernel, padding=kernel // 2, groups=size, bias=False),
        nn.BatchNorm1d(size),
    )


def _mix(size, groups, ratio, dropout):
    return nn.Sequential(
        nn.Conv1d(size, ratio * size, 1, groups=groups),
        nn.Dropout(dropout),
        nn.GELU(),
        nn.Conv1d(ratio * size, size, 1, groups=groups),
        nn.Dropout(dropout),
    )


class _Block(nn.Module):
    def __init__(self, channels, width, kernel, small_kernel, ratio, dropout):
        super().__init__()
        size = channels * width
        self.large = _depthwise(size, kernel)
        self.small = _depthwise(size, small_kernel) if small_kernel else None
        self.norm = nn.BatchNorm1d(width)
        self.features = _mix(size, channels, ratio, dropout)
        self.variables = _mix(size, width, ratio, dropout)

    def forward(self, x):
        b, c, d, n = x.shape
        tokens = x.flatten(1, 2)
        z = self.large(tokens)
        if self.small is not None:
            z = z + self.small(tokens)
        # Each variable uses the same feature-wise batch statistics.
        z = self.norm(z.reshape(b * c, d, n))
        z = self.features(z.reshape(b, c * d, n)).reshape(b, c, d, n)
        z = self.variables(z.transpose(1, 2).flatten(1, 2))
        return x + z.reshape(b, d, c, n).transpose(1, 2)


class ModernTCN(WindowModel):
    """Mix temporal, feature and variable information in a single stage.

    Uses the shared prediction head and non-affine RevIN from the authors'
    long-term forecasting scripts. Set small_kernel=None for one temporal branch.
    """

    def __init__(
        self,
        input_len: int,
        pred_len: int,
        in_channels: int,
        width: int = 64,
        depth: int = 1,
        kernel: int = 51,
        patch_len: int = 8,
        stride: int = 4,
        dropout: float = 0.3,
        *,
        small_kernel: int | None = 5,
        ffn_ratio: int = 1,
        head_dropout: float = 0.0,
    ):
        super().__init__(input_len, pred_len, in_channels)
        if (
            min(width, depth, kernel, patch_len, stride, ffn_ratio) < 1
            or kernel % 2 == 0
            or stride > patch_len
        ):
            raise ValueError(
                "Use positive dimensions, an odd kernel and stride <= patch_len"
            )
        if small_kernel is not None and (
            not 1 <= small_kernel <= kernel or small_kernel % 2 == 0
        ):
            raise ValueError("small_kernel must be positive, odd and <= kernel")

        # The reference uses floor division. Extend sub-stride windows to one patch.
        n = max(1, input_len // stride)
        self.pad = patch_len - min(stride, input_len)
        self.stem = nn.Sequential(
            nn.Conv1d(1, width, patch_len, stride=stride),
            nn.BatchNorm1d(width),
        )
        self.blocks = nn.Sequential(
            *[
                _Block(in_channels, width, kernel, small_kernel, ffn_ratio, dropout)
                for _ in range(depth)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(width * n, pred_len), nn.Dropout(head_dropout)
        )

    def forecast(self, x):
        b, _, c = x.shape
        z = F.pad(x.transpose(1, 2), (0, self.pad), mode="replicate")
        z = self.stem(z.reshape(b * c, 1, -1)).unflatten(0, (b, c))
        return self.head(self.blocks(z).flatten(2)).transpose(1, 2)
