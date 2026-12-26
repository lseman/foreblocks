import torch
import torch.nn.functional as F


def moving_average(
    x: torch.Tensor, k: int, padding_mode: str = "reflect"
) -> torch.Tensor:
    """Smooth each channel of a batch of sequences while preserving length."""
    if k <= 1:
        return x
    channels = x.size(2)
    padding = (k - 1) // 2
    right = k - 1 - padding
    # Reflection requires each pad to be shorter than the window.
    if padding_mode == "reflect" and right >= x.size(1):
        padding_mode = "replicate"
    padded = F.pad(x.transpose(1, 2), (padding, right), mode=padding_mode)
    weights = x.new_ones(1, 1, k) / k
    trend = F.conv1d(padded, weights.expand(channels, -1, -1), groups=channels)
    return trend.transpose(1, 2)
