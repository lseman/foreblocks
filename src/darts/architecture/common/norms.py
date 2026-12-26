import torch
import torch.nn as nn

from foreblocks.kernels.normalization.rms_norm import (
    _normalized_values,
    rms_norm,
    rms_norm_fallback,
)

# Input-normalization modes searched by ``SearchableNorm``, in ``norm_alpha``
# index order. Anything that maps a ``norm_alpha`` index to a name (derivation,
# genotype rebuild, inspection) must use this tuple, not a local literal.
NORM_NAMES = ("revin", "instance_norm", "rms_norm", "identity")


def _rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, sampled: bool = False
) -> torch.Tensor:
    if weight is None:
        normalized = _normalized_values(x, eps)
        return (normalized * x.shape[-1] ** 0.5).to(x.dtype)
    if sampled and weight.dtype != x.dtype:
        return rms_norm_fallback(x, weight, eps)
    return rms_norm(x, weight, eps, min_numel=2048)


class RMSNorm(nn.Module):
    """Simple RMS normalization with Triton acceleration when available."""

    def __init__(self, dim: int, eps: float = 1e-8, use_simple_rmsnorm: bool = False):
        super().__init__()
        self.eps = eps
        self.use_simple_rmsnorm = use_simple_rmsnorm
        if not use_simple_rmsnorm:
            self.scale = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("scale", None)

    def forward_channels(self, x: torch.Tensor, channels: torch.Tensor) -> torch.Tensor:
        """Normalize a sampled subnetwork using its full model's learned scales."""
        weight = None if self.scale is None else self.scale.index_select(0, channels)
        return _rms_norm(x, weight, self.eps, sampled=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.scale, self.eps)


class ChannelRMSNorm(nn.Module):
    """RMSNorm over channel dimension for [B, C, L] tensors."""

    def __init__(self, channels: int, eps: float = 1e-8):
        super().__init__()
        self.norm = RMSNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)
