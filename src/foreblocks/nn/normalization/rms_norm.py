"""foreblocks.nn.normalization.rms_norm.

Root Mean Square Layer Normalization (RMSNorm).

Implements RMSNorm with Triton acceleration for large tensors, plus an
adaptive variant with learnable normalization parameters. RMSNorm omits
mean-centering for efficiency while maintaining normalization quality.

Core API:
- RMSNorm: RMSNorm with Triton acceleration
- AdaptiveRMSNorm: RMSNorm with learnable per-element parameters

"""

import math

import torch
import torch.nn as nn

from foreblocks.kernels.normalization.rms_norm import _normalized_values, rms_norm


class RMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        use_simple_rmsnorm: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.use_simple_rmsnorm = use_simple_rmsnorm

        if use_simple_rmsnorm:
            # Simple RMSNorm: l2norm(x) * sqrt(dim), no learned gamma
            self.register_parameter("weight", None)
        elif elementwise_affine:
            self.weight = nn.Parameter(torch.ones(d_model))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dimension to be {self.d_model}, got {x.shape[-1]}"
            )

        # Simple RMSNorm: l2norm(x) * sqrt(dim), no learned gamma
        # From x-transformers: "July 2023 A linear attention paper has experiments to show
        # that removing the learned multiplicative gamma led to no performance degradation.
        # This simplifies the RMS normalization to a satisfying l2norm(x) * sqrt(dim)."
        if self.use_simple_rmsnorm:
            return (_normalized_values(x, self.eps) * math.sqrt(self.d_model)).to(x.dtype)

        if self.weight is not None:
            return rms_norm(x, self.weight, self.eps, min_numel=2048)

        return _normalized_values(x, self.eps).to(x.dtype)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}, "
            f"use_simple_rmsnorm={self.use_simple_rmsnorm}"
        )


class AdaptiveRMSNorm(nn.Module):
    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        use_bias: bool = False,
        dropout: float = 0.0,
        global_rms: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.use_bias = use_bias
        self.global_rms = global_rms

        self.weight = nn.Parameter(torch.ones(d_model))
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model)) if use_bias else None

        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dimension to be {self.d_model}, got {x.shape[-1]}"
            )

        if not self.global_rms:
            base = rms_norm(x, self.weight, self.eps, min_numel=2048)
        else:
            normalized = _normalized_values(x, self.eps, dim=(-2, -1))
            base = (normalized * self.weight).to(
                torch.promote_types(x.dtype, self.weight.dtype)
            )

        y = base * self.alpha
        if self.beta is not None:
            y = y + self.beta

        return self.dropout(y)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, eps={self.eps}, use_bias={self.use_bias}, "
            f"global_rms={self.global_rms}"
        )


__all__ = ["RMSNorm", "AdaptiveRMSNorm"]
