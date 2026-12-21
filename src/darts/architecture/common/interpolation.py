"""Deterministic interpolation primitives used by the search space."""

from __future__ import annotations

import torch


def deterministic_linear_interpolate_1d(
    values: torch.Tensor, output_size: int
) -> torch.Tensor:
    """Resize the last axis with align-corners-false linear interpolation.

    CUDA's native linear-interpolation backward currently uses a
    nondeterministic kernel. Expressing the same piecewise-linear map as a
    small matrix multiplication gives deterministic forward and backward
    execution when PyTorch deterministic algorithms and cuBLAS workspace
    configuration are enabled.
    """

    if values.ndim < 1:
        raise ValueError("values must have at least one dimension")
    if output_size < 1:
        raise ValueError("output_size must be positive")
    input_size = values.shape[-1]
    if input_size < 1:
        raise ValueError("the interpolated axis must not be empty")
    if input_size == output_size:
        return values

    positions = (
        (torch.arange(output_size, device=values.device, dtype=torch.float64) + 0.5)
        * input_size
        / output_size
        - 0.5
    ).clamp(0.0, float(input_size - 1))
    left = positions.floor().to(torch.long)
    right = (left + 1).clamp_max(input_size - 1)
    right_weight = (positions - left).to(dtype=values.dtype)
    source = torch.arange(input_size, device=values.device)
    left_basis = (source.unsqueeze(0) == left.unsqueeze(1)).to(values.dtype)
    right_basis = (source.unsqueeze(0) == right.unsqueeze(1)).to(values.dtype)
    interpolation = (
        left_basis * (1.0 - right_weight).unsqueeze(1)
        + right_basis * right_weight.unsqueeze(1)
    )
    return torch.matmul(values, interpolation.transpose(0, 1))


def resize_memory_queries(
    memory: torch.Tensor, target_queries: int
) -> torch.Tensor:
    if memory.dim() != 3:
        return memory
    q = int(memory.size(1))
    target = int(max(1, target_queries))
    if q == target:
        return memory
    return deterministic_linear_interpolate_1d(
        memory.transpose(1, 2), target
    ).transpose(1, 2)
