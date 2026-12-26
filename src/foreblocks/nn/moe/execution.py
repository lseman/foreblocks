"""Shared and routed expert computation on an existing MoE layer.

The layer owns all parameters. These functions operate on compact valid tokens
or expert-sorted assignments, before padding is restored.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from .layer import MoEFeedForwardDMoE

GroupedKernel = Callable[..., torch.Tensor]


def _grouped(
    layer: MoEFeedForwardDMoE,
    kernel: GroupedKernel,
    x: torch.Tensor,
    offsets: torch.Tensor,
    *,
    shared: bool,
) -> torch.Tensor:
    packed = {}
    if shared:
        # Compiled shared experts wrap the original modules.
        experts = [getattr(e, "_orig_mod", e) for e in layer.shared_experts]
        settings = experts[0]
    else:
        experts = settings = layer.experts
        if layer._grouped_kernel_prepacked:
            first, second = layer.get_packed_expert_weights()
            packed = {"B12_cat_prepacked": first, "B3_cat_prepacked": second}

    y = kernel(
        x,
        offsets,
        experts,
        dropout_p=settings.dropout_p,
        training=layer.training,
        out_dtype=x.dtype,
        use_fp16_acc=layer.triton_use_fp16_acc,
        use_shared_b=layer.triton_use_shared_b,
        allow_triton_training=True,
        **packed,
    )
    if layer.training and settings.expert_dropout_p > 0:
        y = F.dropout(y, p=settings.expert_dropout_p, training=True)
    return y


def shared_experts(
    layer: MoEFeedForwardDMoE, x: torch.Tensor, kernel: GroupedKernel | None
) -> torch.Tensor | None:
    """Return the shared contribution, summed or concatenated as configured."""
    if not layer.num_shared:
        return None
    gates = (
        torch.sigmoid(layer.shared_gate(x)) if layer.shared_gate is not None else None
    )
    if (
        layer.num_shared > 1
        and layer.use_swiglu
        and layer.use_grouped_kernel
        and kernel is not None
        and x.is_cuda
        and layer.shared_combine == "add"
    ):
        offsets = torch.arange(
            layer.num_shared + 1, device=x.device, dtype=torch.int32
        ) * x.size(0)
        packed = _grouped(
            layer, kernel, x.repeat(layer.num_shared, 1), offsets, shared=True
        )
        weighted = packed.view(
            layer.num_shared, x.size(0), layer.d_model
        ) * layer.shared_scale.view(-1, 1, 1)
        if gates is not None:
            weighted = weighted * gates.t().unsqueeze(-1)
        return weighted.sum(0)

    summed = torch.zeros_like(x) if layer.shared_combine == "add" else None
    parts = []
    for index, expert in enumerate(layer.shared_experts):
        y = expert(x) * layer.shared_scale[index]
        if gates is not None:
            y = y * gates[:, index : index + 1]
        if summed is None:
            parts.append(y)
        else:
            summed.add_(y)
    return summed if summed is not None else torch.cat(parts, dim=-1)


def routed_experts(
    layer: MoEFeedForwardDMoE,
    x: torch.Tensor,
    offsets: torch.Tensor,
    kernel: GroupedKernel | None,
) -> torch.Tensor:
    """Compute one output per assignment, preserving dispatcher order."""
    checkpointed = layer.training and layer.use_gradient_checkpointing
    if (
        layer.use_swiglu
        and layer.use_grouped_kernel
        and kernel is not None
        and not checkpointed
    ):
        return _grouped(layer, kernel, x, offsets, shared=False)

    y = torch.empty_like(x)
    # Transfer all boundaries together before launching the per-expert work.
    for index, (start, end) in enumerate(pairwise(offsets.tolist())):
        if end <= start:
            continue
        segment = x[start:end]
        if checkpointed:
            result = checkpoint(
                layer.experts.forward_expert, index, segment, use_reentrant=False
            )
        else:
            result = layer.experts.forward_expert(index, segment)
        y[start:end] = result
    return y
