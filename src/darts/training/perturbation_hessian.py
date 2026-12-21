"""DARTS-PT perturbation and finite-difference Hessian utilities."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..architecture.darts.mixed_op import MixedOp
from ..utils.training_helpers import autocast_ctx


def _perturbations(grads, magnitude, device):
    norms = [
        torch.linalg.vector_norm(
            grad.detach(), dtype=torch.float64 if grad.dtype == torch.float64 else torch.float32
        )
        for grad in grads if grad is not None
    ]
    if not norms:
        return [None] * len(grads)
    scale = magnitude / torch.linalg.vector_norm(torch.stack(norms)).clamp_min(1e-12)
    return [
        None if grad is None else (grad.detach().to(scale.dtype) * scale).to(grad.dtype)
        for grad in grads
    ]


@contextmanager
def _probe_state(model: nn.Module):
    """Keep auxiliary forwards from consuming running statistics and fair routes."""
    tracking = []
    edges = []
    try:
        for module in model.modules():
            if not module.training:
                continue
            if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
                tracking.append(module)
                module.track_running_stats = False
            elif isinstance(module, MixedOp):
                edges.append((module, module.record_search_statistics, module._fair_op_queue))
                module.record_search_statistics = False
                if module.fair_weight_sampling:
                    module._fair_op_queue = module._fair_op_queue.copy()
        yield
    finally:
        for module in tracking:
            module.track_running_stats = True
        for edge, record_statistics, queue in edges:
            edge.record_search_statistics = record_statistics
            edge._fair_op_queue = queue


def _apply_darts_pt_perturbation(
    *,
    model: nn.Module,
    model_params: list[torch.Tensor],
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    train_model_kwargs: dict[str, Any] | None,
    loss_fn,
    xi: float,
    device: str,
    use_amp: bool,
) -> list[torch.Tensor]:
    """Perturb model weights by ``-xi * unit(∇_w L_train)`` (DARTS-PT step).

    Returns the list of original parameter tensors so the caller can restore
    them via :func:`_restore_model_params` after the architecture backward pass.

    Moving weights toward the training loss minimum before evaluating the
    validation loss reduces the coupling bias that arises when shared weights
    are sub-optimally positioned for the current architecture distribution.
    """
    train_model_kwargs = dict(train_model_kwargs or {})

    with torch.no_grad():
        originals = [p.detach().clone() for p in model_params]

    with _probe_state(model), autocast_ctx(device, enabled=use_amp):
        train_loss = loss_fn(model(train_x, **train_model_kwargs), train_y)

    grads = torch.autograd.grad(
        train_loss,
        model_params,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )

    deltas = _perturbations(grads, -xi, device)
    with torch.no_grad():
        for p, delta in zip(model_params, deltas):
            if delta is not None:
                p.add_(delta)

    return originals


def _restore_model_params(
    model_params: list[torch.Tensor],
    originals: list[torch.Tensor],
) -> None:
    """Restore model parameters to their pre-perturbation values."""
    with torch.no_grad():
        for p, orig in zip(model_params, originals):
            p.copy_(orig)


def _validation_probe(model, model_params, deltas, x, y, kwargs, loss_fn, device, use_amp):
    """Evaluate displacements while preserving live parameters and their autograd versions."""
    shifts = {
        id(param): (param, delta)
        for param, delta in zip(model_params, deltas) if delta is not None
    }
    # A shared module has one physical parameter slot even when registered at
    # multiple paths. Replace it once, and explicitly cover distinct tied slots.
    slots = {}
    for prefix, module in model.named_modules():
        for name, param in module.named_parameters(recurse=False, remove_duplicate=False):
            if id(param) in shifts:
                slots[f"{prefix}.{name}" if prefix else name] = id(param)

    # Autocasting FP32 projections can round both displaced weights to the
    # same value before the finite difference. Keep native precision when the
    # model and its inputs permit it. Explicit half tensors can require AMP
    # for mixed-dtype projections.
    def has_half(value):
        if isinstance(value, torch.Tensor):
            return value.dtype in (torch.float16, torch.bfloat16)
        if isinstance(value, dict):
            return any(has_half(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return any(has_half(item) for item in value)
        return False

    probe_amp = use_amp and (
        has_half((x, y, kwargs))
        or any(has_half(p) for p in model.parameters())
        or any(has_half(b) for b in model.buffers())
    )

    def evaluate(sign):
        weights = {}
        if sign:
            shifted = {key: param + sign * delta for key, (param, delta) in shifts.items()}
            weights = {name: shifted[key] for name, key in slots.items()}
        with _probe_state(model), autocast_ctx(device, enabled=probe_amp):
            prediction = torch.func.functional_call(model, weights, (x,), kwargs, tie_weights=False)
            return loss_fn(prediction, y)

    return evaluate


def compute_implicit_arch_gradient_correction(
    *,
    model: nn.Module,
    loss_fn,
    arch_x: torch.Tensor,
    arch_y: torch.Tensor,
    arch_model_kwargs: dict[str, Any] | None,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    train_model_kwargs: dict[str, Any] | None,
    model_params: list[torch.Tensor],
    arch_params: list[torch.Tensor],
    xi: float,
    eps: float,
    device: str,
    use_amp: bool,
) -> list[torch.Tensor | None]:
    """Compute second-order implicit arch gradient correction.

    Implements the DARTS second-order approximation via finite differences in
    model-weight space.  Instead of adding a scalar curvature *penalty* to the
    arch loss, this function returns per-parameter gradient *corrections* that
    are applied directly to ``p.grad`` after the main backward pass
    (see ``BilevelOptimizer.step_architecture``).

    Correction:
        Δ∇_α = -xi / (2ε) * (∇_α L_val(w⁺) − ∇_α L_val(w⁻))

    where ``w± = w ± ε · unit(∇_w L_train)``.

    This removes the need for a tuned penalty weight (beyond ``xi``, which is
    already the model learning-rate scale) and avoids the instability of
    relu-clipped curvature scalars in noisy training regimes.
    """
    if not model_params or not arch_params or eps <= 0:
        return [None] * len(arch_params)

    arch_model_kwargs = dict(arch_model_kwargs or {})
    train_model_kwargs = dict(train_model_kwargs or {})

    # --- Training gradient direction ---
    with _probe_state(model), autocast_ctx(device, enabled=use_amp):
        train_loss = loss_fn(model(train_x, **train_model_kwargs), train_y)

    grads_w = torch.autograd.grad(
        train_loss,
        model_params,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    deltas = _perturbations(grads_w, eps, device)

    validation_probe = _validation_probe(
        model, model_params, deltas, arch_x, arch_y, arch_model_kwargs, loss_fn, device, use_amp
    )
    cuda_devices = sorted({p.get_device() for p in model.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=cuda_devices):
        grads_plus = torch.autograd.grad(validation_probe(1), arch_params, allow_unused=True)
    grads_minus = torch.autograd.grad(validation_probe(-1), arch_params, allow_unused=True)

    corrections: list[torch.Tensor | None] = [None] * len(arch_params)
    factor = -float(xi) / (2.0 * float(eps))
    for i, (gp, gm) in enumerate(zip(grads_plus, grads_minus)):
        if gp is not None and gm is not None:
            corrections[i] = factor * (gp - gm)
        elif gp is not None:
            corrections[i] = factor * gp
        elif gm is not None:
            corrections[i] = -factor * gm
    return corrections


def finite_difference_hessian_penalty(
    *,
    model: nn.Module,
    loss_fn,
    arch_loss: torch.Tensor,
    arch_x: torch.Tensor,
    arch_y: torch.Tensor,
    arch_model_kwargs: dict[str, Any] | None,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    train_model_kwargs: dict[str, Any] | None,
    model_params: list[torch.Tensor],
    device: str,
    eps: float = 1e-2,
    use_amp: bool = True,
) -> torch.Tensor:
    """
    Finite-difference curvature proxy used to penalise sharp architecture
    landscapes (from DARTS+ / SDARTS literature).
    """
    if eps <= 0 or not model_params:
        return torch.tensor(0.0, device=arch_x.device)

    arch_model_kwargs = dict(arch_model_kwargs or {})
    train_model_kwargs = dict(train_model_kwargs or {})

    with _probe_state(model), autocast_ctx(device, enabled=use_amp):
        train_loss = loss_fn(model(train_x, **train_model_kwargs), train_y)

    grads = torch.autograd.grad(
        train_loss,
        model_params,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )

    deltas = _perturbations(grads, eps, device)

    validation_probe = _validation_probe(
        model, model_params, deltas, arch_x, arch_y, arch_model_kwargs, loss_fn, device, use_amp
    )
    cuda_devices = sorted({p.get_device() for p in model.parameters() if p.is_cuda})
    # The caller's training-mode loss can come from a different dropout mask.
    # Replay a common draw at all three points to isolate the curvature.
    if use_amp or model.training or not arch_loss.requires_grad:
        with torch.random.fork_rng(devices=cuda_devices):
            center = validation_probe(0)
    else:
        center = arch_loss
    with torch.random.fork_rng(devices=cuda_devices):
        loss_plus = validation_probe(1)
    loss_minus = validation_probe(-1)
    curvature = ((loss_plus - center) + (loss_minus - center)) / (eps**2)
    return F.relu(curvature)
