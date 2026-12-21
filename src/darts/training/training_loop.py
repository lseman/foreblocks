"""
DARTS bilevel training loop.

Extracted from ``DARTSTrainer`` so the logic lives in one focused module.
The public entry-point is :func:`train_darts_model`.
"""

from __future__ import annotations

import contextlib
import faulthandler
import math
import os
import sys
import time
from collections.abc import Generator
from dataclasses import replace
from itertools import islice
from typing import Any

import torch
import torch.nn as nn
from torch.amp import GradScaler

from ..config import DARTSEngineConfig, DARTSTrainConfig
from ..evaluation.metrics import compute_final_metrics
from ..training.architecture_step import (
    ArchitectureLossConfig,
    compose_architecture_loss,
)
from ..training.darts_engine import (
    compute_backward_loss,
    configure_mixed_op_for_variant,
)
from ..training.dynamic_scheduling import (
    _dynamic_arch_update_freq,
    _dynamic_inner_arch_iters,
)
from ..training.optimizers import AlphaTracker, BilevelOptimizer
from ..training.perturbation_hessian import (
    _apply_darts_pt_perturbation,
    _restore_model_params,
    compute_implicit_arch_gradient_correction,
)
from ..training.regularization import ArchitectureRegularizer, RegularizationType
from ..training.schedulers import TemperatureScheduler
from ..training.utils import (
    _log_arch_gradients,
    _maybe_prune,
    _safe_load_state,
    snapshot_state_dict,
)
from ..utils.training_helpers import (
    autocast_ctx,
    build_arch_param_groups,
    capture_progressive_state,
    create_progress_bar,
    get_loss_function,
    restore_progressive_state,
    split_arch_and_model_params,
    step_scaled_optimizer,
    unpack_forecasting_batch,
    update_forecast_batch_norm,
)
from .data import create_bilevel_loaders
from .hardware import HardwareCostTable, HardwareObjective

# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _use_fused_optimizers(device: str) -> bool:
    # Use fused Adam/AdamW on CUDA by default. Keep an escape hatch for unusual
    # PyTorch/driver combinations where the native fused kernels misbehave.
    return device.startswith("cuda") and not _env_flag(
        "FORE_DARTS_DISABLE_FUSED_OPTIMIZERS"
    )


def _debug_crash_enabled() -> bool:
    return _env_flag("FORE_DARTS_DEBUG_CRASH")


def _enable_fatal_signal_tracebacks() -> None:
    if _debug_crash_enabled() and not faulthandler.is_enabled():
        faulthandler.enable(file=sys.stderr, all_threads=True)


@contextlib.contextmanager
def _crash_trace(stage: str, device: str = "cpu"):
    if not _debug_crash_enabled():
        yield
        return

    print(f"[DARTS-CRASH-TRACE] >> {stage}", flush=True)
    t0 = time.perf_counter()
    try:
        yield
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        dt = time.perf_counter() - t0
        print(f"[DARTS-CRASH-TRACE] << {stage} ({dt:.3f}s)", flush=True)


def _optimizer_steps_per_epoch(
    loader_length: int,
    max_batches: int | None,
    gradient_accumulation_steps: int,
) -> int:
    """Return the number of optimizer steps, including a partial final window."""
    batch_budget = max(int(loader_length), 0)
    if max_batches is not None:
        batch_budget = min(batch_budget, max(int(max_batches), 0))
    accumulation = max(int(gradient_accumulation_steps), 1)
    return max(1, (batch_budget + accumulation - 1) // accumulation)


def _prepare_edge_routing(model: nn.Module) -> None:
    """Refresh discrete cell topology once, outside repeated forward calls."""
    for module in model.modules():
        prepare = getattr(module, "prepare_edge_routing", None)
        if callable(prepare):
            prepare()


@contextlib.contextmanager
def _fair_weight_paths(model: nn.Module, enabled: bool):
    edges = [
        module for module in model.modules()
        if getattr(module, "op_gdas", False) and hasattr(module, "fair_weight_sampling")
    ] if enabled else []
    for edge in edges:
        edge.fair_weight_sampling = True
    try:
        yield
    finally:
        for edge in edges:
            edge.fair_weight_sampling = False


def train_darts_model(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    config: DARTSTrainConfig,
    device: str,
    alpha_tracker: AlphaTracker,
    compute_metrics: bool = True,
) -> dict[str, Any]:
    """Run bilevel search with explicit dependencies and return its result.

    Run-local scheduling adjustments never mutate the caller's configuration.
    The caller owns history recording.
    """
    return next(_train_darts_rungs(
        model, train_loader, val_loader, config=config, device=device,
        alpha_tracker=alpha_tracker, compute_metrics=compute_metrics,
    ))


def _train_darts_rungs(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    config: DARTSTrainConfig,
    device: str,
    alpha_tracker: AlphaTracker,
    compute_metrics: bool = False,
    rung_epochs: tuple[int, ...] = (),
    hardware_table: HardwareCostTable | None = None,
) -> Generator[dict[str, Any], None, None]:
    """Yield promotion scores while keeping the live training state suspended."""
    config = replace(config)
    if type(config.importance_tracking_interval) is not int or config.importance_tracking_interval < 1:
        raise ValueError("importance_tracking_interval must be a positive integer")
    _enable_fatal_signal_tracebacks()
    loss_fn = get_loss_function(config.loss_type)
    with _crash_trace("model.to(device)", device):
        model = model.to(device)
    start_time = time.time()

    # ── GPU fast-path settings (Ampere+) ──────────────────────────────────
    # TF32 matmul/conv is a large free speedup on Ampere and newer with no
    # change to which architecture the search converges to.
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # cudnn.benchmark autotunes conv kernels on the first batch of each new
        # shape. Never override a caller's deterministic-algorithm contract;
        # otherwise long ASHA rungs silently become less reproducible.
        torch.backends.cudnn.benchmark = (
            config.epochs >= 10
            and not torch.are_deterministic_algorithms_enabled()
        )

    # Leave at least one eligible architecture update before the first cut.
    first_budget = rung_epochs[0] if rung_epochs else config.epochs
    config.warmup_epochs = min(config.warmup_epochs, max(0, first_budget - 1))
    promotion_epochs = set(rung_epochs[:-1])

    hardware_weights = (config.hardware_latency_weight, config.hardware_memory_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in hardware_weights):
        raise ValueError("hardware objective weights must be finite and non-negative")
    if any(hardware_weights) and hardware_table is None:
        hardware_table = HardwareCostTable(
            config.hardware_profile_batch_size, config.hardware_profile_repeats,
        )
    profiled_signature = None

    resolved_engine_variant = None
    if config.engine is not None:
        resolved_engine_variant = config.engine.resolve_variant().value

    # ── Parameter groups ──────────────────────────────────────────────────
    (
        arch_params,
        model_params,
        edge_arch_params,
        component_arch_params,
    ) = split_arch_and_model_params(model, alpha_tracker=alpha_tracker)

    if config.verbose:
        print(
            f"Architecture params: {len(arch_params)}, Model params: {len(model_params)}"
        )

    arch_param_groups = build_arch_param_groups(
        edge_arch_params=edge_arch_params,
        component_arch_params=component_arch_params,
        arch_params=arch_params,
        arch_learning_rate=config.arch_learning_rate,
    )

    # ── Optimizers ────────────────────────────────────────────────────────
    with _crash_trace("optimizer.init", device):
        optimizer_kwargs = {"fused": True} if _use_fused_optimizers(device) else {}
        try:
            # Architecture params: Adam (betas=(0.5, 0.999) per DARTS paper).
            # Model params: AdamW — decoupled weight decay is strictly better for
            # over-parameterised models.
            arch_optimizer = torch.optim.Adam(
                arch_param_groups,
                betas=(0.5, 0.999),
                weight_decay=config.arch_weight_decay,
                **optimizer_kwargs,
            )
            model_optimizer = torch.optim.AdamW(
                model_params,
                lr=config.model_learning_rate,
                weight_decay=config.model_weight_decay,
                **optimizer_kwargs,
            )
        except (TypeError, RuntimeError):
            arch_optimizer = torch.optim.Adam(
                arch_param_groups,
                betas=(0.5, 0.999),
                weight_decay=config.arch_weight_decay,
            )
            model_optimizer = torch.optim.AdamW(
                model_params,
                lr=config.model_learning_rate,
                weight_decay=config.model_weight_decay,
            )

    # ── Bilevel split ─────────────────────────────────────────────────────
    # Resolve this before sizing OneCycleLR: the model-side split can contain
    # fewer batches than the original loader.
    train_arch_loader = None
    if config.use_bilevel_optimization:
        train_arch_loader, train_model_loader = create_bilevel_loaders(
            train_loader, seed=config.bilevel_split_seed,
            forecast_horizon=(config.bilevel_forecast_horizon
                              if config.bilevel_forecast_horizon is not None
                              else getattr(model, "forecast_horizon", 1)),
            window_stride=config.bilevel_window_stride,
        )
    else:
        train_model_loader = train_loader

    # ── Schedulers ────────────────────────────────────────────────────────
    arch_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        arch_optimizer,
        T_max=max(1, config.epochs - config.warmup_epochs - 1),
        eta_min=config.arch_learning_rate * 0.01,
    )
    model_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        model_optimizer,
        max_lr=config.model_learning_rate,
        epochs=config.epochs,
        steps_per_epoch=_optimizer_steps_per_epoch(
            len(train_model_loader),
            config.max_train_batches,
            config.gradient_accumulation_steps,
        ),
        pct_start=0.3,
        anneal_strategy="cos",
    )

    bilevel_optimizer = BilevelOptimizer(
        arch_optimizer=arch_optimizer,
        arch_scheduler=arch_scheduler,
        arch_params=arch_params,
        edge_arch_params=edge_arch_params,
        component_arch_params=component_arch_params,
        use_bilevel_optimization=config.use_bilevel_optimization,
        train_arch_loader=train_arch_loader,
        val_loader=val_loader,
        train_model_loader=train_model_loader,
        arch_grad_ema_beta=config.arch_grad_ema_beta,
    )

    # ── Regularization & temperature ──────────────────────────────────────
    config.regularization_types = config.regularization_types or [
        "kl_divergence",
        "efficiency",
    ]
    config.regularization_weights = config.regularization_weights or [0.05, 0.01]
    reg_types = [RegularizationType(rt) for rt in config.regularization_types]
    regularizer = ArchitectureRegularizer(reg_types, config.regularization_weights)
    architecture_loss_config = ArchitectureLossConfig(
        epochs=config.epochs,
        warmup_epochs=config.warmup_epochs,
        device=device,
        state_mix_ortho_reg_weight=config.state_mix_ortho_reg_weight,
        beta_darts_weight=config.beta_darts_weight,
        edge_diversity_weight=config.edge_diversity_weight,
        edge_usage_balance_weight=config.edge_usage_balance_weight,
        edge_identity_cap=config.edge_identity_cap,
        edge_identity_cap_weight=config.edge_identity_cap_weight,
        moe_balance_weight=config.moe_balance_weight,
        transformer_exploration_weight=config.transformer_exploration_weight,
        edge_sharpening_max_weight=config.edge_sharpening_max_weight,
        edge_sharpening_start_frac=config.edge_sharpening_start_frac,
    )

    temp_scheduler = TemperatureScheduler(
        initial_temp=2.0,
        final_temp=getattr(model, "final_temperature", 0.1),
        schedule_type=config.temperature_schedule,
        warmup_epochs=config.warmup_epochs,
        initial_drnas_concentration=config.initial_drnas_concentration,
        final_drnas_concentration=config.final_drnas_concentration,
    )

    # ── SWA setup ─────────────────────────────────────────────────────────
    swa_model, swa_start = None, None
    if config.use_swa:
        swa_start = max(config.epochs // 2, config.warmup_epochs + 5)

    scaler = GradScaler(enabled=config.use_amp and device.startswith("cuda"))

    # ── State ─────────────────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None
    best_progressive_state = None
    train_losses: list[float] = []
    val_losses: list[float] = []
    alpha_values: list[Any] = []
    diversity_scores: list[Any] = []
    prev_component_probs: dict = {}
    prev_edge_probs: dict = {}
    last_edge_entropy = float("nan")
    last_edge_sharpen_weight = 0.0

    if config.verbose:
        print(f"Training DARTS for {config.epochs} epochs")
        print(
            f"  Arch LR: {config.arch_learning_rate}, Model LR: {config.model_learning_rate}"
        )
        print(
            f"  Bilevel: {config.use_bilevel_optimization}, SWA: {config.use_swa}, AMP: {config.use_amp}"
        )
        if hasattr(model, "max_active_edges_per_node"):
            print(
                f"  Cell edge budget: max_active_edges_per_node="
                f"{int(getattr(model, 'max_active_edges_per_node', 0))}"
            )
        print(
            f"  Edge regs: cosine={config.edge_diversity_weight:.3f}, "
            f"usage={config.edge_usage_balance_weight:.3f}, "
            f"id_cap={config.edge_identity_cap:.2f}@{config.edge_identity_cap_weight:.3f}"
        )
        if config.moe_balance_weight > 0.0:
            print(f"  MoE balance regularizer: {config.moe_balance_weight:.4f}")
        if config.transformer_exploration_weight > 0.0:
            print(
                "  Transformer exploration regularizer: "
                f"{config.transformer_exploration_weight:.4f}"
            )
        print("-" * 60)

    epoch_pbar = (
        create_progress_bar(range(config.epochs), "DARTS", leave=True, unit="epoch")
        if config.verbose
        else range(config.epochs)
    )

    epoch = 0
    for epoch in epoch_pbar:
        model.train()

        # -- Temperature scheduling ----------------------------------------
        if hasattr(model, "schedule_temperature"):
            current_temperature = model.schedule_temperature(
                epoch=epoch,
                total_epochs=config.epochs,
                schedule_type=config.temperature_schedule,
                final_temp=temp_scheduler.final_temp,
                warmup_epochs=config.warmup_epochs,
            )
        else:
            current_temperature = temp_scheduler.get_temperature(epoch, config.epochs)

        if hasattr(model, "set_temperature") and not hasattr(
            model, "schedule_temperature"
        ):
            model.set_temperature(current_temperature)

        # DrNAS concentration annealing: high → exploration (samples near mean),
        # low → exploitation (samples near simplex vertices).
        current_drnas_concentration = temp_scheduler.get_drnas_concentration(
            epoch, config.epochs
        )
        if hasattr(model, "set_drnas_concentration"):
            model.set_drnas_concentration(current_drnas_concentration)

        # Each candidate already has a screened operation pool. The legacy
        # stage transition rebuilds its modules and invalidates optimizer refs.
        if (
            not rung_epochs
            and config.progressive_shrinking
            and hasattr(model, "schedule_progressive_stage")
        ):
            previous_parameters = set(model.parameters())
            model.schedule_progressive_stage(epoch=epoch, total_epochs=config.epochs)
            current_parameters = set(model.parameters())
            if previous_parameters != current_parameters:
                arch_params, model_params, edge_arch_params, component_arch_params = (
                    split_arch_and_model_params(model, alpha_tracker=alpha_tracker)
                )
                groups = build_arch_param_groups(
                    edge_arch_params,
                    component_arch_params,
                    arch_params,
                    config.arch_learning_rate,
                )
                for existing, updated in zip(
                    arch_optimizer.param_groups, groups, strict=True
                ):
                    existing["params"] = updated["params"]
                model_optimizer.param_groups[0]["params"] = model_params
                for optimizer in (model_optimizer, arch_optimizer):
                    for retired in optimizer.state.keys() - current_parameters:
                        del optimizer.state[retired]
                bilevel_optimizer.arch_params = arch_params
                bilevel_optimizer.edge_arch_params = edge_arch_params
                bilevel_optimizer.component_arch_params = component_arch_params
                bilevel_optimizer._arch_grad_ema.clear()
                prev_edge_probs.clear()
                swa_model = None
            del previous_parameters, current_parameters

        # Apply the variant after generic scheduling so fixed variant policy
        # (for example GD-DARTS commitment temperature) wins for this epoch.
        if resolved_engine_variant is not None:
            configure_mixed_op_for_variant(
                model=model,
                variant=resolved_engine_variant,
                engine_cfg=config.engine,
                epoch=epoch,
                total_epochs=config.epochs,
            )

        # Engine policy supplies the default, while an explicit run-level flag
        # is the final override. Keep transformer and cell sampling aligned
        # unless variant_gdas was intentionally decoupled.
        if config.op_gdas is not None:
            for module in model.modules():
                if hasattr(module, "op_gdas"):
                    module.op_gdas = bool(config.op_gdas)
        effective_op_gdas = next(
            (
                bool(module.op_gdas)
                for module in model.modules()
                if hasattr(module, "op_gdas")
            ),
            True,
        )
        effective_variant_gdas = bool(
            effective_op_gdas if config.variant_gdas is None else config.variant_gdas
        )
        for module in model.modules():
            if hasattr(module, "importance_tracking_interval"):
                module.importance_tracking_interval = config.importance_tracking_interval
            if hasattr(module, "variant_gdas"):
                module.variant_gdas = effective_variant_gdas

        _prepare_edge_routing(model)

        if epoch % 5 == 0:
            alpha_values.append(alpha_tracker.extract_alpha_values(model))

        if hardware_table is not None:
            edges = [module for module in model.modules() if hasattr(module, "fair_weight_sampling")]
            signature = tuple((id(edge), tuple(edge.available_ops)) for edge in edges)
            if signature != profiled_signature:
                with autocast_ctx(device, enabled=config.use_amp):
                    measured_costs = tuple((edge, hardware_table.for_edge(edge)) for edge in edges)
                architecture_loss_config = replace(
                    architecture_loss_config,
                    hardware_objective=HardwareObjective(
                        measured_costs,
                        *hardware_weights,
                    ),
                )
                profiled_signature = signature

        # -- Architecture parameter updates ----------------------------------
        _arch_freq = _dynamic_arch_update_freq(
            epoch, config.epochs, config.warmup_epochs, config.architecture_update_freq
        )
        _arch_iters = _dynamic_inner_arch_iters(
            epoch, config.epochs, config.warmup_epochs
        )
        # Count the update cadence from the warm-up boundary so the first
        # post-warmup epoch always updates the architecture. The previous
        # ``epoch % _arch_freq`` keyed off the absolute epoch index, which on
        # short runs (e.g. a 2-epoch phase-3 rung) could skip the only eligible
        # epoch entirely — training weights but never searching.
        if (
            epoch >= config.warmup_epochs
            and (epoch - config.warmup_epochs) % _arch_freq == 0
        ):
            for _ in range(_arch_iters):
                arch_batch = bilevel_optimizer.next_arch_batch()
                arch_x, arch_y, arch_model_kwargs = unpack_forecasting_batch(
                    arch_batch,
                    device,
                    include_decoder_targets=True,
                )
                bilevel_optimizer.zero_arch_grads()
                # Weight gradients from one architecture inner-step must not
                # leak into the next R-DARTS norm reference.
                for param in model_params:
                    param.grad = None

                # -- Implicit arch gradient correction (second-order DARTS) ----
                # Replaces the finite-difference curvature *penalty* with a
                # direct correction applied to arch param gradients after
                # backward.  Correction = -xi/(2ε) * (∇_α L_val(w+) - ∇_α L_val(w-))
                # where w± are model weights perturbed along ∇_w L_train.
                implicit_corrections: list[torch.Tensor | None] | None = None
                hessian_penalty = torch.tensor(0.0, device=device)
                if (
                    config.hessian_penalty_weight > 0.0
                    and config.hessian_fd_eps > 0.0
                    and config.hessian_update_freq > 0
                    and (epoch - config.warmup_epochs) % config.hessian_update_freq == 0
                    and model_params
                    and arch_params
                ):
                    h_batch = bilevel_optimizer.next_hessian_batch()
                    h_train_x, h_train_y, h_train_model_kwargs = (
                        unpack_forecasting_batch(
                            h_batch, device, include_decoder_targets=True
                        )
                    )
                    implicit_corrections = compute_implicit_arch_gradient_correction(
                        model=model,
                        loss_fn=loss_fn,
                        arch_x=arch_x,
                        arch_y=arch_y,
                        arch_model_kwargs=arch_model_kwargs,
                        train_x=h_train_x,
                        train_y=h_train_y,
                        train_model_kwargs=h_train_model_kwargs,
                        model_params=model_params,
                        arch_params=arch_params,
                        xi=config.hessian_penalty_weight,
                        eps=config.hessian_fd_eps,
                        device=device,
                        use_amp=config.use_amp,
                    )

                # -- DARTS-PT: perturb model weights toward training minimum ----
                # w' = w - xi * unit(∇_w L_train).  The arch gradient is then
                # computed at w' instead of w, reducing bias from shared weights
                # being positioned sub-optimally relative to the arch optimum.
                darts_pt_originals: list[torch.Tensor] | None = None
                if config.use_darts_pt and model_params:
                    pt_batch = bilevel_optimizer.next_hessian_batch()
                    pt_train_x, pt_train_y, pt_train_model_kwargs = (
                        unpack_forecasting_batch(
                            pt_batch, device, include_decoder_targets=True
                        )
                    )
                    darts_pt_originals = _apply_darts_pt_perturbation(
                        model=model,
                        model_params=model_params,
                        train_x=pt_train_x,
                        train_y=pt_train_y,
                        train_model_kwargs=pt_train_model_kwargs,
                        loss_fn=loss_fn,
                        xi=config.darts_pt_xi,
                        device=device,
                        use_amp=config.use_amp,
                    )

                try:
                    with autocast_ctx(device, enabled=config.use_amp):
                        arch_result = compose_architecture_loss(
                            model=model,
                            x=arch_x,
                            y=arch_y,
                            model_kwargs=arch_model_kwargs,
                            loss_fn=loss_fn,
                            regularizer=regularizer,
                            alpha_tracker=alpha_tracker,
                            arch_params=arch_params,
                            epoch=epoch,
                            engine_variant=resolved_engine_variant,
                            engine_cfg=config.engine,
                            config=architecture_loss_config,
                        )
                        total_arch_loss = arch_result.loss
                        if config.verbose:
                            last_edge_entropy = float(arch_result.edge_entropy.detach().item())
                        last_edge_sharpen_weight = arch_result.edge_sharpen_weight

                    scaler.scale(total_arch_loss).backward()
                finally:
                    if darts_pt_originals is not None:
                        _restore_model_params(model_params, darts_pt_originals)

                bilevel_optimizer.step_architecture(
                    total_arch_loss,
                    scaler,
                    already_backward=True,
                    implicit_corrections=implicit_corrections,
                    gradient_balance_params=(
                        model_params
                        if resolved_engine_variant == "r_darts"
                        and config.engine is not None
                        and config.engine.r_darts.balance_gradient_norms
                        else None
                    ),
                    gradient_balance_warmup=(
                        config.engine.r_darts.norm_balance_warmup
                        if resolved_engine_variant == "r_darts"
                        and config.engine is not None
                        else 0
                    ),
                    gradient_balance_epoch=epoch,
                    arch_grad_scale=(
                        config.engine.r_darts.arch_grad_scale
                        if resolved_engine_variant == "r_darts"
                        and config.engine is not None
                        else 1.0
                    ),
                )
                scaler.update()

                if config.verbose and hasattr(model, "forecast_encoder"):
                    _log_arch_gradients(model)

            if config.verbose:
                with torch.no_grad():
                    alpha_tracker.log_architecture_update_block(
                        model=model,
                        prev_component_probs=prev_component_probs,
                        prev_edge_probs=prev_edge_probs,
                        last_edge_sharpen_weight=last_edge_sharpen_weight,
                        last_edge_entropy=last_edge_entropy,
                        hessian_penalty_weight=config.hessian_penalty_weight,
                        hessian_penalty=hessian_penalty,
                    )

        if config.warmup_epochs <= epoch < config.epochs - 1:
            bilevel_optimizer.step_scheduler()

        # Architecture updates may change edge importance. Resolve the discrete
        # topology once here instead of synchronizing in every model forward.
        _prepare_edge_routing(model)

        # -- Model parameter updates ----------------------------------------
        with _fair_weight_paths(model, config.fair_weight_sampling):
            avg_train_loss = _run_model_training_epoch(
                model=model,
                train_model_loader=train_model_loader,
                model_params=model_params,
                model_optimizer=model_optimizer,
                model_scheduler=model_scheduler,
                scaler=scaler,
                loss_fn=loss_fn,
                gradient_accumulation_steps=config.gradient_accumulation_steps,
                device=device,
                use_amp=config.use_amp,
                verbose=config.verbose,
                epoch=epoch,
                max_batches=config.max_train_batches,
                engine_variant=resolved_engine_variant,
                engine_cfg=config.engine,
            )

        avg_val_loss = _run_validation_epoch(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn,
            device=device,
            use_amp=config.use_amp,
            verbose=config.verbose,
            max_batches=config.max_val_batches,
        )
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        # -- Early stopping --------------------------------------------------
        if math.isfinite(avg_val_loss) and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_state = snapshot_state_dict(model)
            best_progressive_state = capture_progressive_state(model)
            if (
                config.use_swa
                and swa_start is not None
                and epoch >= swa_start
            ):
                if swa_model is None:
                    swa_model = torch.optim.swa_utils.AveragedModel(model).to(device)
                swa_model.update_parameters(model)
        else:
            patience_counter += 1
            if not rung_epochs and patience_counter >= config.patience:
                if config.verbose:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        # -- Hybrid pruning --------------------------------------------------
        _maybe_prune(
            model=model,
            epoch=epoch,
            epochs=config.epochs,
            progressive_shrinking=config.progressive_shrinking,
            hybrid_pruning_start_epoch=config.hybrid_pruning_start_epoch,
            hybrid_pruning_interval=config.hybrid_pruning_interval,
            hybrid_pruning_base_threshold=config.hybrid_pruning_base_threshold,
            hybrid_pruning_strategy=config.hybrid_pruning_strategy,
            hybrid_pruning_freeze_logit=config.hybrid_pruning_freeze_logit,
            verbose=config.verbose,
        )

        if config.verbose and hasattr(epoch_pbar, "set_postfix"):
            epoch_pbar.set_postfix(
                {
                    "train": f"{avg_train_loss:.4f}",
                    "val": f"{avg_val_loss:.4f}",
                    "best": f"{best_val_loss:.4f}",
                    "patience": f"{patience_counter}/{config.patience}",
                    "conc": f"{current_drnas_concentration:.1f}",
                }
            )

        if epoch + 1 in promotion_epochs:
            # Paused candidates can share the GPU without retaining their Adam
            # moments on it. CPU step counters keep their original placement.
            parked = []
            for optimizer in (model_optimizer, arch_optimizer):
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor) and value.is_cuda:
                            parked.append((state, key, value.device))
                            state[key] = value.cpu()
            value = None
            yield {"model": model, "best_val_loss": best_val_loss}
            for state, key, original_device in parked:
                state[key] = state[key].to(original_device)
            parked.clear()

    if config.verbose and hasattr(epoch_pbar, "close"):
        epoch_pbar.close()

    training_time = time.time() - start_time

    # ── SWA finalization ──────────────────────────────────────────────────
    if (
        config.use_swa
        and swa_model is not None
        and swa_start is not None
        and epoch >= swa_start
        and swa_model.n_averaged.item() > 0
    ):
        if config.verbose:
            print("\nFinalizing SWA...")
        try:
            restore_progressive_state(swa_model.module, best_progressive_state)
            update_forecast_batch_norm(train_model_loader, swa_model, device)
            swa_val_loss = _run_validation_epoch(
                model=swa_model,
                val_loader=val_loader,
                loss_fn=loss_fn,
                device=device,
                use_amp=config.use_amp,
                verbose=False,
                max_batches=config.max_val_batches,
            )
            if math.isfinite(swa_val_loss) and swa_val_loss < best_val_loss:
                if config.verbose:
                    print("SWA model is better")
                best_state = snapshot_state_dict(swa_model.module)
                best_progressive_state = capture_progressive_state(swa_model.module)
                best_val_loss = swa_val_loss
        except Exception as exc:
            if config.verbose:
                print(f"Warning: SWA failed ({exc})")

    # ── Load best weights ─────────────────────────────────────────────────
    if best_state is None:
        raise ValueError("Architecture search produced no finite validation loss")
    restore_progressive_state(model, best_progressive_state)
    _safe_load_state(model, best_state, verbose=config.verbose)

    if hasattr(model, "ensure_float32_dtype"):
        model.ensure_float32_dtype()

    # Skip the extra full-val metrics pass when the caller doesn't need it
    # (e.g. phase-3 ASHA rungs, which only read best_val_loss). Saves one
    # validation pass per call across many candidate×rung invocations.
    with _crash_trace("final_metrics", device):
        final_metrics = (
            compute_final_metrics(model, val_loader, device)
            if compute_metrics
            else {"mse": float("nan"), "mae": float("nan")}
        )

    if config.verbose:
        print(f"\nTraining completed in {training_time:.1f}s")
        print(f"Best Val Loss: {best_val_loss:.6f}")
        print(f"MSE: {final_metrics['mse']:.6f} | MAE: {final_metrics['mae']:.6f}")

    results = {
        "model": model,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "alpha_values": alpha_values,
        "diversity_scores": diversity_scores,
        "final_architecture": model,
        "best_val_loss": best_val_loss,
        "training_time": training_time,
        "final_metrics": final_metrics,
    }
    if hardware_table is not None:
        results["hardware_profile_entries"] = len(hardware_table.entries)
        results["hardware_profile_cuda_peak_bytes"] = hardware_table.cuda_peak_memory_bytes
    yield results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run_model_training_epoch(
    *,
    model: nn.Module,
    train_model_loader,
    model_params: list[torch.Tensor],
    model_optimizer,
    model_scheduler,
    scaler: GradScaler,
    loss_fn,
    gradient_accumulation_steps: int,
    device: str,
    use_amp: bool,
    verbose: bool,
    epoch: int,
    max_batches: int | None = None,
    engine_variant: str | None = None,
    engine_cfg: DARTSEngineConfig | None = None,
) -> float:
    """Run one model-parameter epoch and return mean training loss."""
    model.train()
    accumulation_steps = max(int(gradient_accumulation_steps), 1)
    epoch_train_loss = torch.zeros((), device=device, dtype=torch.float32)
    batches = enumerate(islice(train_model_loader, max_batches))
    batch_pbar = (
        create_progress_bar(
            batches,
            f"Epoch {epoch + 1:3d}",
            leave=False,
            total=len(train_model_loader) if max_batches is None else min(len(train_model_loader), max_batches),
        )
        if verbose
        else batches
    )

    model_optimizer.zero_grad()
    batches_seen = 0
    batches_since_step = 0
    for batch_idx, batch in batch_pbar:
        batches_seen += 1
        batches_since_step += 1
        with _crash_trace(
            f"epoch {epoch + 1}: train batch {batch_idx} transfer", device
        ):
            batch_x, batch_y, model_kwargs = unpack_forecasting_batch(
                batch, device, include_decoder_targets=True
            )

        with (
            _crash_trace(f"epoch {epoch + 1}: train batch {batch_idx} forward", device),
            autocast_ctx(device, enabled=use_amp),
        ):
            if engine_variant == "bi_darts" and engine_cfg is not None:
                raw_loss = compute_backward_loss(
                    model=model,
                    x=batch_x,
                    y=batch_y,
                    loss_fn=loss_fn,
                    backward_loss_weight=engine_cfg.bi_darts.backward_loss_weight,
                    backward_passes=engine_cfg.bi_darts.backward_passes,
                    model_kwargs=model_kwargs,
                )
            else:
                raw_loss = loss_fn(model(batch_x, **model_kwargs), batch_y)
            loss = raw_loss / accumulation_steps

        with _crash_trace(
            f"epoch {epoch + 1}: train batch {batch_idx} backward", device
        ):
            scaler.scale(loss).backward()

        if batches_since_step >= accumulation_steps:
            with _crash_trace(
                f"epoch {epoch + 1}: train batch {batch_idx} optimizer_step",
                device,
            ):
                scaler.unscale_(model_optimizer)
                torch.nn.utils.clip_grad_norm_(model_params, max_norm=5.0)
                step_scaled_optimizer(scaler, model_optimizer, model_scheduler)
                model_optimizer.zero_grad()
                batches_since_step = 0

        batch_loss = raw_loss.detach()
        epoch_train_loss = epoch_train_loss + batch_loss

        if verbose and hasattr(batch_pbar, "set_postfix"):
            batch_pbar.set_postfix(
                {
                    "loss": f"{batch_loss:.4f}",
                    "avg": f"{epoch_train_loss / (batch_idx + 1):.4f}",
                }
            )

    if verbose and hasattr(batch_pbar, "close"):
        batch_pbar.close()

    # Do not discard gradients when the epoch/batch cap ends between complete
    # accumulation windows.
    if batches_since_step > 0:
        with _crash_trace(f"epoch {epoch + 1}: final optimizer_step", device):
            scaler.unscale_(model_optimizer)
            # Losses were divided by the configured window size. Correct the
            # smaller final window so it remains an average of its own batches.
            partial_scale = accumulation_steps / batches_since_step
            for param in model_params:
                if param.grad is not None:
                    param.grad.mul_(partial_scale)
            torch.nn.utils.clip_grad_norm_(model_params, max_norm=5.0)
            step_scaled_optimizer(scaler, model_optimizer, model_scheduler)
            model_optimizer.zero_grad()

    if batches_seen == 0:
        raise ValueError("Weight-training loader yielded no batches")
    return float(epoch_train_loss) / batches_seen


def _run_validation_epoch(
    *,
    model: nn.Module,
    val_loader,
    loss_fn,
    device: str,
    use_amp: bool,
    verbose: bool,
    max_batches: int | None = None,
) -> float:
    """Run one validation epoch and return mean validation loss."""
    model.eval()
    val_loss = torch.zeros((), device=device, dtype=torch.float32)

    with torch.no_grad():
        val_pbar = (
            create_progress_bar(val_loader, "Val", leave=False)
            if verbose
            else val_loader
        )
        batches_seen = 0
        for batch_idx, batch_data in enumerate(islice(val_pbar, max_batches)):
            batches_seen += 1
            with _crash_trace(f"val batch {batch_idx} transfer", device):
                x, y, model_kwargs = unpack_forecasting_batch(
                    batch_data,
                    device,
                    include_decoder_targets=False,
                    teacher_forcing_ratio=0.0,
                )
            with (
                _crash_trace(f"val batch {batch_idx} forward", device),
                autocast_ctx(device, enabled=use_amp),
            ):
                val_loss = val_loss + loss_fn(model(x, **model_kwargs), y)
            if verbose and hasattr(val_pbar, "set_postfix"):
                val_pbar.set_postfix(
                    {"val_loss": f"{val_loss / max(batches_seen, 1):.4f}"}
                )
        if verbose and hasattr(val_pbar, "close"):
            val_pbar.close()

    if batches_seen == 0:
        raise ValueError("Validation loader yielded no batches")
    return float(val_loss) / batches_seen
