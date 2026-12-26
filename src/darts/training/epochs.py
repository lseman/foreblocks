"""Model-weight and validation epochs for bilevel search."""

from __future__ import annotations

from itertools import islice

import torch
import torch.nn as nn
from torch.amp import GradScaler

from ..config import DARTSEngineConfig
from ..training.darts_engine import (
    compute_backward_loss,
)
from ..utils.training_helpers import (
    autocast_ctx,
    create_progress_bar,
    step_scaled_optimizer,
    unpack_forecasting_batch,
)
from .runtime import _crash_trace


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

    def finish_step(window_size):
        scaler.unscale_(model_optimizer)
        if window_size < accumulation_steps:
            # The final window may end early at the loader or batch limit.
            scale = accumulation_steps / window_size
            for param in model_params:
                if param.grad is not None:
                    param.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model_params, max_norm=5.0)
        step_scaled_optimizer(scaler, model_optimizer, model_scheduler)
        model_optimizer.zero_grad()

    batches = enumerate(islice(train_model_loader, max_batches))
    batch_pbar = (
        create_progress_bar(
            batches,
            f"Epoch {epoch + 1:3d}",
            leave=False,
            total=len(train_model_loader)
            if max_batches is None
            else min(len(train_model_loader), max_batches),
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
                finish_step(batches_since_step)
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
            finish_step(batches_since_step)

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
