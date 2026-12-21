"""
Evaluation metrics for DARTS time-series forecasting models.

Provides pure functions so they can be used both standalone and from within
DARTSTrainer methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from ..utils.training_helpers import unpack_forecasting_batch

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Scalar metrics
# ---------------------------------------------------------------------------


def metric_array(tensor: torch.Tensor) -> np.ndarray:
    """Move metric inputs to NumPy, preserving bfloat16 values exactly in float32."""
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.numpy()


def _check_metric_counts(pred_count: int, target_count: int) -> None:
    if pred_count != target_count:
        raise ValueError(f"Expected one prediction per target, got {pred_count} and {target_count}")
    if pred_count == 0:
        raise ValueError("Forecast metrics require at least one observation")


def forecast_metric_arrays(predictions: torch.Tensor, targets: torch.Tensor):
    """Keep the flattened forecasts and labels paired within each batch."""
    _check_metric_counts(predictions.numel(), targets.numel())
    return metric_array(predictions).reshape(-1), metric_array(targets).reshape(-1)


def compute_metrics(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """
    Compute standard regression / forecasting metrics.

    Args:
        preds:   Flat prediction array (any shape, will be flattened).
        targets: Flat target array     (same shape as preds).

    Returns:
        Dict with keys: mse, rmse, mae, mape, r2_score.
    """
    _check_metric_counts(preds.size, targets.size)
    preds = preds.reshape(-1).astype(np.float64)
    targets = targets.reshape(-1).astype(np.float64)

    mse = float(np.mean((preds - targets) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(preds - targets)))
    mape = float(np.mean(np.abs((preds - targets) / (np.abs(targets) + 1e-8))) * 100)
    ss_res = np.sum((targets - preds) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2_score = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2_score": r2_score,
    }


# ---------------------------------------------------------------------------
# Model-level evaluation helpers
# ---------------------------------------------------------------------------


def evaluate_on_loader(
    model: nn.Module,
    dataloader,
    loss_fn,
    device: str,
    *,
    autocast_ctx=None,
) -> float:
    """
    Run one full evaluation pass and return mean loss.

    Args:
        model:        PyTorch model in eval mode.
        dataloader:   DataLoader yielding (x, y, ...) tuples.
        loss_fn:      Callable(predictions, targets) -> scalar Tensor.
        device:       Target device string.
        autocast_ctx: Optional autocast context manager factory (``lambda: autocast(...)``).

    Returns:
        Mean loss over all batches.
    """
    model.eval()
    total_loss = 0.0
    batches_seen = 0
    _ctx = autocast_ctx or _null_ctx

    with torch.no_grad():
        for batch in dataloader:
            x, y, model_kwargs = unpack_forecasting_batch(
                batch,
                device,
                include_decoder_targets=False,
                teacher_forcing_ratio=0.0,
            )
            with _ctx():
                preds = model(x, **model_kwargs)
                total_loss += loss_fn(preds, y).item()

            batches_seen += 1

    if batches_seen == 0:
        raise ValueError("Evaluation loader yielded no batches")
    return total_loss / batches_seen


def compute_final_metrics(
    model: nn.Module,
    val_loader,
    device: str,
    *,
    autocast_ctx=None,
    progress_fn=None,
) -> dict[str, float]:
    """
    Collect all predictions from a dataloader and compute regression metrics.

    Args:
        model:        PyTorch model.
        val_loader:   Validation DataLoader yielding (x, y, ...) tuples.
        device:       Target device string.
        autocast_ctx: Optional autocast context factory.
        progress_fn:  Optional callable that wraps the dataloader with a progress bar.

    Returns:
        Dict from :func:`compute_metrics`.
    """
    model.eval()
    all_preds, all_targets = [], []
    _ctx = autocast_ctx or _null_ctx
    iterable = progress_fn(val_loader) if progress_fn else val_loader

    with torch.no_grad():
        for batch in iterable:
            x, y, model_kwargs = unpack_forecasting_batch(
                batch,
                device,
                include_decoder_targets=False,
                teacher_forcing_ratio=0.0,
            )
            with _ctx():
                predictions = model(x, **model_kwargs)
            pred_array, target_array = forecast_metric_arrays(predictions, y)
            all_preds.append(pred_array)
            all_targets.append(target_array)

    if not all_preds:
        raise ValueError("Validation loader yielded no batches")
    preds_flat = np.concatenate(all_preds).reshape(-1)
    targets_flat = np.concatenate(all_targets).reshape(-1)
    return compute_metrics(preds_flat, targets_flat)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


class _null_ctx:
    """No-op context manager used when AMP is disabled."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass
