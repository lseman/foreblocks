"""Batched rolling-origin evaluation for fitted Foreblocks models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import torch
    from torch import nn


def predict_window(model, x, origin):
    """Pass absolute forecast origins to the models that use a learned cycle."""
    if getattr(model, "requires_cycle_index", False):
        return model(x, cycle_index=origin)
    return model(x)


def backtest(
    models: Mapping[str, nn.Module],
    series: torch.Tensor,
    *,
    start: int,
    lookback: int,
    horizon: int,
    stride: int = 1,
    batch_size: int = 64,
    offset: int = 0,
) -> pd.DataFrame:
    """Score prefit models against complete future windows of a [time, channels] tensor.

    Fit models and preprocessing before start. Each origin uses only observations
    strictly before it. Set offset to the absolute index of series[0] when slicing.
    Models and input should share device and dtype. No refitting is performed.
    """
    import torch

    if not models or min(lookback, horizon, stride, batch_size) < 1:
        raise ValueError("Supply models and positive window, stride and batch sizes")
    if series.ndim != 2 or not series.size(1) or not series.is_floating_point():
        raise ValueError("Expected a floating [time, channels] tensor")
    if start < lookback or start + horizon > len(series):
        raise ValueError("start needs a full history and forecast horizon")
    if not torch.isfinite(series).all():
        raise ValueError("Expected finite observations")
    windows = series[start - lookback :].unfold(0, lookback + horizon, stride).mT
    origins = torch.arange(len(windows), device=series.device) * stride + start + offset
    rows = []
    with torch.inference_mode():
        for name, model in models.items():
            states = {m: m.training for m in model.modules()}
            errors = []
            try:
                model.eval()
                for batch, index in zip(
                    windows.split(batch_size), origins.split(batch_size), strict=True
                ):
                    history, target = batch.split((lookback, horizon), dim=1)
                    output = predict_window(model, history.clone(), index)
                    if (
                        not isinstance(output, torch.Tensor)
                        or output.shape != target.shape
                    ):
                        raise ValueError(
                            f"{name} must return forecasts shaped {tuple(target.shape)}"
                        )
                    residual = output - target
                    if residual.dtype in (torch.float16, torch.bfloat16):
                        residual = residual.float()
                    errors.append(
                        torch.stack(
                            (
                                residual.square().mean((1, 2)),
                                residual.abs().mean((1, 2)),
                            ),
                            1,
                        )
                    )
            finally:
                for module, training in states.items():
                    module.training = training
            scores = torch.cat(errors)
            if not torch.isfinite(scores).all():
                raise ValueError(f"Non-finite forecast errors for {name}")
            frame = pd.DataFrame(scores.cpu().numpy(), columns=["mse", "mae"])
            frame.insert(0, "origin", origins.cpu().numpy())
            frame.insert(0, "model", name)
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)
