"""Inference-only adapters for optional, locally loaded forecasting checkpoints."""

from pathlib import Path

import torch


def load_pretrained(
    name: str, path: Path, input_len: int, pred_len: int, in_channels: int
):
    """Return a callable accepting floating [batch, time, channels] windows.

    Chronos-2 uses joint inputs. Moirai 2 and TimesFM 2.5 operate on each
    channel separately. Dependencies are imported only for the selected model.
    """
    if min(input_len, pred_len, in_channels) < 1:
        raise ValueError("Window lengths and channels must be positive")
    path = Path(path).resolve(strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "chronos-2":
        from chronos import Chronos2Pipeline

        pipeline = Chronos2Pipeline.from_pretrained(
            str(path), device_map=device, local_files_only=True
        )

        def forecast(x):
            _, point = pipeline.predict_quantiles(
                inputs=x.transpose(1, 2).cpu(),
                prediction_length=pred_len,
                quantile_levels=[0.5],
            )
            return torch.stack(point).transpose(1, 2)
    elif name == "timesfm-2.5":
        from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

        model = TimesFM_2p5_200M_torch(torch_compile=False)
        model.load_checkpoint(str(path))
        model.compile(
            ForecastConfig(
                max_context=input_len,
                max_horizon=pred_len,
                normalize_inputs=True,
                per_core_batch_size=32,
            )
        )

        def forecast(x):
            rows = x.transpose(1, 2).reshape(-1, input_len).cpu().numpy()
            point, _ = model.forecast(horizon=pred_len, inputs=list(rows))
            return (
                torch.as_tensor(point)
                .reshape(len(x), in_channels, pred_len)
                .transpose(1, 2)
            )
    elif name == "moirai-2":
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module

        module = Moirai2Module.from_pretrained(str(path), local_files_only=True)
        median = list(module.quantile_levels).index(0.5)
        predictor = (
            Moirai2Forecast(
                module=module,
                prediction_length=pred_len,
                context_length=input_len,
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            )
            .to(device)
            .eval()
        )

        def forecast(x):
            # uni2ts 2.0 recursive decoding assumes one target per batch row.
            rows = x.transpose(1, 2).reshape(-1, input_len, 1).to(device)
            values = predictor(
                past_target=rows,
                past_observed_target=torch.ones_like(rows, dtype=torch.bool),
                past_is_pad=torch.zeros_like(rows[:, :, 0], dtype=torch.bool),
            )
            return (
                values[:, median].reshape(len(x), in_channels, pred_len).transpose(1, 2)
            )
    else:
        raise ValueError(f"Unknown pretrained model {name!r}")

    @torch.inference_mode()
    def predict(x: torch.Tensor) -> torch.Tensor:
        if (
            x.ndim != 3
            or x.shape[1:] != (input_len, in_channels)
            or not x.is_floating_point()
            or not x.isfinite().all()
        ):
            raise ValueError(
                f"Expected finite floating [batch, {input_len}, {in_channels}] input"
            )
        out = forecast(x.float()).to(x)
        if out.shape != (len(x), pred_len, in_channels):
            raise ValueError(f"Unexpected forecast shape {out.shape}")
        return out

    return predict
