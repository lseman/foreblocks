"""Shared fixed-window interface for the THUML forecasting architectures."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

TIME_FEATURES = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}


@dataclass(frozen=True)
class ForecastConfig:
    """Model dimensions and forecasting options using the THUML field names."""

    seq_len: int
    pred_len: int
    enc_in: int
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    e_layers: int = 2
    d_layers: int = 2
    dropout: float = 0.1
    activation: Literal["relu", "gelu"] = "gelu"
    factor: int = 3
    distil: bool = True
    tslib_compat: bool = False
    label_len: int | None = None
    patch_len: int = 16
    stride: int = 8
    seg_len: int = 12
    top_k: int = 3
    num_kernels: int = 3
    use_norm: bool = True
    channel_independence: bool = True
    moving_avg: int = 25
    down_sampling_layers: int = 1
    down_sampling_window: int = 2
    features: Literal["M", "MS"] = "M"
    freq: str = "h"

    static_indices: tuple[int, ...] = ()
    p_hidden_dims: tuple[int, ...] = (32, 32)

    @property
    def p_hidden_layers(self):
        return len(self.p_hidden_dims)

    embed = "timeF"
    merge_size = 2

    @property
    def c_out(self):
        return self.enc_in

    @property
    def dec_in(self):
        return self.enc_in

    def __post_init__(self):
        if not self.p_hidden_dims or min(self.p_hidden_dims) < 1:
            raise ValueError("Supply positive projector dimensions")
        if any(i < 0 or i >= self.enc_in for i in self.static_indices):
            raise ValueError("Static channel index out of range")
        if self.label_len is None:
            object.__setattr__(self, "label_len", self.seq_len // 2)
        if not 0 <= self.label_len <= self.seq_len:
            raise ValueError("label_len must be between zero and seq_len")
        if (
            min(
                self.seq_len,
                self.pred_len,
                self.enc_in,
                self.d_model,
                self.d_ff,
                self.n_heads,
                self.e_layers,
                self.d_layers,
                self.factor,
                self.patch_len,
                self.stride,
                self.seg_len,
                self.top_k,
                self.num_kernels,
                self.moving_avg,
                self.down_sampling_layers,
                self.down_sampling_window,
            )
            < 1
        ):
            raise ValueError("Lengths, widths, head counts and depths must be positive")
        if self.d_model % 2 or self.d_model % self.n_heads:
            raise ValueError("d_model must be even and divisible by n_heads")
        if self.freq not in TIME_FEATURES:
            raise ValueError("Unsupported time feature frequency")
        if self.activation not in ("relu", "gelu"):
            raise ValueError("Use relu or gelu activation")
        if self.features not in ("M", "MS"):
            raise ValueError("Use M for multivariate or MS for single-target TimeXer")


class Forecast(nn.Module):
    """Map observed windows to forecasts without accepting future target values."""

    variable_features = False
    accepts_past = False
    accepts_future = False
    single_target = False
    decoder_input = False

    def __init__(self, config: ForecastConfig):
        super().__init__()
        if config.features == "MS" and not self.single_target:
            raise ValueError("Only TimeXer supports MS")
        self.config = config
        self._build(config)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past_features: torch.Tensor | None = None,
        future_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        if x.ndim != 3 or x.shape[1:] != (cfg.seq_len, cfg.enc_in):
            raise ValueError(
                f"Expected [batch, {cfg.seq_len}, {cfg.enc_in}], got {tuple(x.shape)}"
            )
        if past_features is not None:
            if (
                not self.accepts_past
                or past_features.ndim != 3
                or past_features.shape[:2] != x.shape[:2]
            ):
                raise ValueError("Unsupported or misaligned past_features")
            if (
                not self.variable_features
                and past_features.size(-1) != TIME_FEATURES[cfg.freq]
            ):
                raise ValueError(
                    f"Expected {TIME_FEATURES[cfg.freq]} time features for freq={cfg.freq}"
                )
        if future_features is not None:
            if (
                not self.accepts_future
                or past_features is None
                or future_features.shape
                != (len(x), cfg.pred_len, past_features.size(-1))
            ):
                raise ValueError("Expected aligned past_features and future_features")
            future_features = torch.cat(
                (past_features[:, cfg.seq_len - cfg.label_len :], future_features),
                dim=1,
            )
        elif self.accepts_future and past_features is not None:
            raise ValueError("Supply both past_features and future_features")
        decoder = None
        if self.decoder_input:
            prefix = x[:, cfg.seq_len - cfg.label_len :]
            decoder = torch.cat(
                (prefix, x.new_zeros(len(x), cfg.pred_len, cfg.enc_in)), dim=1
            )
        return self.forecast(x, past_features, decoder, future_features)[
            :, -cfg.pred_len :
        ]
