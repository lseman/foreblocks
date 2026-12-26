"""Periodic forecasters adapted from lss-1138/SparseTSF, ACAT-SCUT/CycleNet,
ACAT-SCUT/TQNet and macovaseas/GTR (Apache-2.0, see LICENSE-periodic).
Changes include shared phase lookup and prediction layers, grouped convolutions
and the Foreblocks configuration and input checks.

The phase-conditioned models use the forecast origin index convention
of the authors' data loaders. A batch can contain unrelated starting times.
"""

import torch
from torch import nn

from .base import Forecast, ForecastConfig


def _projection(inputs, outputs, width, model_type, *, bias=True):
    if model_type == "linear":
        return nn.Linear(inputs, outputs, bias=bias)
    if model_type == "mlp":
        return nn.Sequential(
            nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, outputs)
        )
    raise ValueError("model_type must be linear or mlp")


class SparseTSF(Forecast):
    """Aggregate neighboring observations, then project each phase across periods."""

    def __init__(
        self, config: ForecastConfig, *, period: int = 24, model_type: str = "linear"
    ):
        if period < 1 or config.seq_len % period or config.pred_len % period:
            raise ValueError(
                "period must be positive and divide both seq_len and pred_len"
            )
        self.period = period
        self.model_type = model_type
        super().__init__(config)

    def _build(self, cfg):
        radius = self.period // 2
        self.conv1d = nn.Conv1d(1, 1, 2 * radius + 1, padding=radius, bias=False)
        self.projection = _projection(
            cfg.seq_len // self.period,
            cfg.pred_len // self.period,
            cfg.d_model,
            self.model_type,
            bias=False,
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        mean = x_enc.mean(1, keepdim=True)
        rows = (x_enc - mean).mT.flatten(0, 1)
        filtered = rows + self.conv1d(rows[:, None]).squeeze(1)
        phases = filtered.unflatten(-1, (-1, self.period)).mT
        forecast = self.projection(phases).mT.reshape(
            len(x_enc), self.config.enc_in, -1
        )
        return forecast.mT + mean


class _PhaseForecast(nn.Module):
    requires_cycle_index = True

    def __init__(self, config, period):
        super().__init__()
        if period < 1 or config.features != "M":
            raise ValueError("Expected a positive period and multivariate features")
        if config.use_norm and config.seq_len < 2:
            raise ValueError("Sample variance requires at least two observations")
        self.config = config
        self.cycle = nn.Parameter(torch.zeros(period, config.enc_in))

    def forward(self, x: torch.Tensor, cycle_index: torch.Tensor):
        """cycle_index is one integer forecast origin per batch row, modulo the period."""
        cfg = self.config
        if x.ndim != 3 or x.shape[1:] != (cfg.seq_len, cfg.enc_in):
            raise ValueError(f"Expected [batch, {cfg.seq_len}, {cfg.enc_in}]")
        if cycle_index.shape != (len(x),) or cycle_index.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Expected cycle_index as an integer vector of length batch"
            )
        if cfg.use_norm:
            mean = x.mean(1, keepdim=True)
            scale = (x.var(1, keepdim=True, correction=1) + 1e-5).sqrt()
            x = (x - mean) / scale
        phase = cycle_index.to(device=x.device, dtype=torch.long)[:, None]
        y = self._predict(x.mT, phase).mT
        return y * scale + mean if cfg.use_norm else y

    def _lookup(self, phase, length):
        index = phase + torch.arange(length, device=phase.device)
        return self.cycle[index % len(self.cycle)].mT


class CycleNet(_PhaseForecast):
    """Learn a per-channel cycle and forecast the remaining signal."""

    def __init__(
        self, config: ForecastConfig, *, period: int = 24, model_type: str = "linear"
    ):
        super().__init__(config, period)
        self.model = _projection(
            config.seq_len, config.pred_len, config.d_model, model_type
        )

    def _predict(self, x, phase):
        residual = x - self._lookup(phase, self.config.seq_len)
        return self.model(residual) + self._lookup(
            phase + self.config.seq_len, self.config.pred_len
        )


class _QueryForecast(_PhaseForecast):
    """Temporal query lookup followed by a residual prediction MLP."""

    def __init__(self, config, period):
        super().__init__(config, period)
        self._build_retrieval(config)
        width = config.d_model
        self.input_proj = nn.Linear(config.seq_len, width)
        self.model = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.output_proj = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(width, config.pred_len)
        )

    def _predict(self, x, phase):
        query = self._lookup(phase, self.config.seq_len)
        encoded = self.input_proj(x + self._retrieve(x, query))
        return self.output_proj(encoded + self.model(encoded))


class TQNet(_QueryForecast):
    """Use a temporal query to aggregate channels with four attention heads."""

    def __init__(self, config: ForecastConfig, *, period: int = 24):
        if config.seq_len % 4:
            raise ValueError("TQNet requires seq_len divisible by four")
        super().__init__(config, period)

    def _build_retrieval(self, config):
        self.attention = nn.MultiheadAttention(
            config.seq_len, 4, dropout=0.5, batch_first=True
        )

    def _retrieve(self, x, query):
        return self.attention(query, x, x, need_weights=False)[0]


class GTR(_QueryForecast):
    """Global Temporal Retrieval with the authors' residual MLP forecasting backbone."""

    def __init__(
        self, config: ForecastConfig, *, period: int = 24, individual: bool = False
    ):
        self.individual = individual
        super().__init__(config, period)

    def _build_retrieval(self, config):
        self.query = nn.Linear(config.seq_len, config.seq_len)
        # GTR uses a fixed 25-step local fusion kernel even for non-daily cycles.
        channels = config.enc_in if self.individual else 1
        self.fusion = nn.Conv2d(
            channels, channels, (2, 25), padding=(0, 12), groups=channels, bias=False
        )
        self.fusion_dropout = nn.Dropout(0.1)

    def _retrieve(self, x, query):
        query = self.query(query)
        pair = torch.stack((x, query), dim=2)
        if not self.individual:
            pair = pair.flatten(0, 1).unsqueeze(1)
        retrieved = self.fusion(pair).reshape_as(x)
        return self.fusion_dropout(retrieved)
