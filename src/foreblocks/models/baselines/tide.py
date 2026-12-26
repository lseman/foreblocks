"""TiDE dense encoder and temporal decoder for continuous time covariates.

Based on Das et al. (arXiv 2304.08424) and google-research/tide.
"""

import torch
from torch import nn

from .base import TIME_FEATURES, Forecast


class _Residual(nn.Module):
    def __init__(self, inputs, hidden, outputs, dropout):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.ReLU(),
            nn.Linear(hidden, outputs),
            nn.Dropout(dropout),
        )
        self.skip = nn.Linear(inputs, outputs)

    def forward(self, x):
        return self.main(x) + self.skip(x)


class TiDE(Forecast):
    """Use channel order as series identity. Set use_norm for affine reversible scaling."""

    accepts_past = accepts_future = True

    def _build(self, cfg):
        self.feature_dim = TIME_FEATURES[cfg.freq]
        self.series = nn.Embedding(cfg.enc_in, 16)
        self.time_encoder = _Residual(self.feature_dim, 64, 4, cfg.dropout)
        width = cfg.d_model
        inputs = (
            cfg.seq_len + 4 * (cfg.seq_len + cfg.pred_len) + self.series.embedding_dim
        )
        self.encoder = nn.Sequential(
            *[
                _Residual(inputs if i == 0 else width, width, width, cfg.dropout)
                for i in range(cfg.e_layers)
            ]
        )
        self.decoder = nn.Sequential(
            *[
                _Residual(
                    width,
                    width,
                    4 * cfg.pred_len if i == cfg.d_layers - 1 else width,
                    cfg.dropout,
                )
                for i in range(cfg.d_layers)
            ]
        )
        self.temporal_decoder = _Residual(8, cfg.d_ff, 1, cfg.dropout)
        self.linear = nn.Linear(cfg.seq_len, cfg.pred_len)
        if cfg.use_norm:
            self.affine_weight = nn.Parameter(torch.ones(cfg.enc_in))
            self.affine_bias = nn.Parameter(torch.zeros(cfg.enc_in))

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        cfg = self.config
        b, _, c = x_enc.shape
        if cfg.use_norm:
            std, mean = torch.std_mean(x_enc, dim=1, correction=0, keepdim=True)
            std = torch.where(std == 0, 1.0, std)
            x_enc = (x_enc - mean) / std * self.affine_weight + self.affine_bias
        if x_mark_enc is None:
            features = x_enc.new_zeros(b, cfg.seq_len + cfg.pred_len, self.feature_dim)
        else:
            features = torch.cat((x_mark_enc, x_mark_dec[:, -cfg.pred_len :]), dim=1)
        # Encode common covariates once per window. Flatten past and future separately, feature first.
        past, future = self.time_encoder(features).mT.split(
            [cfg.seq_len, cfg.pred_len], dim=-1
        )
        covariates = torch.cat((past.flatten(1), future.flatten(1)), dim=-1)
        inputs = torch.cat(
            (
                x_enc.mT,
                covariates[:, None].expand(-1, c, -1),
                self.series.weight.expand(b, -1, -1),
            ),
            dim=-1,
        )
        decoded = self.decoder(self.encoder(inputs)).reshape(b, c, 4, cfg.pred_len)
        temporal = torch.cat((decoded, future[:, None].expand(-1, c, -1, -1)), dim=2)
        y = (self.temporal_decoder(temporal.mT).squeeze(-1) + self.linear(x_enc.mT)).mT
        if cfg.use_norm:
            y = (y - self.affine_bias) / (self.affine_weight + 1e-7) * std + mean
        return y
