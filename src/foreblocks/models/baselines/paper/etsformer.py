"""Forecasting components adapted from THUML models/ETSformer.py. See package license."""

import torch

from .base import Forecast
from .embedding import DataEmbedding
from .smoothing import Decoder, DecoderLayer, Encoder, EncoderLayer, Transform


class _CausalEmbedding(torch.nn.Module):
    """A width-three filter with no dependence on later observations."""

    def __init__(self, cfg):
        super().__init__()
        self.conv = torch.nn.Conv1d(cfg.enc_in, cfg.d_model, 3, bias=False)
        torch.nn.init.kaiming_normal_(self.conv.weight)
        self.dropout = torch.nn.Dropout(cfg.dropout)

    def forward(self, x, markers):
        padded = torch.nn.functional.pad(x.transpose(1, 2), (2, 0))
        return self.dropout(self.conv(padded).transpose(1, 2))


class ETSformer(Forecast):
    accepts_past = True

    def _build(self, configs):
        if (
            configs.e_layers != configs.d_layers
            or configs.top_k > (configs.seq_len - 1) // 2
        ):
            raise ValueError(
                "ETSformer needs equal depths and enough non-DC frequencies for top_k"
            )
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.accepts_past = configs.tslib_compat
        self.enc_embedding = (
            _CausalEmbedding(configs)
            if not configs.tslib_compat
            else DataEmbedding(
                configs.enc_in,
                configs.d_model,
                configs.embed,
                configs.freq,
                configs.dropout,
            )
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    configs.d_model,
                    configs.n_heads,
                    configs.enc_in,
                    configs.seq_len,
                    self.pred_len,
                    configs.top_k,
                    dim_feedforward=configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ]
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    configs.d_model,
                    configs.n_heads,
                    configs.c_out,
                    self.pred_len,
                    dropout=configs.dropout,
                )
                for _ in range(configs.d_layers)
            ]
        )
        self.transform = Transform(sigma=0.2)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        with torch.no_grad():
            if self.training:
                x_enc = self.transform.transform(x_enc)
        res = self.enc_embedding(x_enc, x_mark_enc)
        level, growths, seasons = self.encoder(res, x_enc, attn_mask=None)
        growth, season = self.decoder(growths, seasons)
        preds = level[:, -1:] + growth + season
        return preds
