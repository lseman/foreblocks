"""Forecasting components adapted from THUML models/FEDformer.py. See package license."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._layers.correlation import AutoCorrelationLayer
from ._layers.embedding import DataEmbedding
from ._layers.fourier import FourierBlock, FourierCrossAttention
from ._layers.seasonal import (
    Decoder,
    DecoderLayer,
    Encoder,
    EncoderLayer,
    my_Layernorm,
    series_decomp,
)
from .base import Forecast


class FEDformer(Forecast):
    accepts_past = accepts_future = True
    decoder_input = True

    def _build(self, configs):
        if (
            configs.moving_avg % 2 == 0
            or min(configs.seq_len, configs.label_len + configs.pred_len) < 2
        ):
            raise ValueError(
                "Use an odd moving average and at least two steps per Fourier block"
            )
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.mode_select = "random"
        self.modes = 32
        self.decomp = series_decomp(configs.moving_avg)
        self.enc_embedding = DataEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.dec_embedding = DataEmbedding(
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        encoder_self_att = FourierBlock(
            in_channels=configs.d_model,
            out_channels=configs.d_model,
            n_heads=configs.n_heads,
            seq_len=self.seq_len,
            modes=self.modes,
            mode_select_method=self.mode_select,
        )
        decoder_self_att = FourierBlock(
            in_channels=configs.d_model,
            out_channels=configs.d_model,
            n_heads=configs.n_heads,
            seq_len=self.label_len + self.pred_len,
            modes=self.modes,
            mode_select_method=self.mode_select,
        )
        decoder_cross_att = FourierCrossAttention(
            in_channels=configs.d_model,
            out_channels=configs.d_model,
            seq_len_q=self.label_len + self.pred_len,
            seq_len_kv=self.seq_len,
            modes=self.modes,
            mode_select_method=self.mode_select,
            num_heads=configs.n_heads,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        encoder_self_att, configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model),
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        decoder_self_att, configs.d_model, configs.n_heads
                    ),
                    AutoCorrelationLayer(
                        decoder_cross_att, configs.d_model, configs.n_heads
                    ),
                    configs.d_model,
                    configs.c_out,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True),
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        mean = x_enc.mean(1, keepdim=True).expand(-1, self.pred_len, -1)
        seasonal_init, trend_init = self.decomp(x_enc)
        trend_init = torch.cat(
            [trend_init[:, self.seq_len - self.label_len :, :], mean], dim=1
        )
        seasonal_init = F.pad(
            seasonal_init[:, self.seq_len - self.label_len :, :],
            (0, 0, 0, self.pred_len),
        )
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        dec_out = self.dec_embedding(seasonal_init, x_mark_dec)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        seasonal_part, trend_part = self.decoder(
            dec_out, enc_out, x_mask=None, cross_mask=None, trend=trend_init
        )
        dec_out = trend_part + seasonal_part
        return dec_out
