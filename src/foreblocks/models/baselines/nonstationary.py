"""Forecasting components adapted from THUML models/Nonstationary_Transformer.py. See package license."""

import torch
import torch.nn as nn

from ._layers.attention import AttentionLayer, DSAttention
from ._layers.embedding import DataEmbedding
from ._layers.transformer import Decoder, DecoderLayer, Encoder, EncoderLayer
from ._window import standardize
from .base import Forecast, ForecastConfig


class Projector(nn.Module):
    """
    MLP to learn the De-stationary factors
    Paper link: https://openreview.net/pdf?id=ucNDIDRNjjv
    """

    def __init__(
        self, enc_in, seq_len, hidden_dims, hidden_layers, output_dim, kernel_size=3
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.series_conv = self._conv(seq_len)
        layers = [nn.Linear(2 * enc_in, hidden_dims[0]), nn.ReLU()]
        for i in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dims[i], hidden_dims[i + 1]), nn.ReLU()]
        layers += [nn.Linear(hidden_dims[-1], output_dim, bias=False)]
        self.backbone = nn.Sequential(*layers)

    def _conv(self, length):
        return nn.Conv1d(
            length,
            1,
            self.kernel_size,
            padding=self.kernel_size // 2,
            padding_mode="circular",
            bias=False,
        )

    def forward(self, x, stats):
        batch_size = x.shape[0]
        x = self.series_conv(x)
        x = torch.cat([x, stats], dim=1)
        x = x.view(batch_size, -1)
        y = self.backbone(x)
        return y


class _Stationarization(Forecast):
    def _build_projectors(self, configs):
        self.tau_learner = Projector(
            enc_in=configs.enc_in,
            seq_len=configs.seq_len,
            hidden_dims=configs.p_hidden_dims,
            hidden_layers=configs.p_hidden_layers,
            output_dim=1,
        )
        self.delta_learner = Projector(
            enc_in=configs.enc_in,
            seq_len=configs.seq_len,
            hidden_dims=configs.p_hidden_dims,
            hidden_layers=configs.p_hidden_layers,
            output_dim=configs.seq_len,
        )

    def _stationarize(self, x):
        normalized, mean, std = standardize(x)
        tau = self.tau_learner(x.detach(), std).clamp(max=80.0).exp()
        delta = self.delta_learner(x.detach(), mean)
        return normalized, mean, std, tau, delta


class NonStationaryTransformer(_Stationarization):
    accepts_past = accepts_future = True
    decoder_input = True

    def _build(self, configs):
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.enc_embedding = DataEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        DSAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.dec_embedding = DataEmbedding(
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        DSAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    AttentionLayer(
                        DSAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True),
        )
        self._build_projectors(configs)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc, mean_enc, std_enc, tau, delta = self._stationarize(x_enc)
        x_dec_new = (
            torch.cat(
                [
                    x_enc[:, self.seq_len - self.label_len :, :],
                    torch.zeros_like(x_dec[:, -self.pred_len :, :]),
                ],
                dim=1,
            )
            .to(x_enc.device)
            .clone()
        )
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None, tau=tau, delta=delta)
        dec_out = self.dec_embedding(x_dec_new, x_mark_dec)
        dec_out = self.decoder(
            dec_out, enc_out, x_mask=None, cross_mask=None, tau=tau, delta=delta
        )
        dec_out = dec_out * std_enc + mean_enc
        return dec_out


class NonStationaryWrapper(_Stationarization):
    """Apply learned factors to a fixed-window head accepting tau and delta."""

    def __init__(self, wrapped_head: nn.Module, config: ForecastConfig):
        super().__init__(config)
        self.wrapped_head = wrapped_head

    def _build(self, configs):
        self._build_projectors(configs)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x, mean, std, tau, delta = self._stationarize(x_enc)
        y = self.wrapped_head(x, tau=tau, delta=delta)
        if y.shape != (len(x), self.config.pred_len, self.config.enc_in):
            raise ValueError(
                "Expected head to preserve input channels and return the configured horizon"
            )
        return y * std + mean
