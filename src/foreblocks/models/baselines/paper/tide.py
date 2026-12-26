"""Forecasting components adapted from THUML models/TiDE.py. See package license."""

import torch
import torch.nn as nn

from .base import TIME_FEATURES, Forecast


class ResBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.fc3 = nn.Linear(input_dim, output_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        self.ln = nn.LayerNorm(output_dim)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.dropout(out)
        out = out + self.fc3(x)
        out = self.ln(out)
        return out


class TiDE(Forecast):
    accepts_past = accepts_future = True

    def _build(self, configs, bias=True, feature_encode_dim=2):
        self.configs = configs
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.hidden_dim = configs.d_model
        self.res_hidden = configs.d_model
        self.encoder_num = configs.e_layers
        self.decoder_num = configs.d_layers
        self.freq = configs.freq
        self.feature_encode_dim = feature_encode_dim
        self.decode_dim = configs.c_out
        self.temporalDecoderHidden = configs.d_ff
        dropout = configs.dropout
        self.feature_dim = TIME_FEATURES[self.freq]
        flatten_dim = (
            self.seq_len + (self.seq_len + self.pred_len) * self.feature_encode_dim
        )
        self.feature_encoder = ResBlock(
            self.feature_dim, self.res_hidden, self.feature_encode_dim, dropout, bias
        )

        def hidden_blocks(count):
            def block():
                return ResBlock(
                    self.hidden_dim, self.res_hidden, self.hidden_dim, dropout, bias
                )

            if configs.tslib_compat:
                return [block()] * count
            return [block() for _ in range(count)]

        self.encoders = nn.Sequential(
            ResBlock(flatten_dim, self.res_hidden, self.hidden_dim, dropout, bias),
            *hidden_blocks(self.encoder_num - 1),
        )
        self.decoders = nn.Sequential(
            *hidden_blocks(self.decoder_num - 1),
            ResBlock(
                self.hidden_dim,
                self.res_hidden,
                self.decode_dim * self.pred_len,
                dropout,
                bias,
            ),
        )
        self.temporalDecoder = ResBlock(
            self.decode_dim + self.feature_encode_dim,
            self.temporalDecoderHidden,
            1,
            dropout,
            bias,
        )
        if not configs.tslib_compat:
            # A LayerNorm over a scalar erases all input dependence.
            self.temporalDecoder.ln = nn.Identity()
            if self.decode_dim * self.pred_len == 1:
                self.decoders[-1].ln = nn.Identity()
        self.residual_proj = nn.Linear(self.seq_len, self.pred_len, bias=bias)

    def _series(self, x_enc, feature):
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05
        )
        x_enc = x_enc / stdev
        hidden = self.encoders(
            torch.cat([x_enc, feature.reshape(feature.shape[0], -1)], dim=-1)
        )
        decoded = self.decoders(hidden).reshape(
            hidden.shape[0], self.pred_len, self.decode_dim
        )
        dec_out = self.temporalDecoder(
            torch.cat([feature[:, self.seq_len :], decoded], dim=-1)
        ).squeeze(-1) + self.residual_proj(x_enc)
        return dec_out * stdev + means

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, _, channels = x_enc.shape
        if x_mark_enc is None:
            features = x_enc.new_zeros(
                batch, self.seq_len + self.pred_len, self.feature_dim
            )
        else:
            features = torch.cat([x_mark_enc, x_mark_dec[:, -self.pred_len :]], dim=1)
        if self.config.tslib_compat:
            return torch.stack(
                [
                    self._series(x, self.feature_encoder(features))
                    for x in x_enc.unbind(-1)
                ],
                dim=-1,
            )
        encoded = self.feature_encoder(features).repeat_interleave(channels, dim=0)
        flat = x_enc.transpose(1, 2).reshape(batch * channels, self.seq_len)
        return (
            self._series(flat, encoded)
            .reshape(batch, channels, self.pred_len)
            .transpose(1, 2)
        )
