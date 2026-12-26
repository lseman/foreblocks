"""Forecasting components adapted from THUML models/Informer.py. See package license."""

import torch
import torch.nn as nn

from ._layers.attention import AttentionLayer, FullAttention, ProbAttention
from ._layers.embedding import DataEmbedding
from ._layers.transformer import ConvLayer, Decoder, DecoderLayer, Encoder, EncoderLayer
from .base import Forecast


class Informer(Forecast):
    accepts_past = accepts_future = decoder_input = True

    def _build(self, configs):
        self.pred_len = configs.pred_len
        self.label_len = configs.label_len
        self.enc_embedding = DataEmbedding(
            configs.enc_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
            bias=True,
        )
        self.dec_embedding = DataEmbedding(
            configs.dec_in,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout,
            bias=True,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        ProbAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            time_first=True,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for level in range(configs.e_layers)
            ],
            [
                ConvLayer(configs.d_model, padding=1)
                for level in range(configs.e_layers - 1)
            ]
            if configs.distil and configs.e_layers > 1
            else None,
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        ProbAttention(
                            True,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=False,
                        ),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    AttentionLayer(
                        FullAttention(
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
                for level in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
        )
        self.projection = nn.Linear(configs.d_model, configs.c_out)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None)
        return self.projection(dec_out)
