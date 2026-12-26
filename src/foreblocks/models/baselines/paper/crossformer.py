"""Forecasting components adapted from THUML models/Crossformer.py. See package license."""

from math import ceil

import torch
import torch.nn as nn
from einops import rearrange, repeat

from .attention import AttentionLayer, FullAttention, TwoStageAttentionLayer
from .base import Forecast
from .cross_scale import Decoder, DecoderLayer, Encoder, scale_block
from .embedding import PatchEmbedding


class _SegmentEmbedding(nn.Module):
    """Project each variable's non-overlapping segments separately."""

    def __init__(self, length, width):
        super().__init__()
        self.linear = nn.Linear(length, width)

    def forward(self, x):
        return self.linear(
            x.transpose(1, 2).unflatten(-1, (-1, self.linear.in_features))
        )


class CrossFormer(Forecast):
    def _build(self, configs):
        self.enc_in = configs.enc_in
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.seg_len = configs.seg_len
        self.win_size = configs.merge_size
        self.pad_in_len = ceil(1.0 * configs.seq_len / self.seg_len) * self.seg_len
        self.pad_out_len = ceil(1.0 * configs.pred_len / self.seg_len) * self.seg_len
        self.in_seg_num = self.pad_in_len // self.seg_len
        self.out_seg_num = ceil(
            self.in_seg_num / self.win_size ** (configs.e_layers - 1)
        )
        self.head_nf = configs.d_model * self.out_seg_num
        self.enc_value_embedding = (
            _SegmentEmbedding(self.seg_len, configs.d_model)
            if not configs.tslib_compat
            else PatchEmbedding(
                configs.d_model,
                self.seg_len,
                self.seg_len,
                self.pad_in_len - configs.seq_len,
                0,
            )
        )
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, configs.enc_in, self.in_seg_num, configs.d_model)
        )
        self.pre_norm = nn.LayerNorm(configs.d_model)
        self.encoder = Encoder(
            [
                scale_block(
                    configs,
                    1 if level == 0 else self.win_size,
                    configs.d_model,
                    configs.n_heads,
                    configs.d_ff,
                    1,
                    configs.dropout,
                    self.in_seg_num
                    if level == 0
                    else ceil(self.in_seg_num / self.win_size**level),
                    configs.factor,
                )
                for level in range(configs.e_layers)
            ]
        )
        self.dec_pos_embedding = nn.Parameter(
            torch.randn(
                1, configs.enc_in, self.pad_out_len // self.seg_len, configs.d_model
            )
        )
        self.decoder = Decoder(
            [
                DecoderLayer(
                    TwoStageAttentionLayer(
                        configs,
                        self.pad_out_len // self.seg_len,
                        configs.factor,
                        configs.d_model,
                        configs.n_heads,
                        configs.d_ff,
                        configs.dropout,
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
                    self.seg_len,
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                )
                for level in range(configs.e_layers + 1)
            ]
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.config.tslib_compat:
            x_enc, n_vars = self.enc_value_embedding(x_enc.transpose(1, 2))
            x_enc = rearrange(x_enc, "(b d) n w -> b d n w", d=n_vars)
        else:
            extra = self.pad_in_len - self.seq_len
            if extra:
                x_enc = torch.cat((x_enc[:, :1].expand(-1, extra, -1), x_enc), 1)
            x_enc = self.enc_value_embedding(x_enc)
        x_enc = x_enc + self.enc_pos_embedding
        x_enc = self.pre_norm(x_enc)
        enc_out, attns = self.encoder(x_enc)
        dec_in = repeat(
            self.dec_pos_embedding,
            "b ts_d l d -> (repeat b) ts_d l d",
            repeat=x_enc.shape[0],
        )
        dec_out = self.decoder(dec_in, enc_out)
        return dec_out if self.config.tslib_compat else dec_out[:, : self.pred_len]
