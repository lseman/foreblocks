"""Forecasting components adapted from THUML models/PatchTST.py. See package license."""

import torch
from torch import nn

from ._layers.attention import AttentionLayer, FullAttention
from ._layers.embedding import FlattenHead, PatchEmbedding
from ._layers.transformer import Encoder, EncoderLayer
from ._window import standardize
from .base import Forecast


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False):
        super().__init__()
        self.dims, self.contiguous = (dims, contiguous)

    def forward(self, x):
        if self.contiguous:
            return x.transpose(*self.dims).contiguous()
        else:
            return x.transpose(*self.dims)


def _patch_encoder(configs, depth, norm):
    return Encoder(
        [
            EncoderLayer(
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
            for level in range(depth)
        ],
        norm_layer=norm,
    )


class PatchTST(Forecast):
    def _build(self, configs):
        if configs.stride > configs.patch_len or configs.seq_len < configs.patch_len:
            raise ValueError("Expected stride <= patch_len <= seq_len")
        patch_len, stride = (configs.patch_len, configs.stride)
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout
        )
        self.encoder = _patch_encoder(
            configs,
            configs.e_layers,
            nn.Sequential(
                Transpose(1, 2), nn.BatchNorm1d(configs.d_model), Transpose(1, 2)
            ),
        )
        self.head_nf = configs.d_model * int((configs.seq_len - patch_len) / stride + 2)
        self.head = FlattenHead(
            configs.enc_in, self.head_nf, configs.pred_len, head_dropout=configs.dropout
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc, means, stdev = standardize(x_enc, detach_scale=False)
        x_enc = x_enc.permute(0, 2, 1)
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out, attns = self.encoder(enc_out)
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        )
        enc_out = enc_out.permute(0, 1, 3, 2)
        dec_out = self.head(enc_out)
        dec_out = dec_out.permute(0, 2, 1)
        dec_out = dec_out * stdev
        dec_out = dec_out + means
        return dec_out


class PAttn(Forecast):
    """Single-layer patch attention without positional encoding (THUML PAttn)."""

    def _build(self, cfg):
        if not cfg.stride <= cfg.patch_len <= cfg.seq_len:
            raise ValueError("Expected stride <= patch_len <= seq_len")
        count = (cfg.seq_len - cfg.patch_len) // cfg.stride + 2
        self.pad = nn.ReplicationPad1d((0, cfg.stride))
        self.in_layer = nn.Linear(cfg.patch_len, cfg.d_model)
        self.encoder = _patch_encoder(cfg, 1, nn.LayerNorm(cfg.d_model))
        self.out_layer = nn.Linear(count * cfg.d_model, cfg.pred_len)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        normalized, mean, scale = standardize(x_enc, detach_scale=False)
        x = self.pad(normalized.mT)
        patches = x.unfold(-1, self.config.patch_len, self.config.stride)
        encoded, _ = self.encoder(self.in_layer(patches.flatten(0, 1)))
        y = self.out_layer(encoded.flatten(1)).view(*x.shape[:2], -1)
        return y.mT * scale + mean
