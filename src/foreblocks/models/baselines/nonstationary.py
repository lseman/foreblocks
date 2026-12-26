"""Forecasting components adapted from THUML models/Nonstationary_Transformer.py. See package license."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._layers.attention import AttentionLayer, DSAttention
from ._layers.embedding import DataEmbedding
from ._layers.transformer import Decoder, DecoderLayer, Encoder, EncoderLayer
from .base import Forecast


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
        if seq_len is None:
            # Generic wrappers may see different context lengths.
            self._series_convs = nn.ModuleDict()
        else:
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
        if hasattr(self, "_series_convs"):
            key = str(x.size(1))
            if key not in self._series_convs:
                self._series_convs[key] = self._conv(x.size(1)).to(x)
            x = self._series_convs[key](x)
        else:
            x = self.series_conv(x)
        x = torch.cat([x, stats], dim=1)
        x = x.view(batch_size, -1)
        y = self.backbone(x)
        return y


class NonStationaryTransformer(Forecast):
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

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_raw = x_enc.clone().detach()
        mean_enc = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - mean_enc
        std_enc = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05
        ).detach()
        x_enc = x_enc / std_enc
        tau = self.tau_learner(x_raw, std_enc)
        threshold = 80.0
        tau_clamped = torch.clamp(tau, max=threshold)
        tau = tau_clamped.exp()
        delta = self.delta_learner(x_raw, mean_enc)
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


class NonStationaryWrapper(nn.Module):
    @staticmethod
    def _match_stats(stats: torch.Tensor, channels: int) -> torch.Tensor:
        if stats.size(-1) == channels:
            return stats
        if channels == 1:
            return stats.mean(dim=-1, keepdim=True)
        if stats.size(-1) == 1:
            return stats.expand(-1, -1, channels)
        repeats = math.ceil(channels / stats.size(-1))
        return stats.repeat(1, 1, repeats)[..., :channels]

    def __init__(
        self,
        wrapped_head: nn.Module,
        tau_threshold: float = 80.0,
    ):
        super().__init__()
        self.wrapped_head = wrapped_head
        self.tau_threshold = tau_threshold

        config = getattr(wrapped_head, "config", None)
        channels = getattr(config, "enc_in", getattr(wrapped_head, "in_channels", 1))
        self.tau_learner = Projector(channels, None, [256, 128], 2, 1)
        self.delta_learner = Projector(channels, None, [256, 128], 2, 512)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L_in, C_in = x.shape
        raw = x

        # ---- Stationarize ----
        mean = x.mean(dim=1, keepdim=True).detach()  # [B, 1, C]
        x_centered = x - mean
        std = torch.sqrt(
            torch.var(x_centered, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()  # [B, 1, C]
        x_norm = x_centered / std  # [B, L, C]

        # ---- Learn factors ----
        tau = self.tau_learner(raw, std)  # [B, 1]
        tau = torch.clamp(tau, min=-self.tau_threshold, max=self.tau_threshold).exp()
        delta = self.delta_learner(raw, mean)
        if delta.size(1) != L_in:
            delta = F.interpolate(
                delta.unsqueeze(1),
                size=L_in,
                mode="linear",
                align_corners=False,
            ).squeeze(1)

        # ---- Call wrapped head ----
        try:
            y = self.wrapped_head(x_norm, tau=tau, delta=delta)
        except TypeError:
            y = self.wrapped_head(x_norm)

        # ---- Denormalize ----
        out_std = self._match_stats(std, y.size(-1))
        out_mean = self._match_stats(mean, y.size(-1))
        return y * out_std + out_mean
