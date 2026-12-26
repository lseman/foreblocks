"""Forecasting components adapted from THUML models/TimeMixer.py. See package license."""

import torch
import torch.nn as nn

from ._layers.decomposition import series_decomp
from ._layers.embedding import DataEmbedding_wo_pos
from ._layers.normalization import Normalize
from .base import Forecast


class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """

    def __init__(self, configs):
        super().__init__()
        self.down_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                    ),
                )
                for i in range(configs.down_sampling_layers)
            ]
        )

    def forward(self, season_list):
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]
        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))
        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """

    def __init__(self, configs):
        super().__init__()
        self.up_sampling_layers = torch.nn.ModuleList(
            [
                nn.Sequential(
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window ** (i + 1),
                        configs.seq_len // configs.down_sampling_window**i,
                    ),
                    nn.GELU(),
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.seq_len // configs.down_sampling_window**i,
                    ),
                )
                for i in reversed(range(configs.down_sampling_layers))
            ]
        )

    def forward(self, trend_list):
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]
        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))
        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window
        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)
        self.channel_independence = configs.channel_independence
        self.decompsition = series_decomp(configs.moving_avg)
        if not configs.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
                nn.GELU(),
                nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
            )
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=configs.d_model, out_features=configs.d_ff),
            nn.GELU(),
            nn.Linear(in_features=configs.d_ff, out_features=configs.d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))
        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)
        out_list = []
        for ori, out_season, out_trend, length in zip(
            x_list, out_season_list, out_trend_list, length_list
        ):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class TimeMixer(Forecast):
    accepts_past = True

    def _build(self, configs):
        if (
            configs.moving_avg % 2 == 0
            or configs.seq_len
            // configs.down_sampling_window**configs.down_sampling_layers
            < 3
        ):
            raise ValueError(
                "TimeMixer needs an odd moving_avg and at least three observations at the coarsest scale"
            )
        self.configs = configs
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence
        self.pdm_blocks = nn.ModuleList(
            [PastDecomposableMixing(configs) for _ in range(configs.e_layers)]
        )
        self.preprocess = series_decomp(configs.moving_avg)
        self.enc_in = configs.enc_in
        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(
                1, configs.d_model, configs.embed, configs.freq, configs.dropout
            )
        else:
            self.enc_embedding = DataEmbedding_wo_pos(
                configs.enc_in,
                configs.d_model,
                configs.embed,
                configs.freq,
                configs.dropout,
            )
        self.layer = configs.e_layers
        self.normalize_layers = torch.nn.ModuleList(
            [
                Normalize(self.configs.enc_in, non_norm=not configs.use_norm)
                for i in range(configs.down_sampling_layers + 1)
            ]
        )
        self.predict_layers = torch.nn.ModuleList(
            [
                torch.nn.Linear(
                    configs.seq_len // configs.down_sampling_window**i, configs.pred_len
                )
                for i in range(configs.down_sampling_layers + 1)
            ]
        )
        if self.channel_independence:
            self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
        else:
            self.projection_layer = nn.Linear(configs.d_model, configs.c_out, bias=True)
            self.out_res_layers = torch.nn.ModuleList(
                [
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.seq_len // configs.down_sampling_window**i,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )
            self.regression_layers = torch.nn.ModuleList(
                [
                    torch.nn.Linear(
                        configs.seq_len // configs.down_sampling_window**i,
                        configs.pred_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ]
            )

    def out_projection(self, dec_out, i, out_res):
        dec_out = self.projection_layer(dec_out)
        out_res = out_res.permute(0, 2, 1)
        out_res = self.out_res_layers[i](out_res)
        out_res = self.regression_layers[i](out_res).permute(0, 2, 1)
        dec_out = dec_out + out_res
        return dec_out

    def pre_enc(self, x_list):
        if self.channel_independence:
            return (x_list, None)
        else:
            out1_list = []
            out2_list = []
            for x in x_list:
                x_1, x_2 = self.preprocess(x)
                out1_list.append(x_1)
                out2_list.append(x_2)
            return (out1_list, out2_list)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, _, channels = x_enc.shape
        windows = []
        markers = []
        for i, norm in enumerate(self.normalize_layers):
            if i:
                step = self.down_sampling_window
                x_enc = nn.functional.avg_pool1d(x_enc.transpose(1, 2), step).transpose(
                    1, 2
                )
                if x_mark_enc is not None:
                    x_mark_enc = x_mark_enc[:, ::step][:, : x_enc.size(1)]
            window, stats = norm(x_enc)
            if i == 0:
                original_stats = stats
            marker = x_mark_enc
            if self.channel_independence:
                window = window.transpose(1, 2).reshape(batch * channels, -1, 1)
                if marker is not None:
                    marker = marker.repeat_interleave(channels, dim=0)
            windows.append(window)
            markers.append(marker)
        seasonal, trends = self.pre_enc(windows)
        encoded = [
            self.enc_embedding(x, m) for x, m in zip(seasonal, markers, strict=True)
        ]
        for block in self.pdm_blocks:
            encoded = block(encoded)
        predictions = []
        for i, features in enumerate(encoded):
            y = self.predict_layers[i](features.transpose(1, 2)).transpose(1, 2)
            if self.channel_independence:
                y = (
                    self.projection_layer(y)
                    .reshape(batch, channels, self.pred_len)
                    .transpose(1, 2)
                )
            else:
                y = self.out_projection(y, i, trends[i])
            predictions.append(y)
        return self.normalize_layers[0].restore(
            torch.stack(predictions, dim=-1).sum(-1), original_stats
        )
