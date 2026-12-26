"""Forecasting components adapted from THUML models/TemporalFusionTransformer.py. See package license."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ._layers.embedding import DataEmbedding
from .base import TIME_FEATURES, Forecast, ForecastConfig


class TFTTimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super().__init__()
        d_inp = TIME_FEATURES[freq]
        self.embed = nn.ModuleList(
            [nn.Linear(1, d_model, bias=False) for _ in range(d_inp)]
        )

    def forward(self, x):
        return torch.stack(
            [embed(x[:, :, i].unsqueeze(-1)) for i, embed in enumerate(self.embed)],
            dim=-2,
        )


class _ValueEmbedding(DataEmbedding):
    """Calendar features enter via the known-variable selector only."""

    def __init__(self, config):
        super().__init__(1, config.d_model, dropout=config.dropout)
        self.temporal_embedding = None


class TFTEmbedding(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.static_pos = configs.static_indices
        self.observed_pos = range(configs.enc_in)
        self.static_len = len(self.static_pos)
        self.observed_len = len(self.observed_pos)
        self.static_embedding = (
            nn.ModuleList([_ValueEmbedding(configs) for _ in range(self.static_len)])
            if self.static_len
            else None
        )
        self.observed_embedding = nn.ModuleList(
            [_ValueEmbedding(configs) for _ in range(self.observed_len)]
        )
        self.known_embedding = TFTTimeFeatureEmbedding(
            configs.d_model, configs.embed, configs.freq
        )

    def forward(self, x_enc, x_mark_enc, raw, x_mark_dec):
        if self.static_len:
            static_input = torch.stack(
                [
                    embed(raw[:, :1, self.static_pos[i]].unsqueeze(-1), None).squeeze(1)
                    for i, embed in enumerate(self.static_embedding)
                ],
                dim=-2,
            )
        else:
            static_input = None
        observed_input = torch.stack(
            [
                embed(x_enc[:, :, self.observed_pos[i]].unsqueeze(-1), None)
                for i, embed in enumerate(self.observed_embedding)
            ],
            dim=-2,
        )
        x_mark = torch.cat([x_mark_enc, x_mark_dec[:, -self.pred_len :, :]], dim=-2)
        known_input = self.known_embedding(x_mark)
        return (static_input, observed_input, known_input)


class GLU(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, output_size)
        self.fc2 = nn.Linear(input_size, output_size)
        self.glu = nn.GLU()

    def forward(self, x):
        a = self.fc1(x)
        b = self.fc2(x)
        return self.glu(torch.cat([a, b], dim=-1))


class GateAddNorm(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.glu = GLU(input_size, input_size)
        self.projection = (
            nn.Linear(input_size, output_size)
            if input_size != output_size
            else nn.Identity()
        )
        self.layer_norm = nn.LayerNorm(output_size)

    def forward(self, x, skip_a):
        x = self.glu(x)
        x = x + skip_a
        return self.layer_norm(self.projection(x))


class GRN(nn.Module):
    def __init__(
        self, input_size, output_size, hidden_size=None, context_size=None, dropout=0.0
    ):
        super().__init__()
        hidden_size = input_size if hidden_size is None else hidden_size
        self.lin_a = nn.Linear(input_size, hidden_size)
        self.lin_c = (
            nn.Linear(context_size, hidden_size) if context_size is not None else None
        )
        self.lin_i = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.project_a = (
            nn.Linear(input_size, hidden_size)
            if hidden_size != input_size
            else nn.Identity()
        )
        self.gate = GateAddNorm(hidden_size, output_size)

    def forward(self, a: Tensor, c: Tensor | None = None):
        x = self.lin_a(a)
        if c is not None:
            x = x + self.lin_c(c).unsqueeze(1)
        x = F.elu(x)
        x = self.lin_i(x)
        x = self.dropout(x)
        return self.gate(x, self.project_a(a))


class VariableSelectionNetwork(nn.Module):
    def __init__(self, d_model, variable_num, dropout=0.0):
        super().__init__()
        self.joint_grn = GRN(
            d_model * variable_num,
            variable_num,
            hidden_size=d_model,
            context_size=d_model,
            dropout=dropout,
        )
        self.variable_grns = nn.ModuleList(
            [GRN(d_model, d_model, dropout=dropout) for _ in range(variable_num)]
        )

    def forward(self, x: Tensor, context: Tensor | None = None):
        x_flattened = torch.flatten(x, start_dim=-2)
        selection_weights = self.joint_grn(x_flattened, context)
        selection_weights = F.softmax(selection_weights, dim=-1)
        x_processed = torch.stack(
            [grn(x[..., i, :]) for i, grn in enumerate(self.variable_grns)], dim=-1
        )
        selection_result = torch.matmul(
            x_processed, selection_weights.unsqueeze(-1)
        ).squeeze(-1)
        return selection_result


class StaticCovariateEncoder(nn.Module):
    def __init__(self, d_model, static_len, dropout=0.0):
        super().__init__()
        self.static_vsn = (
            VariableSelectionNetwork(d_model, static_len) if static_len else None
        )
        self.grns = nn.ModuleList(
            [GRN(d_model, d_model, dropout=dropout) for _ in range(4)]
        )

    def forward(self, static_input):
        if static_input is not None:
            static_features = self.static_vsn(static_input)
            return [grn(static_features) for grn in self.grns]
        else:
            return [None] * 4


class InterpretableMultiHeadAttention(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.n_heads = configs.n_heads
        assert configs.d_model % configs.n_heads == 0
        self.d_head = configs.d_model // configs.n_heads
        self.qkv_linears = nn.Linear(
            configs.d_model, (2 * self.n_heads + 1) * self.d_head, bias=False
        )
        self.out_projection = nn.Linear(self.d_head, configs.d_model, bias=False)
        self.out_dropout = nn.Dropout(configs.dropout)
        self.scale = self.d_head ** (-0.5)
        example_len = configs.seq_len + configs.pred_len
        self.register_buffer(
            "mask", torch.triu(torch.full((example_len, example_len), float("-inf")), 1)
        )

    def forward(self, x):
        B, T, d_model = x.shape
        qkv = self.qkv_linears(x)
        q, k, v = qkv.split(
            (self.n_heads * self.d_head, self.n_heads * self.d_head, self.d_head),
            dim=-1,
        )
        q = q.view(B, T, self.n_heads, self.d_head)
        k = k.view(B, T, self.n_heads, self.d_head)
        v = v.view(B, T, self.d_head)
        attention_score = torch.matmul(q.permute((0, 2, 1, 3)), k.permute((0, 2, 3, 1)))
        attention_score.mul_(self.scale)
        attention_score = attention_score + self.mask
        attention_prob = F.softmax(attention_score, dim=3)
        attention_out = torch.matmul(attention_prob, v.unsqueeze(1))
        attention_out = torch.mean(attention_out, dim=1)
        out = self.out_projection(attention_out)
        out = self.out_dropout(out)
        return out


class TemporalFusionDecoder(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.history_encoder = nn.LSTM(
            configs.d_model, configs.d_model, batch_first=True
        )
        self.future_encoder = nn.LSTM(
            configs.d_model, configs.d_model, batch_first=True
        )
        self.gate_after_lstm = GateAddNorm(configs.d_model, configs.d_model)
        self.enrichment_grn = GRN(
            configs.d_model,
            configs.d_model,
            context_size=configs.d_model,
            dropout=configs.dropout,
        )
        self.attention = InterpretableMultiHeadAttention(configs)
        self.gate_after_attention = GateAddNorm(configs.d_model, configs.d_model)
        self.position_wise_grn = GRN(
            configs.d_model, configs.d_model, dropout=configs.dropout
        )
        self.gate_final = GateAddNorm(configs.d_model, configs.d_model)
        self.out_projection = nn.Linear(configs.d_model, configs.c_out)

    def forward(self, history_input, future_input, c_c, c_h, c_e):
        c = (
            (c_c.unsqueeze(0), c_h.unsqueeze(0))
            if c_c is not None and c_h is not None
            else None
        )
        historical_features, state = self.history_encoder(history_input, c)
        future_features, _ = self.future_encoder(future_input, state)
        temporal_input = torch.cat([history_input, future_input], dim=1)
        temporal_features = torch.cat([historical_features, future_features], dim=1)
        temporal_features = self.gate_after_lstm(temporal_features, temporal_input)
        enriched_features = self.enrichment_grn(temporal_features, c_e)
        attention_out = self.attention(enriched_features)
        attention_out = self.gate_after_attention(
            attention_out[:, -self.pred_len :], enriched_features[:, -self.pred_len :]
        )
        out = self.position_wise_grn(attention_out)
        out = self.gate_final(out, temporal_features[:, -self.pred_len :])
        return self.out_projection(out)


class TemporalFusionTransformer(Forecast):
    """Recurrent TFT with optional direct quantiles in [B, horizon, channel, quantile] order."""

    def __init__(
        self, config: ForecastConfig, *, quantiles: tuple[float, ...] | None = None
    ):
        super().__init__(config)
        self.quantiles = quantiles
        if quantiles is not None:
            if (
                not quantiles
                or sorted(set(quantiles)) != list(quantiles)
                or not all(0 < q < 1 for q in quantiles)
            ):
                raise ValueError("Specify strictly increasing quantiles in (0, 1)")
            self.temporal_fusion_decoder.out_projection = nn.Linear(
                config.d_model, config.enc_in * len(quantiles)
            )

    accepts_past = accepts_future = True
    decoder_input = True

    def _build(self, configs):
        self.configs = configs
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.static_len = len(configs.static_indices)
        self.observed_len = configs.enc_in
        self.known_len = TIME_FEATURES[configs.freq]
        self.embedding = TFTEmbedding(configs)
        self.static_encoder = StaticCovariateEncoder(configs.d_model, self.static_len)
        self.history_vsn = VariableSelectionNetwork(
            configs.d_model, self.observed_len + self.known_len
        )
        self.future_vsn = VariableSelectionNetwork(configs.d_model, self.known_len)
        self.temporal_fusion_decoder = TemporalFusionDecoder(configs)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        raw = x_enc
        if x_mark_enc is None:
            x_mark_enc = x_enc.new_zeros(len(x_enc), self.seq_len, self.known_len)
            x_mark_dec = x_enc.new_zeros(len(x_enc), self.pred_len, self.known_len)
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-05
        )
        x_enc = x_enc / stdev
        static_input, observed_input, known_input = self.embedding(
            x_enc, x_mark_enc, raw, x_mark_dec
        )
        c_s, c_c, c_h, c_e = self.static_encoder(static_input)
        history_input = torch.cat(
            [observed_input, known_input[:, : self.seq_len]], dim=-2
        )
        future_input = known_input[:, self.seq_len :]
        history_input = self.history_vsn(history_input, c_s)
        future_input = self.future_vsn(future_input, c_s)
        dec_out = self.temporal_fusion_decoder(
            history_input, future_input, c_c, c_h, c_e
        )
        if self.quantiles is not None:
            dec_out = dec_out.unflatten(-1, (self.config.enc_in, len(self.quantiles)))
            return dec_out * stdev.unsqueeze(-1) + means.unsqueeze(-1)
        return dec_out * stdev + means
