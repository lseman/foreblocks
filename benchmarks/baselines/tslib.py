"""Optional bridge to a trusted Time-Series-Library checkout on PYTHONPATH."""

import sys
from contextlib import redirect_stdout
from importlib import import_module
from types import SimpleNamespace

import torch
from torch import nn

OVERLAP = (
    "Autoformer",
    "Crossformer",
    "DLinear",
    "ETSformer",
    "FEDformer",
    "Informer",
    "iTransformer",
    "Nonstationary_Transformer",
    "PatchTST",
    "PAttn",
    "MultiPatchFormer",
    "TimeFilter",
    "TemporalFusionTransformer",
    "TiDE",
    "TimeMixer",
    "TimesNet",
    "TimeXer",
    "TSMixer",
    "SegRNN",
)
EXTRA = ("FreTS", "LightTS", "Transformer")


def config(horizon):
    return SimpleNamespace(
        task_name="long_term_forecast",
        data="ETTh1",
        seq_len=96,
        label_len=48,
        pred_len=horizon,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=32,
        n_heads=4,
        d_ff=64,
        e_layers=1,
        d_layers=1,
        dropout=0.0,
        activation="gelu",
        factor=3,
        embed="timeF",
        freq="h",
        moving_avg=25,
        distil=False,
        features="M",
        use_norm=True,
        patch_len=16,
        alpha=0.1,
        top_p=0.5,
        pos=True,
        seg_len=8,
        p_hidden_dims=[32, 32],
        p_hidden_layers=2,
        top_k=3,
        num_kernels=3,
        channel_independence=1,
        decomp_method="moving_avg",
        down_sampling_layers=1,
        down_sampling_method="avg",
        down_sampling_window=2,
    )


class Reference(nn.Module):
    """Adapt the four-argument THUML API to target-only hourly ETT windows."""

    def __init__(self, name, horizon):
        super().__init__()
        if name not in OVERLAP + EXTRA:
            raise ValueError(name)
        self.name = name
        self.cfg = config(horizon)
        # Some reference constructors print diagnostics. Keep CSV output clean.
        with redirect_stdout(sys.stderr):
            self.model = import_module("models." + name).Model(self.cfg)

    def forward(self, x):
        cfg = self.cfg
        decoder = torch.cat(
            (x[:, -cfg.label_len :], x.new_zeros(len(x), cfg.pred_len, cfg.enc_in)),
            dim=1,
        )
        past = future = None
        if self.name == "TemporalFusionTransformer":
            past = x.new_zeros(len(x), cfg.seq_len, 4)
            future = x.new_zeros(len(x), decoder.size(1), 4)
        output = self.model(x, past, decoder, future)
        # THUML TFT prepends a zero placeholder for the entire history.
        if self.name == "TemporalFusionTransformer":
            return output[:, cfg.seq_len :]
        return output
