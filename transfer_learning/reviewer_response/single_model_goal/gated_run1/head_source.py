"""foreblocks.nn.heads.blocks.multiscale_conv_head.

Multi-scale pyramid head with recursive pooling, spectral filtering, and coarse-to-fine fusion.

Builds a downsampling pyramid via average pooling, applies optional per-scale
learnable FFT filters, then fuses scales from coarse to fine with channel-wise
projections and optional NHITS-style residual refinement. Use when you need
hierarchical multi-scale feature extraction that captures both local and global
temporal structure.

Core API:
- MultiScalePyramid: recursive pyramid with spectral filters and hierarchical fusion
- MultiScalePyramidHead: BaseHead wrapper

"""

from __future__ import annotations

import math
import operator

import torch
import torch.fft as fft
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.heads.base import BaseHead
from foreblocks.studio.node_spec import node

# ──────────────────────────────────────────────────────────────────────────────
# Multi-Scale Pyramid + (optional) Frequency-Domain Filtering + Hierarchical Fuse
# + (optional) Parallel Channel Mixer (feature mixing) summed at the end
# Input/Output: [B, T, F]
# ──────────────────────────────────────────────────────────────────────────────


class _ScaleFFTFilter(nn.Module):
    def __init__(self, feature_dim: int, seq_len: int, init: str = "identity"):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.seq_len = int(seq_len)
        self.freq_bins = self.seq_len // 2 + 1

        # Store complex weights as (real, imag) to avoid dtype/device gotchas.
        # Shape: [F, freq_bins, 2]
        self.H = nn.Parameter(torch.zeros(self.feature_dim, self.freq_bins, 2))

        if init == "identity":
            # identity filter => multiply by 1+0j
            with torch.no_grad():
                self.H[..., 0].fill_(1.0)
                self.H[..., 1].zero_()
        elif init == "small":
            with torch.no_grad():
                self.H[..., 0].fill_(1.0)
                self.H[..., 1].normal_(mean=0.0, std=1e-3)
        else:
            raise ValueError(f"Unknown init={init!r}. Use 'identity' or 'small'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,F]
        B, T, Fdim = x.shape
        assert Fdim == self.feature_dim, (Fdim, self.feature_dim)
        assert self.seq_len == T, (T, self.seq_len)

        # rFFT along time dimension
        X = fft.rfft(x, dim=1, norm="ortho")  # [B, freq_bins, F]

        Hr = self.H[..., 0]  # [F, freq_bins]
        Hi = self.H[..., 1]  # [F, freq_bins]
        Hc = torch.complex(Hr, Hi).transpose(0, 1)  # [freq_bins, F]

        Y = X * Hc.unsqueeze(0)  # [B, freq_bins, F]
        y = fft.irfft(Y, n=self.seq_len, dim=1, norm="ortho")  # [B, T, F]
        return y


class _ChannelwiseProj(nn.Module):
    def __init__(self, feature_dim: int, dropout: float = 0.0):
        super().__init__()
        self.dw1x1 = nn.Conv1d(
            feature_dim, feature_dim, kernel_size=1, groups=feature_dim, bias=True
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()

        # Start close to identity-ish behavior
        nn.init.zeros_(self.dw1x1.bias)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: [B,F,T]
        return self.drop(self.act(self.dw1x1(y)))


class _ChannelMixer(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        *,
        mixer_type: str = "mlp",
        hidden_mult: float = 2.0,
        dropout: float = 0.0,
        residual: bool = True,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.mixer_type = str(mixer_type).lower()
        self.residual = bool(residual)
        p = float(dropout)

        if self.mixer_type == "mlp":
            hidden = max(4, int(round(self.feature_dim * float(hidden_mult))))
            self.ln = nn.LayerNorm(self.feature_dim)
            self.fc1 = nn.Linear(self.feature_dim, hidden, bias=True)
            self.act = nn.GELU()
            self.drop = nn.Dropout(p) if p > 0 else nn.Identity()
            self.fc2 = nn.Linear(hidden, self.feature_dim, bias=True)

            # mild stability: start close to 0 update
            nn.init.zeros_(self.fc2.bias)

        elif self.mixer_type in ("conv", "conv1x1", "1x1"):
            # Mix channels (groups=1) across feature dim, per time position.
            self.conv = nn.Conv1d(
                self.feature_dim, self.feature_dim, kernel_size=1, bias=True
            )
            self.act = nn.GELU()
            self.drop = nn.Dropout(p) if p > 0 else nn.Identity()
            nn.init.zeros_(self.conv.bias)

        else:
            raise ValueError(
                f"Unknown channel mixer_type={mixer_type!r}. Use 'mlp' or 'conv1x1'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,F]
        if x.ndim != 3 or x.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected [B,T,{self.feature_dim}], got {tuple(x.shape)}")

        if self.mixer_type == "mlp":
            y = self.ln(x)
            y = self.fc1(y)
            y = self.act(y)
            y = self.drop(y)
            y = self.fc2(y)
            return (x + y) if self.residual else y

        # conv1x1 path
        xt = x.transpose(1, 2)  # [B,F,T]
        y = self.conv(xt)
        y = self.act(y)
        y = self.drop(y)
        y = y.transpose(1, 2)  # [B,T,F]
        return (x + y) if self.residual else y


class _ResidualRefinementBlock(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        hidden_mult: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        hidden_dim = max(4, int(round(self.feature_dim * float(hidden_mult))))
        p = float(dropout)

        self.net = nn.Sequential(
            nn.Conv1d(self.feature_dim * 3, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Dropout(p) if p > 0 else nn.Identity(),
            nn.Conv1d(hidden_dim, self.feature_dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
        if fine.shape != coarse.shape:
            raise ValueError(
                f"fine and coarse tensors must share shape, got {tuple(fine.shape)} and {tuple(coarse.shape)}"
            )
        residual = fine - coarse
        features = torch.cat([fine, coarse, residual], dim=-1).transpose(1, 2)
        delta = self.net(features).transpose(1, 2)
        return coarse + delta


class MultiScalePyramid(nn.Module):
    """Spectral pyramid with optional eager initialization for a fixed input length.

    Supply ``seq_len`` before constructing an optimizer so all spectral and
    fusion parameters are registered. Without it, the legacy lazy build is
    retained and callers must materialize the head before creating an optimizer.

    ``fusion_mode="weighted"`` learns a sigmoid weight for each fine/coarse
    fusion step. ``residual_scale_init`` enables the bounded correction
    ``x + tanh(residual_logit) * (fused - x)``; zero starts as an identity.
    Both options are disabled by default to preserve existing checkpoints.
    """

    def __init__(
        self,
        feature_dim: int,
        *,
        seq_len: int | None = None,
        num_scales: int = 4,
        pool_factor: int = 2,
        use_fft_filter: bool = True,
        fft_init: str = "identity",
        fuse_dropout: float = 0.0,
        keep_input_residual: bool = True,
        fusion_mode: str = "add",
        fine_weight_init: float = 0.5,
        residual_scale_init: float | None = None,
        # ── New: parallel channel mixer branch ────────────────────────────────
        use_channel_mixer: bool = False,
        channel_mixer_type: str = "mlp",  # "mlp" | "conv1x1"
        channel_mixer_hidden_mult: float = 2.0,  # only for mlp
        channel_mixer_dropout: float = 0.0,
        channel_mixer_residual: bool = True,
        use_nhits_style_refinement: bool = False,
        interpolation_mode: str = "linear",
        refinement_hidden_mult: float = 2.0,
        refinement_dropout: float = 0.0,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_scales = int(num_scales)
        self.pool_factor = int(pool_factor)
        self.use_fft_filter = bool(use_fft_filter)
        self.keep_input_residual = bool(keep_input_residual)
        self.use_nhits_style_refinement = bool(use_nhits_style_refinement)
        self.interpolation_mode = str(interpolation_mode)
        self.refinement_hidden_mult = float(refinement_hidden_mult)
        self.refinement_dropout = float(refinement_dropout)
        self.fusion_mode = str(fusion_mode).lower()
        if self.fusion_mode not in {"add", "weighted"}:
            raise ValueError("fusion_mode must be 'add' or 'weighted'")
        if not 0.0 < fine_weight_init < 1.0:
            raise ValueError("fine_weight_init must be between zero and one")
        if self.fusion_mode == "weighted" and self.use_nhits_style_refinement:
            raise ValueError(
                "weighted fusion cannot be combined with NHITS-style refinement"
            )
        if residual_scale_init is not None:
            if (
                not math.isfinite(residual_scale_init)
                or abs(residual_scale_init) >= 1.0
            ):
                raise ValueError(
                    "residual_scale_init must be finite and between -1 and 1"
                )
            if not self.keep_input_residual:
                raise ValueError(
                    "residual_scale_init requires keep_input_residual=True"
                )

        self.use_channel_mixer = bool(use_channel_mixer)
        self._chan_mixer: nn.Module = (
            _ChannelMixer(
                self.feature_dim,
                mixer_type=channel_mixer_type,
                hidden_mult=channel_mixer_hidden_mult,
                dropout=channel_mixer_dropout,
                residual=channel_mixer_residual,
            )
            if self.use_channel_mixer
            else nn.Identity()
        )

        if self.num_scales < 1:
            raise ValueError("num_scales must be >= 1")
        if self.pool_factor < 2:
            raise ValueError("pool_factor must be >= 2 (e.g., 2)")
        if self.interpolation_mode not in {"linear", "nearest"}:
            raise ValueError(
                f"interpolation_mode must be 'linear' or 'nearest', got {self.interpolation_mode!r}"
            )

        # Will be lazily built on first forward because sequence length T is only known then.
        self._built_for_T: int | None = None
        self._filters: nn.ModuleList = nn.ModuleList()
        self._fuse_proj: nn.ModuleList = nn.ModuleList()
        self._refine_blocks: nn.ModuleList = nn.ModuleList()

        self._fft_init = fft_init
        self._fuse_dropout = float(fuse_dropout)
        self.register_parameter(
            "fusion_logits",
            nn.Parameter(
                torch.full(
                    (max(0, self.num_scales - 1),),
                    math.log(fine_weight_init / (1.0 - fine_weight_init)),
                )
            )
            if self.fusion_mode == "weighted"
            else None,
        )
        self.register_parameter(
            "residual_logit",
            nn.Parameter(torch.tensor(math.atanh(residual_scale_init)))
            if residual_scale_init is not None
            else None,
        )
        self.register_buffer(
            "_materialization_anchor", torch.empty(0), persistent=False
        )
        self._fixed_seq_len = None if seq_len is None else operator.index(seq_len)
        if self._fixed_seq_len is not None:
            if self._fixed_seq_len < 1:
                raise ValueError("seq_len must be positive")
            coarsest = self._fixed_seq_len // self.pool_factor ** (self.num_scales - 1)
            if self.num_scales > 1 and coarsest < 2:
                raise ValueError(
                    "seq_len is too short for the requested number of scales"
                )
            self._build(self._fixed_seq_len, device=self._materialization_anchor.device)

    def _build(self, T: int, *, device: torch.device):
        self._filters = nn.ModuleList()
        self._fuse_proj = nn.ModuleList()
        self._refine_blocks = nn.ModuleList()

        # Determine per-scale lengths (must stay >= 2 to make sense)
        lengths: list[int] = []
        cur = int(T)
        for _ in range(self.num_scales):
            lengths.append(cur)
            cur = max(2, cur // self.pool_factor)

        # Filters per scale
        if self.use_fft_filter:
            for Li in lengths:
                self._filters.append(
                    _ScaleFFTFilter(self.feature_dim, Li, init=self._fft_init)
                )
        else:
            for _ in lengths:
                self._filters.append(nn.Identity())

        # Fusion projections from scale i+1 -> i (we will upsample then proj)
        # There are (num_scales-1) fusion steps.
        for _ in range(max(0, self.num_scales - 1)):
            self._fuse_proj.append(
                _ChannelwiseProj(self.feature_dim, dropout=self._fuse_dropout)
            )
            self._refine_blocks.append(
                _ResidualRefinementBlock(
                    self.feature_dim,
                    hidden_mult=self.refinement_hidden_mult,
                    dropout=self.refinement_dropout,
                )
            )

        # Runtime-built modules must follow the current execution device.
        self._filters.to(device=device, dtype=self._materialization_anchor.dtype)
        self._fuse_proj.to(device=device, dtype=self._materialization_anchor.dtype)
        self._refine_blocks.to(device=device, dtype=self._materialization_anchor.dtype)

        self._built_for_T = int(T)

    @staticmethod
    def _avg_pool_time(x: torch.Tensor, factor: int) -> torch.Tensor:
        # x: [B,T,F] -> pool over T
        xt = x.transpose(1, 2)  # [B,F,T]
        xt = F.avg_pool1d(xt, kernel_size=factor, stride=factor, ceil_mode=False)
        return xt.transpose(1, 2)  # [B,T',F]

    @staticmethod
    def _upsample_time(y: torch.Tensor, target_T: int) -> torch.Tensor:
        # y: [B,T,F] -> [B,target_T,F]
        yt = y.transpose(1, 2)  # [B,F,T]
        yt = F.interpolate(yt, size=int(target_T), mode="linear", align_corners=False)
        return yt.transpose(1, 2)

    def _upsample_time_mode(self, y: torch.Tensor, target_T: int) -> torch.Tensor:
        yt = y.transpose(1, 2)  # [B,F,T]
        if self.interpolation_mode == "nearest":
            yt = F.interpolate(yt, size=int(target_T), mode="nearest")
        else:
            yt = F.interpolate(
                yt,
                size=int(target_T),
                mode="linear",
                align_corners=False,
            )
        return yt.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected x as [B,T,F], got {tuple(x.shape)}")
        B, T, Fdim = x.shape
        if Fdim != self.feature_dim:
            raise ValueError(
                f"feature_dim mismatch: got F={Fdim}, expected {self.feature_dim}"
            )
        if self._fixed_seq_len is not None and self._fixed_seq_len != T:
            raise ValueError(f"Expected seq_len={self._fixed_seq_len}, got T={T}")

        if self._built_for_T != int(T):
            self._build(T, device=x.device)
        else:
            # Safety for long-lived modules: if previously built on another device,
            # align runtime-built submodules with the current input device.
            need_move = any(p.device != x.device for p in self._filters.parameters())
            if not need_move:
                need_move = any(
                    p.device != x.device for p in self._fuse_proj.parameters()
                )
            if need_move:
                self._filters.to(device=x.device)
                self._fuse_proj.to(device=x.device)

        # ── Parallel branch: channel mixer (on original x) ────────────────────
        cm = self._chan_mixer(x) if self.use_channel_mixer else torch.zeros_like(x)

        # 1) Build pyramid (scales)
        Xs: list[torch.Tensor] = [x]
        for _ in range(1, self.num_scales):
            Xs.append(self._avg_pool_time(Xs[-1], self.pool_factor))

        # 2) Per-scale spectral filtering (or identity)
        Ys: list[torch.Tensor] = [f(Xi) for f, Xi in zip(self._filters, Xs)]

        # 3) Coarse-to-fine hierarchical fusion:
        #    legacy mode: Y_i = Y_i + Proj(Upsample(Y_{i+1}))
        #    NHITS-like mode: coarse base = Proj(Upsample(Y_{i+1})), then refine
        #    the fine scale residual against that top-down estimate.
        for i in reversed(range(self.num_scales - 1)):
            target_T = Ys[i].shape[1]
            up = self._upsample_time_mode(Ys[i + 1], target_T)  # [B,target_T,F]

            # project channel-wise in [B,F,T] space
            up_t = up.transpose(1, 2)  # [B,F,T]
            up_t = self._fuse_proj[i](up_t)  # [B,F,T]
            coarse_base = up_t.transpose(1, 2)  # [B,T,F]

            if self.fusion_logits is not None:
                fine_weight = self.fusion_logits[i].sigmoid()
                Ys[i] = fine_weight * Ys[i] + (1.0 - fine_weight) * coarse_base
            elif self.use_nhits_style_refinement:
                Ys[i] = self._refine_blocks[i](Ys[i], coarse_base)
            else:
                Ys[i] = Ys[i] + coarse_base

        ym = Ys[0]

        # ── Sum both paths at the end ─────────────────────────────────────────
        fused = ym + cm
        if self.residual_logit is not None:
            return x + self.residual_logit.tanh() * (fused - x)
        return (x + fused) if self.keep_input_residual else fused


@node(
    type_id="multiscale_pyramid_head",
    name="MultiScalePyramidHead",
    category="Preprocessing",
    outputs=["multiscale_pyramid_head"],
    color="bg-gradient-to-r from-indigo-500 to-cyan-500",
)
class MultiScalePyramidHead(BaseHead):
    def __init__(
        self,
        feature_dim: int,
        *,
        seq_len: int | None = None,
        num_scales: int = 5,
        pool_factor: int = 2,
        use_fft_filter: bool = True,
        fft_init: str = "identity",
        fuse_dropout: float = 0.0,
        keep_input_residual: bool = True,
        fusion_mode: str = "add",
        fine_weight_init: float = 0.5,
        residual_scale_init: float | None = None,
        # ── New: channel mixer options ────────────────────────────────────────
        use_channel_mixer: bool = True,
        channel_mixer_type: str = "mlp",
        channel_mixer_hidden_mult: float = 2.0,
        channel_mixer_dropout: float = 0.0,
        channel_mixer_residual: bool = True,
        use_nhits_style_refinement: bool = False,
        interpolation_mode: str = "linear",
        refinement_hidden_mult: float = 2.0,
        refinement_dropout: float = 0.0,
    ):
        super().__init__(
            module=MultiScalePyramid(
                feature_dim,
                seq_len=seq_len,
                num_scales=num_scales,
                pool_factor=pool_factor,
                use_fft_filter=use_fft_filter,
                fft_init=fft_init,
                fuse_dropout=fuse_dropout,
                keep_input_residual=keep_input_residual,
                fusion_mode=fusion_mode,
                fine_weight_init=fine_weight_init,
                residual_scale_init=residual_scale_init,
                use_channel_mixer=use_channel_mixer,
                channel_mixer_type=channel_mixer_type,
                channel_mixer_hidden_mult=channel_mixer_hidden_mult,
                channel_mixer_dropout=channel_mixer_dropout,
                channel_mixer_residual=channel_mixer_residual,
                use_nhits_style_refinement=use_nhits_style_refinement,
                interpolation_mode=interpolation_mode,
                refinement_hidden_mult=refinement_hidden_mult,
                refinement_dropout=refinement_dropout,
            ),
            name="multiscale_pyramid",
        )

    def forward(self, x: torch.Tensor):
        return self.module(x)


# Backward-compatible aliases kept for older imports.
MultiScaleConv = MultiScalePyramid
MultiScaleConvHead = MultiScalePyramidHead
