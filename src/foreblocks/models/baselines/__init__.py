"""foreblocks.models.baselines.

Forecasting architectures and backward-compatible local variants.

For implementations verified against external reference weights, use
foreblocks.models.baselines.paper. Existing imports retain their original
architectures and checkpoint formats.

Implements DLinear, Informer, Autoformer, PatchTST, N-BEATS, N-HiTS,
FEDformer, ETSformer, TimesNet, CrossFormer, TimeMixer, TimeXer, TFT,
and non-stationary transformer variants. See benchmarks/baselines/ for
the evaluated configurations and their limitations.

Core API:
- SegRNN, TSMixer, TiDE, SOFTS, ModernTCN: fixed-window multivariate forecasts
- SeasonalNaive, ETS: seasonal persistence and simple exponential smoothing
- DLinear: linear baseline with trend-seasonal decomposition
- Informer: encoder-only forecasting variant with pooled outputs
- PatchTST: patch-based transformer (ICLR 2023)
- Autoformer: auto-correlation based transformer
- NBEATS, NBEATSx, NBEATSInterpretable: decomposition-based forecasters
- NHiTS: hierarchical interpolation network
- TimesNet: 2D variation for time series
- CrossFormer: cross-scale transformer
- TimeMixer, TimeXer: time-domain mixing and cross-variable modeling
- TemporalFusionTransformer: multi-horizon attention model
- NonStationaryTransformer, NonStationaryWrapper: non-stationary aware models
- OryxMixerBlock, OryxTransformer: mixer architectures

"""

from foreblocks.models.baselines.autoformer import Autoformer
from foreblocks.models.baselines.crossformer import CrossFormer
from foreblocks.models.baselines.dlinear import DLinear
from foreblocks.models.baselines.etsformer import ETSformer
from foreblocks.models.baselines.fedformer import FEDformer
from foreblocks.models.baselines.informer import Informer
from foreblocks.models.baselines.itransformer import ITransformer
from foreblocks.models.baselines.nbeats import NBEATS, NBEATSInterpretable, NBEATSx
from foreblocks.models.baselines.nhits import NHiTS
from foreblocks.models.baselines.nonstationary import (
    NonStationaryTransformer,
    NonStationaryWrapper,
)
from foreblocks.models.baselines.oryx import OryxMixerBlock, OryxTransformer
from foreblocks.models.baselines.patch import PatchTST
from foreblocks.models.baselines.tft import TemporalFusionTransformer
from foreblocks.models.baselines.timemixer import TimeMixer
from foreblocks.models.baselines.timesnet import TimesNet
from foreblocks.models.baselines.timexer import TimeXer

from .moderntcn import ModernTCN
from .segrnn import SegRNN
from .softs import SOFTS
from .statistical import ETS, SeasonalNaive
from .tide import TiDE
from .tsmixer import TSMixer

__all__ = [
    "SegRNN",
    "SeasonalNaive",
    "ETS",
    "SOFTS",
    "ModernTCN",
    "TSMixer",
    "TiDE",
    "Autoformer",
    "DLinear",
    "FEDformer",
    "Informer",
    "ITransformer",
    "NBEATS",
    "NBEATSInterpretable",
    "NBEATSx",
    "NHiTS",
    "NonStationaryTransformer",
    "NonStationaryWrapper",
    "OryxMixerBlock",
    "OryxTransformer",
    "PatchTST",
    "TemporalFusionTransformer",
    "TimesNet",
    "CrossFormer",
    "ETSformer",
    "TimeMixer",
    "TimeXer",
]
