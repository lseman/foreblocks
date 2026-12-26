"""Forecasting baselines. Reference architectures adapted from THUML Time-Series-Library, revision 4e938a1.

MIT License

Copyright (c) 2021 THUML @ Tsinghua University
Copyright (c) 2024 Xu-Yang Chen
Copyright (c) 2024 luodhhh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""

from .autoformer import Autoformer
from .base import ForecastConfig
from .crossformer import CrossFormer
from .dlinear import DLinear
from .etsformer import ETSformer
from .fedformer import FEDformer
from .informer import Informer
from .itransformer import ITransformer
from .moderntcn import ModernTCN
from .multipatchformer import MultiPatchFormer
from .nbeats import NBEATS, NBEATSInterpretable, NBEATSx
from .nhits import NHiTS
from .nonstationary import (
    NonStationaryTransformer,
    NonStationaryWrapper,
)
from .oryx import OryxMixerBlock, OryxTransformer
from .patch import PatchTST, PAttn
from .periodic import GTR, CycleNet, SparseTSF, TQNet
from .segrnn import SegRNN
from .softs import SOFTS
from .statistical import ETS, SeasonalNaive
from .tft import TemporalFusionTransformer
from .tide import TiDE
from .timefilter import TimeFilter
from .timemixer import TimeMixer
from .timesnet import TimesNet
from .timexer import TimeXer
from .tsmixer import TSMixer

__all__ = [
    "ForecastConfig",
    "SegRNN",
    "SeasonalNaive",
    "ETS",
    "SOFTS",
    "ModernTCN",
    "MultiPatchFormer",
    "CycleNet",
    "GTR",
    "TQNet",
    "SparseTSF",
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
    "PAttn",
    "TimeFilter",
    "PatchTST",
    "TemporalFusionTransformer",
    "TimesNet",
    "CrossFormer",
    "ETSformer",
    "TimeMixer",
    "TimeXer",
]
