"""Forecasting architectures adapted from THUML Time-Series-Library, revision 4e938a1.

MIT License

Copyright (c) 2021 THUML @ Tsinghua University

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

from .autoformer import Autoformer as Autoformer
from .base import ForecastConfig as ForecastConfig
from .crossformer import CrossFormer as CrossFormer
from .etsformer import ETSformer as ETSformer
from .fedformer import FEDformer as FEDformer
from .informer import Informer as Informer
from .itransformer import ITransformer as ITransformer
from .nonstationary import NonStationaryTransformer as NonStationaryTransformer
from .patchtst import PatchTST as PatchTST
from .tft import TemporalFusionTransformer as TemporalFusionTransformer
from .tide import TiDE as TiDE
from .timemixer import TimeMixer as TimeMixer
from .timesnet import TimesNet as TimesNet
from .timexer import TimeXer as TimeXer
