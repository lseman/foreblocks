"""Experimental known-level residual context for an MSConv forecasting head."""
from __future__ import annotations

from torch import nn

from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScalePyramid


class AnchoredMSConv(MultiScalePyramid):
    def __init__(self,feature_dim=1):
        super().__init__(feature_dim,num_scales=5,use_channel_mixer=True)

    def forward(self,x):
        anchor=x[:,-1:,:]
        return super().forward(x-anchor),{"anchor":anchor}

    def invert(self,prediction,context):
        return prediction+context["anchor"]


class LastLevel(nn.Module):
    def forward(self,x):
        anchor=x[:,-1:,:]
        return x-anchor,{"anchor":anchor}

    def invert(self,prediction,context):
        return prediction+context["anchor"]
