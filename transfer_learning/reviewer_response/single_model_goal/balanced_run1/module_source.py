"""Experimental baseline-preserving gates; not a changed library default."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScalePyramid


class BalancedMSConv(MultiScalePyramid):
    def __init__(self,feature_dim=1,*,learn_scale=True,learn_residual=False,
                 adaptive=False,temporal_kernel=0):
        super().__init__(feature_dim,num_scales=5,use_channel_mixer=True)
        self.register_parameter("relative_logits",nn.Parameter(torch.zeros(4)) if learn_scale else None)
        self.register_parameter("output_logit",nn.Parameter(torch.zeros(())) if learn_residual else None)
        self.context_net = None
        if adaptive:
            self.context_net = nn.Sequential(nn.Linear(4*feature_dim,8),nn.Tanh(),nn.Linear(8,4))
            nn.init.zeros_(self.context_net[-1].weight)
            nn.init.zeros_(self.context_net[-1].bias)
        self.temporal = None
        if temporal_kernel:
            self.temporal = nn.Conv1d(feature_dim,feature_dim,temporal_kernel,groups=feature_dim,bias=False)
            nn.init.zeros_(self.temporal.weight)

    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.feature_dim or x.shape[1]<2:
            raise ValueError("Expected [B,T,F] with T>=2 and matching feature_dim")
        _,length,_ = x.shape
        if self._built_for_T!=length:
            self._build(length,device=x.device)
        scales = [x]
        for _ in range(1,self.num_scales):
            scales.append(self._avg_pool_time(scales[-1],self.pool_factor))
        filtered = [f(value) for f,value in zip(self._filters,scales)]
        adaptive_logits = None
        if self.context_net is not None:
            differences = x[:,1:]-x[:,:-1]
            features = torch.cat([x[:,-1],differences[:,-1],
                (x[:,-1]-x[:,0])/(length-1),differences.abs().mean(dim=1)],dim=-1)
            adaptive_logits = self.context_net(features)
        for i in reversed(range(self.num_scales-1)):
            up = self._upsample_time_mode(filtered[i+1],filtered[i].shape[1])
            coarse = self._fuse_proj[i](up.transpose(1,2)).transpose(1,2)
            if self.relative_logits is None and adaptive_logits is None:
                filtered[i] = filtered[i]+coarse
            else:
                logit = 0. if self.relative_logits is None else self.relative_logits[i]
                if adaptive_logits is not None:
                    logit = logit+adaptive_logits[:,i,None,None]
                fine = 2.*torch.sigmoid(logit)
                filtered[i] = fine*filtered[i]+(2.-fine)*coarse
        correction = filtered[0]+self._chan_mixer(x)
        if self.temporal is not None:
            context = F.pad(x.transpose(1,2),(self.temporal.kernel_size[0]-1,0))
            correction = correction+self.temporal(context).transpose(1,2)
        gain = 1. if self.output_logit is None else 2.*self.output_logit.sigmoid()
        return x+gain*correction
