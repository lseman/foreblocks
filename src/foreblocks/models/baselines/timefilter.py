"""TimeFilter forecasting following Hu et al. (arXiv 2501.13041) and THUML."""

import torch
from torch import nn
from torch.nn import functional as F

from ._layers.embedding import PositionalEmbedding
from .base import ForecastConfig


def _relations(channels, patches):
    """Disjoint same-time, same-channel and cross-time/channel edges."""
    idx = torch.arange(channels * patches)
    channel = idx // patches
    time = idx % patches
    spatial = time[:, None] == time
    temporal = channel[:, None] == channel
    return torch.stack(
        (spatial & ~temporal, temporal & ~spatial, ~(spatial | temporal)), 1
    )


class _PatchEmbed(nn.Module):
    def __init__(self, cfg, pos):
        super().__init__()
        self.patch_proj = nn.Linear(cfg.patch_len, cfg.d_model)
        self.pe = PositionalEmbedding(cfg.d_model, 10000) if pos else None

    def forward(self, x):
        width = self.patch_proj.in_features
        tokens = self.patch_proj(x.mT.flatten(1).unfold(-1, width, width))
        return tokens if self.pe is None else tokens + self.pe(tokens)


class _Router(nn.Module):
    def __init__(self, size, top_p):
        super().__init__()
        self.gate = nn.Linear(size, 3, bias=False)
        self.noise = nn.Linear(size, 3, bias=False)
        self.top_p = top_p

    def forward(self, edges, relations):
        if self.top_p == 0:
            return edges.diagonal(dim1=-2, dim2=-1).diag_embed(), edges.new_zeros(())
        scores = self.gate(edges)
        if self.training:
            scores = scores + torch.randn_like(scores) * (
                F.softplus(self.noise(edges)) + 0.01
            )
        probs = scores.softmax(-1)
        weights, order = probs.sort(descending=True)
        # Retain the first expert that crosses the cumulative probability cutoff.
        keep = F.pad(weights.cumsum(-1)[..., :-1] <= self.top_p, (1, 0), value=True)
        selected = keep.scatter(-1, order, keep)
        mask = torch.einsum(
            "bhle,lej->bhlj", selected.to(edges.dtype), relations.to(edges.dtype)
        )
        mask.diagonal(dim1=-2, dim2=-1).fill_(1)

        # The authors measure importance by rank across batches and heads.
        importance = (weights * keep).float().sum((0, 1))
        balance = (
            importance.var() / (importance.mean().square() + 1e-10)
            if len(importance) > 1
            else edges.new_zeros(())
        )
        p = probs.float()
        entropy = (
            -(p * (p + 1e-10).log()).sum(-2).mean()
            if p.size(0) * p.size(1) > 1
            else edges.new_zeros(())
        )
        return edges * mask, balance + 0.1 * entropy


class _GraphLearner(nn.Module):
    def __init__(self, width, size, alpha, top_p):
        super().__init__()
        self.proj_1 = nn.Linear(width, width)
        self.proj_2 = nn.Linear(width, width)
        self.mask_moe = _Router(size, top_p)
        self.prune = int(alpha * size)

    def forward(self, x, relations):
        edges = F.gelu(self.proj_1(x) @ self.proj_2(x).mT)
        if self.prune:
            smallest = edges.topk(self.prune, largest=False).indices
            edges = edges.scatter(-1, smallest, 0.0)
        return self.mask_moe(edges, relations)


class _GraphConv(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.heads = cfg.n_heads

    def forward(self, weights, x):
        values = self.proj(x).unflatten(-1, (self.heads, -1))
        return torch.einsum(
            "bhij,bjhd->bihd", F.normalize(weights, p=1, dim=-1), values
        ).flatten(2)


class _GraphFilter(nn.Module):
    def __init__(self, cfg, size, alpha, top_p):
        super().__init__()
        self.graph_learner = _GraphLearner(
            cfg.d_model // cfg.n_heads, size, alpha, top_p
        )
        self.graph_conv = _GraphConv(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, relations):
        tokens = x.unflatten(-1, (self.graph_conv.heads, -1)).transpose(1, 2)
        edges, aux = self.graph_learner(tokens, relations)
        weights = self.dropout(edges.softmax(-1))
        return self.graph_conv(weights, x), aux


class _Block(nn.Module):
    def __init__(self, cfg, size, alpha, top_p):
        super().__init__()
        self.gnn = _GraphFilter(cfg, size, alpha, top_p)
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_ff, cfg.d_model),
        )
        self.norm2 = nn.LayerNorm(cfg.d_model)

    def forward(self, x, relations):
        update, aux = self.gnn(self.norm1(x), relations)
        x = x + update
        return x + self.ffn(self.norm2(x)), aux


class TimeFilter(nn.Module):
    """Patch graph forecasting. Train with MSE plus 0.05 times the returned auxiliary loss."""

    def __init__(self, config: ForecastConfig, *, alpha=0.1, top_p=0.5, pos=True):
        super().__init__()
        if config.features != "M" or config.seq_len % config.patch_len:
            raise ValueError(
                "TimeFilter requires M features and seq_len divisible by patch_len"
            )
        if not 0 <= alpha <= 1 or not 0 <= top_p <= 1:
            raise ValueError("alpha and top_p must be in [0, 1]")
        self.config = config
        patches = config.seq_len // config.patch_len
        size = patches * config.enc_in
        if pos and size > 10000:
            raise ValueError("TimeFilter supports up to 10000 positional tokens")
        self.register_buffer(
            "relations", _relations(config.enc_in, patches), persistent=False
        )
        self.patch_embed = _PatchEmbed(config, pos)
        self.backbone = nn.Module()
        self.backbone.blocks = nn.ModuleList(
            _Block(config, size, alpha, top_p) for _ in range(config.e_layers)
        )
        self.head = nn.Linear(patches * config.d_model, config.pred_len)

    def forward(self, x: torch.Tensor, *, return_aux: bool = False):
        cfg = self.config
        if x.ndim != 3 or x.shape[1:] != (cfg.seq_len, cfg.enc_in):
            raise ValueError(f"Expected [batch, {cfg.seq_len}, {cfg.enc_in}]")
        mean = x.mean(1, keepdim=True).detach()
        scale = (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt().detach()
        tokens = self.patch_embed((x - mean) / scale)
        losses = []
        for block in self.backbone.blocks:
            tokens, aux = block(tokens, self.relations)
            losses.append(aux)
        pred = self.head(tokens.reshape(len(x), cfg.enc_in, -1)).mT * scale + mean
        return (pred, torch.stack(losses).mean()) if return_aux else pred
