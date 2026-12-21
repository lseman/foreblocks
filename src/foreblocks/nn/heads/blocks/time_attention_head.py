"""foreblocks.nn.heads.blocks.time_attention_head.

Per-feature Transformer block over time with rotary positional embeddings.

Each feature stream is treated independently — attention is computed over the
time dimension for each feature separately, with no cross-feature attention.
Supports causal masking, windowed attention, and RoPE for positional encoding.
Use when you want temporal self-attention with channel-independence inductance.

Core API:
- TimeAttention: per-feature time Transformer with RoPE and causal/window support
- TimeAttentionHead: BaseHead wrapper

"""

from __future__ import annotations

import torch
import torch.nn as nn

from foreblocks.nn.heads.base import BaseHead
from foreblocks.studio.node_spec import node


class _RoPE1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()
        head_dim = int(head_dim)
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE.")
        self.head_dim = head_dim
        self.base = base
        self.register_buffer("indices", torch.arange(0, head_dim, 2), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = torch.promote_types(x.dtype, torch.float32)
        t = torch.arange(x.size(-2), device=x.device, dtype=dtype)
        inv_freq = 1.0 / (self.base ** (self.indices.to(dtype) / self.head_dim))
        freqs = torch.outer(t, inv_freq)
        sin = freqs.sin().to(dtype=x.dtype, device=x.device)  # [T, H/2]
        cos = freqs.cos().to(dtype=x.dtype, device=x.device)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos
        return torch.stack((x_rot_even, x_rot_odd), dim=-1).flatten(-2)  # interleave


class TimeAttention(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.0,
        ffn_mult: int = 4,
        causal: bool = False,
        window: int | None = None,  # if set, mask attention to |i-j| <= window
        use_rope: bool = True,
    ):
        super().__init__()
        feature_dim = int(feature_dim)
        d_model = int(d_model)
        n_heads = int(n_heads)

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.causal = bool(causal)
        self.window = int(window) if window is not None else None
        self.use_rope = bool(use_rope)

        # Lift each feature stream (scalar per timestep) -> d_model using grouped 1x1 conv:
        # Input:  [B, F, T]
        # Output: [B, F*d_model, T]  with groups=F means each feature has its own Linear(1->d_model)
        self.lift = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=feature_dim * d_model,
            kernel_size=1,
            groups=feature_dim,
            bias=True,
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=float(dropout),
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        hidden = int(ffn_mult) * d_model
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, d_model),
            nn.Dropout(float(dropout)),
        )

        self.drop = nn.Dropout(float(dropout))

        # Project back to scalar per timestep for each feature stream
        self.to_scalar = nn.Linear(d_model, 1, bias=True)

        head_dim = d_model // n_heads
        self.rope = _RoPE1D(head_dim) if self.use_rope else None

    def _attn_mask(self, T: int, device: torch.device) -> torch.Tensor | None:
        if self.window is None and not self.causal:
            return None
        keys = torch.arange(T, device=device)
        queries = keys[:, None]
        if self.window is None:
            return keys > queries
        upper = queries if self.causal else queries + self.window
        blocked = keys > upper
        return blocked.logical_or_(keys < queries - self.window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"TimeAttention expects [B,T,F], got {tuple(x.shape)}")

        B, T, F_ = x.shape
        if self.feature_dim != F_:
            raise RuntimeError(
                f"Input F={F_} != configured feature_dim={self.feature_dim}"
            )

        # Build per-feature streams: [B,F,T] -> lift -> [B, F*d_model, T]
        xt = x.permute(0, 2, 1).contiguous()  # [B,F,T]
        lifted = self.lift(xt)  # [B, F*d_model, T]
        lifted = (
            lifted.view(B, self.feature_dim, self.d_model, T)
            .permute(0, 1, 3, 2)
            .contiguous()
        )
        # lifted: [B, F, T, d_model] -> merge B*F
        h = lifted.view(B * self.feature_dim, T, self.d_model)

        h1 = self.norm1(h)
        qk = h1
        if self.rope is not None:
            heads = h1.unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
            qk = self.rope(heads).transpose(1, 2).reshape_as(h1)

        attn_mask = self._attn_mask(T, x.device)
        y, _ = self.attn(qk, qk, h1, attn_mask=attn_mask, need_weights=False)

        h2 = h + self.drop(y)
        h3 = self.norm2(h2)
        h4 = h2 + self.ffn(h3)

        # back to scalar per timestep per feature
        s = self.to_scalar(h4).squeeze(-1)  # [B*F, T]
        s = s.view(B, self.feature_dim, T).permute(0, 2, 1).contiguous()  # [B,T,F]

        return x + s  # residual


@node(
    type_id="timeattn_head",
    name="TimeAttentionHead",
    category="Preprocessing",
    outputs=["timeattn_head"],
    color="bg-gradient-to-r from-indigo-400 to-cyan-500",
)
class TimeAttentionHead(BaseHead):
    def __init__(
        self,
        feature_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.0,
        ffn_mult: int = 4,
        causal: bool = False,
        window: int | None = None,
        use_rope: bool = True,
    ):
        super().__init__(
            module=TimeAttention(
                feature_dim=feature_dim,
                d_model=d_model,
                n_heads=n_heads,
                dropout=dropout,
                ffn_mult=ffn_mult,
                causal=causal,
                window=window,
                use_rope=use_rope,
            ),
            name="timeattn",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)


# ──────────────────────────────────────────────────────────────────────────────
# Chronos-2 Embeddings Head
# ──────────────────────────────────────────────────────────────────────────────
