"""foreblocks.nn.attention.algorithms.linear.base.

Shared utilities and mixins for linear attention backends.

Provides RoPEMixin for per-backend rotary position embedding on Q/K tensors,
causal Conv1d helper, and FeatureMapRegistry for configurable linear attention
feature maps (ELU+1, ReLU, SiLU, RFF, etc.). RDA and GLA use RoPEMixin;
FeatureMapRegistry is used by the RDA backend.

Core API:
- RoPEMixin: per-backend RoPE on Q/K with lazy embedding initialization
- FeatureMapRegistry: factory for linear-attention feature maps
- _causal_conv1d: causal Conv1d + activation helper

"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.nn.attention.config import AttentionPositionConfig


def normalize_head_direction(value: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize each head while keeping the norm reduction in range."""
    work = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    if value.dtype == torch.float16 or value.shape[-1] == 0:
        return F.normalize(work, dim=-1, eps=eps).to(value.dtype)
    scale = work.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
    scaled = work / scale
    # Every rescaled head has a component of magnitude one, so a floor
    # below one can only affect heads whose scale is already one.
    floor = eps if eps <= 1 else eps / scale
    norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    return (scaled / norm.clamp_min(floor)).to(value.dtype)


def validate_head_dimensions(
    d_model: int, n_heads: int, d_key: int | None = None, d_val: int | None = None
) -> None:
    if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
        raise ValueError("d_model and n_heads must be positive and d_model must be divisible by n_heads")
    if any(dim is not None and dim <= 0 for dim in (d_key, d_val)):
        raise ValueError("d_key and d_val must be positive")


class RoPEMixin:
    def _init_pos_encoding(
        self, position_config: AttentionPositionConfig | None = None
    ) -> None:
        self._rotary_emb: nn.Module | None = None
        self._position_config = position_config or AttentionPositionConfig()
        if position_config is not None:
            self.pos_encoding_type = position_config.encoding

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        offset: int | torch.Tensor = 0,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(self, "pos_encoding_type", "sinusoidal") != "rope":
            return q, k

        from foreblocks.nn.embeddings.rotary import RotaryEmbedding, apply_rotary_emb

        Lq = q.shape[2]
        Lk = k.shape[2]
        rotary_dim = self.d_head - self.d_head % 2
        if rotary_dim == 0 or q.size(0) == 0 or max(Lq, Lk) == 0:
            return q, k
        if isinstance(offset, torch.Tensor) or padding_mask is not None:
            starts = torch.as_tensor(offset, device=q.device, dtype=torch.long).expand(
                q.size(0)
            )
            if padding_mask is not None:
                positions = (~padding_mask).long().cumsum(-1).sub(1).clamp_min(
                    0
                ) + starts[:, None]
            else:
                positions = (
                    torch.arange(max(Lq, Lk), device=q.device)[None] + starts[:, None]
                )
            # Masked positions advance at most once per input token.
            if isinstance(offset, int) and offset >= 0:
                seqlen = offset + positions.size(1)
            else:
                seqlen = int(positions.max().item()) + 1
        else:
            positions = None
            seqlen = offset + max(Lq, Lk)
        if self._rotary_emb is None:
            position = self._position_config
            self._rotary_emb = RotaryEmbedding(
                rotary_dim,
                base=position.rope_base,
                scale_base=position.xpos_scale_base,
                scaling_type=position.rope_scaling_type,
                scaling_factor=position.rope_scaling_factor,
                original_context_length=position.rope_original_context_length,
                device=q.device,
            )
        # RotaryEmbedding builds its cos/sin cache lazily and on-device.
        self._rotary_emb._update_cos_sin_cache(
            seqlen, device=q.device, dtype=q.dtype,
            xpos_center=0 if self._rotary_emb.scale is not None else None,
        )
        cos = self._rotary_emb._cos_cached
        sin = self._rotary_emb._sin_cached
        if cos is None or sin is None:
            raise RuntimeError("RotaryEmbedding cache was not initialized")

        q_cos = (
            cos[offset : offset + Lq] if positions is None else cos[positions[:, :Lq]]
        )
        q_sin = (
            sin[offset : offset + Lq] if positions is None else sin[positions[:, :Lq]]
        )
        if self._rotary_emb.scale is not None:
            cos = self._rotary_emb._cos_k_cached
            sin = self._rotary_emb._sin_k_cached
        k_cos = (
            cos[offset : offset + Lk] if positions is None else cos[positions[:, :Lk]]
        )
        k_sin = (
            sin[offset : offset + Lk] if positions is None else sin[positions[:, :Lk]]
        )
        q_rot = apply_rotary_emb(q.transpose(1, 2), q_cos, q_sin).transpose(1, 2)
        k_rot = apply_rotary_emb(k.transpose(1, 2), k_cos, k_sin).transpose(1, 2)
        return q_rot, k_rot


def validate_key_padding_mask(
    mask: torch.Tensor | None, batch: int, length: int, device: torch.device
) -> torch.Tensor | None:
    """Padding is boolean [B,T], with True denoting a skipped token."""
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape != (batch, length):
            raise ValueError("key_padding_mask must be boolean with shape [B,T]")
        if mask.device != device:
            raise ValueError("key_padding_mask must share the input device")
    return mask


def mask_padded_tokens(
    x: torch.Tensor, padding_mask: torch.Tensor | None
) -> torch.Tensor:
    return x if padding_mask is None else x.masked_fill(padding_mask.unsqueeze(-1), 0)


def validate_linear_attention_mask(
    mask: torch.Tensor | None, query: torch.Tensor, key: torch.Tensor, is_causal: bool
) -> None:
    """Accept redundant masks; arbitrary pairwise masks cannot use a scan."""
    if mask is None:
        return
    if mask.ndim not in (2, 3, 4) or mask.shape[-2:] != (query.size(1), key.size(1)):
        raise ValueError("linear attention mask must end in [query_length, key_length]")
    if mask.dtype == torch.bool:
        blocked = mask
    elif mask.is_floating_point() and bool(((mask == 0) | torch.isneginf(mask)).all()):
        blocked = torch.isneginf(mask)
    else:
        raise ValueError("linear attention supports boolean or zero/-inf masks only")
    if not bool(blocked.any()):
        return
    causal = torch.ones(
        query.size(1), key.size(1), device=mask.device, dtype=torch.bool
    ).triu(1)
    if is_causal and bool((blocked == causal).all()):
        return
    raise ValueError(
        "arbitrary attn_mask is unsupported by linear attention; use is_causal and key_padding_mask"
    )


def streaming_causal_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
    cache: dict | None = None,
    key: str = "history",
    *,
    activation: str | None = None,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convolve [B,T,D], retaining raw inputs needed by the next chunk."""
    from foreblocks.kernels.attention.short_conv import streaming_short_conv

    history = cache.get(key) if cache is not None else None
    if padding_mask is None:
        output, next_history = streaming_short_conv(
            x, conv.weight.squeeze(1), conv.bias, history, activation=activation
        )
    else:
        validate_key_padding_mask(padding_mask, x.size(0), x.size(1), x.device)
        clean = mask_padded_tokens(x, padding_mask)
        if history is None:
            history = x.new_zeros(x.size(0), x.size(2), conv.kernel_size[0] - 1)
        # Compact valid tokens on-device across the whole batch. Padding must
        # neither contribute to convolution nor advance its raw-input history.
        positions = (~padding_mask).long().cumsum(1) - 1
        indices = positions.clamp_min(0).unsqueeze(-1).expand_as(clean)
        packed = torch.zeros_like(clean).scatter_add(1, indices, clean)
        packed_output, _ = streaming_short_conv(
            packed, conv.weight.squeeze(1), conv.bias, history, activation=activation
        )
        output = packed_output.gather(1, indices).masked_fill(
            padding_mask.unsqueeze(-1), 0
        )

        # The convolution sees trailing compacted zeros. Gather history at each
        # sequence's valid length instead of keeping those artificial steps.
        history_length = conv.kernel_size[0] - 1
        joined = torch.cat((history.transpose(1, 2), packed), dim=1)
        valid_lengths = (~padding_mask).sum(1)
        history_indices = (
            valid_lengths[:, None]
            + torch.arange(history_length, device=x.device)[None, :]
        )
        next_history = (
            joined.gather(1, history_indices.unsqueeze(-1).expand(-1, -1, x.size(2)))
            .transpose(1, 2)
            .contiguous()
        )
    if cache is not None:
        cache[key] = next_history
    return output


class RandomFourierFeatures(nn.Module):
    def __init__(self, d_head: int, num_features: int) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        self.register_buffer(
            "omega", torch.randn(d_head, num_features) / num_features**0.5
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * x.square().sum(-1, keepdim=True)) * torch.cos(
            x @ self.omega
        )


def _causal_conv1d(
    x: torch.Tensor, conv: nn.Conv1d, activation: nn.Module, kernel_size: int
) -> torch.Tensor:
    T0 = x.size(1)
    x = x.transpose(1, 2).contiguous()  # [B, D, T]
    x = conv(x)[:, :, :T0].contiguous()  # crop causal padding
    return activation(x).transpose(1, 2).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
# Feature maps for RDA backend
# ─────────────────────────────────────────────────────────────────────────────


def _positive_elu(x: torch.Tensor) -> torch.Tensor:
    return F.elu(x) + 1.0


def _positive_tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x) + 1.0


class FeatureMapRegistry:
    @staticmethod
    def build(name: str, d_head: int, num_features: int | None = None):
        if name == "elu":
            return _positive_elu
        if name == "relu":
            return F.relu
        if name == "silu":
            return F.silu
        if name == "leaky_relu":
            return F.leaky_relu
        if name == "rff":
            return RandomFourierFeatures(
                d_head, d_head if num_features is None else num_features
            )
        if name == "tanh":
            return _positive_tanh
        if name == "cos_cos":
            # Cosine-Cosine: phi(x) = cos(x), but requires L2-normalised inputs
            return torch.cos
        raise ValueError(f"Unknown feature_map: {name}")
