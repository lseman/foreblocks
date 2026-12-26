"""Encoder-only sequence mixer adapters for attention/SSM hybrid stacks.

Factories return a module taking [B, T, D] and returning the mixed tensor
(or a tuple whose first element is that tensor). The surrounding transformer
layer owns the residual, normalization, dropout and feed-forward sublayers.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import nn

from .blocks import Mamba2, Mamba3, Raven
from .component_registry import BLOCK_COMPONENTS

if TYPE_CHECKING:
    from .config import TransformerConfig


SequenceMixerFactory = Callable[..., nn.Module]
SEQUENCE_MIXERS: dict[str, SequenceMixerFactory] = {}


def register_sequence_mixer(name: str, factory: SequenceMixerFactory) -> None:
    """Register an encoder mixer. Factory signature: (config, **mixer_options)."""
    if not name.isidentifier() or name in SEQUENCE_MIXERS:
        raise ValueError(f"Invalid or duplicate sequence mixer name: {name!r}")
    if not callable(factory):
        raise TypeError("sequence mixer factory must be callable")
    SEQUENCE_MIXERS[name] = factory


class SequenceMixerAdapter(nn.Module):
    """Adapt a causal sequence mixer to the existing self-attention interface.

    Bidirectional mode averages shared-weight forward and reversed scans.
    Padding masks use the transformer's True-is-padding convention: valid
    tokens are compacted before scanning, then restored to their positions.
    Arbitrary pairwise masks and incremental state are deliberately unsupported.
    """

    _batch_directions = False

    def __init__(self, mixer: nn.Module, *, bidirectional: bool = True):
        super().__init__()
        self.mixer = mixer
        self.bidirectional = bidirectional

    def _scan(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mixer(x)
        if isinstance(out, tuple):
            out = out[0]
        if not isinstance(out, torch.Tensor) or out.shape != x.shape:
            raise ValueError("sequence mixer must return a tensor of shape [B, T, D]")
        return out

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 0:
            return x
        if not self.bidirectional:
            return self._scan(x)
        # Amortize CUDA launches for small independent Mamba scans. Bound
        # the doubled workspace using padded length and projected width.
        if (
            self._batch_directions
            and x.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
        ):
            chunk = self.mixer.chunk_size or x.size(1)
            padded = ((x.size(1) + chunk - 1) // chunk) * chunk
            width = self.mixer.d_inner + 2 * self.mixer.num_heads * self.mixer.d_state
            if x.size(0) * padded * width <= 3 * 1024**2:
                paired = torch.cat((x, x.flip(1)), dim=0)
                forward, reverse = self._scan(paired).chunk(2, dim=0)
                return (forward + reverse.flip(1)) * 0.5
        forward = self._scan(x)
        backward = self._scan(x.flip(1).contiguous()).flip(1)
        return (forward + backward) * 0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, None]:
        if key is not query or value is not query:
            raise ValueError("sequence mixers support self-attention only")
        if attn_mask is not None:
            raise ValueError("sequence mixers do not support pairwise attention masks")
        if key_padding_mask is None:
            return self._mix(query), None, None
        if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != query.shape[:2]:
            raise ValueError("sequence mixer padding mask must be boolean [B, T]")
        padding = key_padding_mask.to(device=query.device)
        if not padding.any():
            return self._mix(query), None, None
        # Use actual valid lengths: injecting zeros into a recurrent scan
        # still advances its state, and is not equivalent to omitting padding.
        rows = []
        for x, invalid in zip(query, padding):
            indices = (~invalid).nonzero(as_tuple=True)[0]
            compact = x.index_select(0, indices).unsqueeze(0)
            out = self._mix(compact).squeeze(0)
            rows.append(torch.zeros_like(x).index_copy(0, indices, out))
        return torch.stack(rows), None, None


def _mamba2(
    config, *, expand=2, d_state=128, d_conv=4, groups=1,
    chunk_size=256, use_triton_ssd=True,
):
    from foreblocks.nn.sequence.mamba.mamba2 import Mamba2Block

    return Mamba2Block(
        d_model=config.d_model, d_inner=expand * config.d_model,
        num_heads=config.n_heads, d_state=d_state, d_conv=d_conv,
        n_groups=groups, chunk_size=chunk_size, use_triton_ssd=use_triton_ssd,
        use_pre_norm=False, norm_eps=config.norm_eps,
    )


def _mamba3(
    config, *, expand=2, d_state=16, groups=1, chunk_size=256,
    rope_fraction=0.5, use_triton_ssd=True,
):
    from foreblocks.nn.sequence.mamba.mamba3 import Mamba3Block

    return Mamba3Block(
        d_model=config.d_model, d_inner=expand * config.d_model,
        num_heads=config.n_heads, d_state=d_state, n_groups=groups,
        chunk_size=chunk_size, rope_fraction=rope_fraction,
        use_triton_ssd=use_triton_ssd, use_pre_norm=False, norm_eps=config.norm_eps,
    )


def _raven(config, *, slots=64, top_k=16, decay_type="Mamba2"):
    from foreblocks.nn.sequence.raven.blocks.raven import Raven

    return Raven(
        hidden_size=config.d_model, num_heads=config.n_heads,
        num_slots=slots, topk=top_k, decay_type=decay_type,
        layer_idx=0, norm_eps=config.norm_eps,
    )


register_sequence_mixer("mamba2", _mamba2)
register_sequence_mixer("mamba3", _mamba3)
register_sequence_mixer("raven", _raven)


_BUILTIN_SPECS = {"mamba2": Mamba2, "mamba3": Mamba3, "raven": Raven}


def validate_sequence_mixer_options(name: str, options: dict, heads: int) -> None:
    kwargs = dict(options)
    if not isinstance(kwargs.pop("bidirectional", True), bool):
        raise ValueError("mixer_options['bidirectional'] must be boolean")
    try:
        inspect.signature(SEQUENCE_MIXERS[name]).bind(None, **kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid mixer_options for {name}: {exc}") from exc
    spec_type = _BUILTIN_SPECS.get(name)
    if spec_type is not None:
        BLOCK_COMPONENTS.options("mixer", spec_type(heads=heads, **options))


def build_sequence_mixer(name: str, config: TransformerConfig) -> SequenceMixerAdapter:
    validate_sequence_mixer_options(name, dict(config.mixer_options), config.n_heads)
    options = dict(config.mixer_options)
    bidirectional = options.pop("bidirectional", True)
    mixer = SEQUENCE_MIXERS[name](config, **options)
    if not isinstance(mixer, nn.Module):
        raise TypeError("sequence mixer factory must return an nn.Module")
    adapter = SequenceMixerAdapter(mixer, bidirectional=bidirectional)
    adapter._batch_directions = name in {"mamba2", "mamba3"}
    return adapter


__all__ = ["SEQUENCE_MIXERS", "SequenceMixerAdapter", "register_sequence_mixer"]
