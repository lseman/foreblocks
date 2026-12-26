"""Built-in encoder mixers. Import each implementation only when selected."""

from collections.abc import Callable
from typing import NamedTuple

from torch import nn

from ..blocks import Mamba2, Mamba3, Raven


def _mamba2(
    config,
    *,
    expand=2,
    d_state=128,
    d_conv=4,
    groups=1,
    chunk_size=256,
    use_triton_ssd=True,
):
    from foreblocks.nn.sequence.mamba.mamba2 import Mamba2Block

    return Mamba2Block(
        d_model=config.d_model,
        d_inner=expand * config.d_model,
        num_heads=config.n_heads,
        d_state=d_state,
        d_conv=d_conv,
        n_groups=groups,
        chunk_size=chunk_size,
        use_triton_ssd=use_triton_ssd,
        use_pre_norm=False,
        norm_eps=config.norm_eps,
    )


def _mamba3(
    config,
    *,
    expand=2,
    d_state=16,
    groups=1,
    chunk_size=256,
    rope_fraction=0.5,
    use_triton_ssd=True,
):
    from foreblocks.nn.sequence.mamba.mamba3 import Mamba3Block

    return Mamba3Block(
        d_model=config.d_model,
        d_inner=expand * config.d_model,
        num_heads=config.n_heads,
        d_state=d_state,
        n_groups=groups,
        chunk_size=chunk_size,
        rope_fraction=rope_fraction,
        use_triton_ssd=use_triton_ssd,
        use_pre_norm=False,
        norm_eps=config.norm_eps,
    )


def _raven(config, *, slots=64, top_k=16, decay_type="Mamba2"):
    from foreblocks.nn.sequence.raven.blocks.raven import Raven

    return Raven(
        hidden_size=config.d_model,
        num_heads=config.n_heads,
        num_slots=slots,
        topk=top_k,
        decay_type=decay_type,
        layer_idx=0,
        norm_eps=config.norm_eps,
    )


class BuiltinMixer(NamedTuple):
    factory: Callable[..., nn.Module]
    spec: type
    batch_directions: bool = False


BUILTIN_MIXERS = {
    "mamba2": BuiltinMixer(_mamba2, Mamba2, batch_directions=True),
    "mamba3": BuiltinMixer(_mamba3, Mamba3, batch_directions=True),
    "raven": BuiltinMixer(_raven, Raven),
}
