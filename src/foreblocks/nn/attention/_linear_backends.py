"""Linear backend import paths and state ownership, with no algorithm imports.

Transformer configuration needs these paths before a model is constructed.
The first state key is the public primary key used by ModernLinearAttention.
"""

from typing import NamedTuple


class LinearBackend(NamedTuple):
    implementation: str
    state_keys: tuple[str, ...]

    @property
    def path(self) -> str:
        return f"foreblocks.nn.attention.algorithms.linear.{self.implementation}"


LINEAR_BACKENDS = {
    "rda": LinearBackend(
        "rda.RDABackend", ("rda_S", "k_sum", "kv_sum", "rda_position")
    ),
    "gla": LinearBackend("gla.GLABackend", ("gla_S", "gla_position")),
    "deltanet": LinearBackend(
        "deltanet.DeltaNetBackend", ("deltanet_S", "deltanet_conv", "deltanet_position")
    ),
    "gated_delta": LinearBackend(
        "gated_delta.GatedDeltaNetBackend", ("gdn_state", "gdn_conv", "gdn_position")
    ),
    "gdn2": LinearBackend(
        "gated_deltanet2.GatedDeltaNet2Backend",
        ("gdn2_state", "gdn2_conv", "gdn2_position"),
    ),
    "pgdn": LinearBackend(
        "pgdn.PreconditionedGatedDeltaNetBackend",
        ("pgdn_state", "pgdn_conv", "pgdn_position"),
    ),
    "kimi": LinearBackend(
        "kimi.KimiAttentionBackend", ("S", "kimi_conv", "kimi_position")
    ),
}
LINEAR_ALIASES = {"gated_deltanet": "gated_delta", "gated_deltanet2": "gdn2"}


def linear_backend(name: str) -> LinearBackend:
    canonical = LINEAR_ALIASES.get(name, name)
    if canonical not in LINEAR_BACKENDS:
        names = sorted(LINEAR_BACKENDS.keys() | LINEAR_ALIASES.keys())
        raise ValueError(f"Unknown backend '{name}'. Available: {names}")
    return LINEAR_BACKENDS[canonical]
