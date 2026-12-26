"""Configure MultiAttention and register its components directly on the owner."""

from foreblocks.nn.attention.variants.registry import PROJECTED_VARIANTS

from .modules import initialize_modules
from .settings import configure_attention, print_config

__all__ = [
    "PROJECTED_VARIANTS",
    "configure_attention",
    "initialize_modules",
    "print_config",
]
