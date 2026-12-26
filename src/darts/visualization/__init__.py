"""Visualization sub-package: architecture diagram rendering.

Standalone matplotlib-based diagram generation for transformer/DARTS
architectures. Not part of the search or training pipeline — used for
producing illustrative figures from a trained model or an explicit spec.
"""

from importlib import import_module

__all__ = [
    "draw_single_block",
    "draw_encoder_decoder",
    "draw_selected_transformer_architecture",
    "make_encoder_layers",
    "make_decoder_layers",
    "make_hybrid_layers",
    "extract_selected_transformer_spec",
    "extract_selected_cell_specs",
    "extract_logged_cell_specs",
    "draw_selected_darts_cell_topology",
    "draw_model_summary",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".specs" if name.startswith("extract_") else ".transformer_diagram"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
