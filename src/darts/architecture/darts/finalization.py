"""Discretize a searched DARTS model into a fixed architecture.

Two separate steps:

* :func:`select_architecture` reads the searched model and decides the
  discrete architecture — per-edge cell ops (diversity-aware), normalization
  mode, transformer sub-choices — returning a :class:`Genotype`. It does not
  modify the model.
* :func:`derive_final_architecture` selects, then converts a copy of the
  model to that architecture, keeping the searched weights of every chosen
  op. :func:`genotype.build_model_from_genotype` is the other conversion,
  for applying a saved genotype to a freshly built model.
"""

import copy
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...utils.tensors import as_probability_vector as _default_as_probability_vector
from ..blocks.transformers import (
    LightweightTransformerDecoder,
    LightweightTransformerEncoder,
)
from ..common.block_wrappers import _collect_layer_components
from ..common.inspector import _mean_softmax_top, _softmax_top
from ..common.norms import NORM_NAMES
from .cell_selection import _select_cell
from .converter import ArchitectureConverter
from .genotype import (
    Genotype,
    TransformerGenotype,
    apply_cell_choices,
    apply_norm_choice,
)

__all__ = ["select_architecture", "derive_final_architecture"]


def _extract_self_attention_type(module_obj) -> str:
    """Best-effort extraction of configured self-attention type."""
    if module_obj is None:
        return "unknown"

    direct = getattr(module_obj, "self_attention_type", None)
    if isinstance(direct, str) and direct and direct != "auto":
        return direct

    components = _collect_layer_components(module_obj, "self_attn")
    if components:
        modes = getattr(
            components[0],
            "MODES",
            ("sdp", "linear", "probsparse", "cosine", "local"),
        )
        top = _mean_softmax_top(
            components,
            direct_attr="attention_type",
            logits_attr="attn_alphas",
            mode_names=modes,
        )
        if top is not None:
            return str(top)

    return "unknown"


def _extract_encoder_patch_mode(module_obj) -> str:
    if module_obj is None:
        return "unknown"

    direct = getattr(module_obj, "patching_mode", None)
    if isinstance(direct, str) and direct and direct != "auto":
        return direct

    logits = getattr(module_obj, "patch_alpha_logits", None)
    mode_names = getattr(module_obj, "patch_mode_names", ("direct", "patch"))
    if isinstance(logits, torch.Tensor) and logits.numel() == len(mode_names):
        top_idx = int(logits.argmax().item())
        if 0 <= top_idx < len(mode_names):
            return str(mode_names[top_idx])

    resolver = getattr(module_obj, "resolve_patch_mode", None)
    if callable(resolver):
        try:
            return str(resolver())
        except Exception:
            pass

    return "unknown"


def _extract_self_attention_position(module_obj) -> str:
    if module_obj is None:
        return "unknown"
    components = _collect_layer_components(module_obj, "self_attn")
    if not components:
        return "unknown"
    modes = tuple(
        getattr(
            components[0],
            "POSITION_MODES",
            ("rope", "alibi", "none", "seasonal", "sinusoidal", "learned", "relative"),
        )
    )
    top = _mean_softmax_top(
        components,
        direct_attr="position_mode",
        logits_attr="position_alphas",
        mode_names=modes,
    )
    return str(top) if top is not None else "unknown"


def _extract_ffn_mode(module_obj) -> str:
    if module_obj is None:
        return "unknown"
    components = _collect_layer_components(module_obj, "ffn")
    if not components:
        return "unknown"
    modes = tuple(getattr(components[0], "MODE_NAMES", ("swiglu", "moe")))
    top = _mean_softmax_top(
        components,
        direct_attr="ffn_mode",
        logits_attr="ffn_alphas",
        mode_names=modes,
    )
    return str(top) if top is not None else "unknown"


def _extract_decoder_style(module_obj) -> str:
    if module_obj is None:
        return "unknown"

    direct = getattr(module_obj, "decode_style", None)
    if isinstance(direct, str) and direct and direct != "auto":
        return direct

    logits = getattr(module_obj, "decode_style_alphas", None)
    style_names = tuple(
        getattr(
            module_obj,
            "decode_style_names",
            ("autoregressive", "informer", "autoformer"),
        )
    )
    top = _softmax_top(logits, style_names)
    if top is not None:
        return top

    resolver = getattr(module_obj, "resolve_decode_style", None)
    if callable(resolver):
        try:
            return str(resolver())
        except Exception:
            pass

    return "unknown"


def _extract_cross_attention_type(module_obj) -> str:
    if module_obj is None:
        return "unknown"

    submodule = getattr(module_obj, "transformer", None)
    if submodule is None:
        submodule = getattr(module_obj, "rnn", None)
    if submodule is None:
        return "unknown"

    direct = getattr(submodule, "cross_attention_type", None)
    if isinstance(direct, str) and direct and direct != "auto":
        return direct

    components = _collect_layer_components(submodule, "cross_attn")
    if not components:
        return "unknown"
    modes = tuple(
        getattr(
            components[0],
            "MODES",
            ("none", "sdp", "linear", "probsparse", "cosine", "local"),
        )
    )
    top = _mean_softmax_top(
        components,
        direct_attr="attention_type",
        logits_attr="attn_alphas",
        mode_names=modes,
    )
    return str(top) if top is not None else "unknown"


def _extract_cross_attention_position(module_obj) -> str:
    if module_obj is None:
        return "unknown"
    submodule = getattr(module_obj, "transformer", None)
    if submodule is None:
        submodule = getattr(module_obj, "rnn", None)
    if submodule is None:
        return "unknown"
    components = _collect_layer_components(submodule, "cross_attn")
    if not components:
        return "unknown"
    modes = tuple(
        getattr(
            components[0],
            "POSITION_MODES",
            ("rope", "alibi", "none", "seasonal", "sinusoidal", "learned", "relative"),
        )
    )
    top = _mean_softmax_top(
        components,
        direct_attr="position_mode",
        logits_attr="position_alphas",
        mode_names=modes,
    )
    return str(top) if top is not None else "unknown"


def _extract_decoder_query_mode(model_obj) -> str:
    if model_obj is None:
        return "unknown"
    direct = getattr(model_obj, "decoder_query_mode", None)
    if isinstance(direct, str) and direct and direct != "auto":
        return direct
    logits = getattr(model_obj, "decoder_query_alphas", None)
    names = getattr(
        model_obj,
        "decoder_query_mode_names",
        (
            "repeat_last",
            "zeros",
            "learned_horizon_queries",
            "shifted_target",
            "future_covariate_queries",
        ),
    )
    if isinstance(logits, torch.Tensor) and logits.numel() == len(names):
        return str(names[int(logits.argmax().item())])
    resolver = getattr(model_obj, "resolve_decoder_query_mode", None)
    if callable(resolver):
        try:
            return str(resolver())
        except Exception:
            pass
    return "unknown"


def _print_decomposition_choice(module: nn.Module, label: str):
    """Print decomposition status and dominant mode for a mixed block."""
    decomp = getattr(module, "searchable_decomp", None)
    if decomp is None:
        print(f"   → {label} Decomposition: disabled")
        return

    logits = getattr(decomp, "alpha_logits", None)
    if logits is None or logits.numel() == 0:
        print(f"   → {label} Decomposition: enabled (weights unavailable)")
        return

    with torch.no_grad():
        weights = F.softmax(logits.detach(), dim=0)
        top_idx = int(weights.argmax().item())
        top_weight = float(weights[top_idx].item())
        mode_names = [
            "none",
            "moving_avg_trend",
            "seasonal_residual",
            "learnable_filter",
        ]
        mode = mode_names[top_idx] if top_idx < len(mode_names) else f"mode_{top_idx}"
        enabled = mode != "none"
        status = "enabled" if enabled else "disabled"
        print(
            f"   → {label} Decomposition: {status} ({mode}, weight: {top_weight:.3f})"
        )


def _select_norm(model: nn.Module, prob_fn) -> str | None:
    alpha = getattr(model, "norm_alpha", None)
    if alpha is None:
        return None
    if alpha.numel() != len(NORM_NAMES):
        raise ValueError(
            f"model has {alpha.numel()} normalization modes, "
            f"expected {len(NORM_NAMES)} ({NORM_NAMES})"
        )
    norm_weights = prob_fn(alpha, 1.0).detach()
    return NORM_NAMES[int(norm_weights.argmax().item())]


def _forecast_submodule(block: nn.Module | None) -> nn.Module | None:
    if block is None:
        return None
    sub = getattr(block, "transformer", None)
    return sub if sub is not None else getattr(block, "rnn", None)


def _select_encoder(model: nn.Module) -> TransformerGenotype | None:
    top_encoder = _forecast_submodule(getattr(model, "forecast_encoder", None))
    if not isinstance(top_encoder, LightweightTransformerEncoder):
        return None
    return TransformerGenotype(
        self_attention_type=_extract_self_attention_type(top_encoder),
        self_attention_position=_extract_self_attention_position(top_encoder),
        patch_mode=_extract_encoder_patch_mode(top_encoder),
        ffn_mode=_extract_ffn_mode(top_encoder),
    )


def _select_decoder(model: nn.Module) -> TransformerGenotype | None:
    decoder = getattr(model, "forecast_decoder", None)
    top_decoder = _forecast_submodule(decoder)
    if top_decoder is None:
        return None
    geno = TransformerGenotype(decode_style=_extract_decoder_style(decoder))
    if getattr(decoder, "memory_pool_bridges", None) is not None:
        idx = int(decoder.memory_query_alphas.detach().argmax().item())
        geno.memory_pool_queries = decoder.memory_query_options[idx]
    elif hasattr(decoder, "memory_pool_bridges") or hasattr(decoder, "memory_pool"):
        geno.memory_pool_queries = getattr(
            getattr(decoder, "memory_pool", None), "num_queries", 0
        )
    if isinstance(top_decoder, LightweightTransformerDecoder):
        geno.self_attention_type = _extract_self_attention_type(top_decoder)
        geno.self_attention_position = _extract_self_attention_position(top_decoder)
        geno.cross_attention_type = _extract_cross_attention_type(decoder)
        geno.cross_attention_position = _extract_cross_attention_position(decoder)
        geno.ffn_mode = _extract_ffn_mode(top_decoder)
    return geno


def select_architecture(
    model: nn.Module,
    as_probability_vector_fn: Callable[[torch.Tensor, float], torch.Tensor]
    | None = None,
) -> Genotype:
    """Decide the discrete architecture a searched model converged to.

    Reads architecture weights only; *model* is not modified. The returned
    :class:`Genotype` names cell ops by their :data:`OP_REGISTRY` key and the
    normalization mode by its :data:`NORM_NAMES` entry, so it can be applied
    with :func:`genotype.build_model_from_genotype`.
    """
    # Edge routing weights differ between train and eval mode; select from the
    # eval-mode weights, then restore each module's own training flag.
    training_flags = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        return _select_architecture(model, as_probability_vector_fn)
    finally:
        for module, was_training in training_flags:
            module.training = was_training


def _select_architecture(model: nn.Module, as_probability_vector_fn) -> Genotype:
    prob_fn = as_probability_vector_fn or _default_as_probability_vector
    decoder_query_mode = _extract_decoder_query_mode(model)
    return Genotype(
        arch_mode=str(getattr(model, "arch_mode", "unknown")),
        input_dim=getattr(model, "input_dim", None),
        hidden_dim=getattr(model, "hidden_dim", None),
        seq_length=getattr(model, "seq_length", None),
        forecast_horizon=getattr(model, "forecast_horizon", None),
        norm=_select_norm(model, prob_fn),
        cells=[
            _select_cell(cell_idx, cell)
            for cell_idx, cell in enumerate(getattr(model, "cells", []))
        ],
        encoder=_select_encoder(model),
        decoder=_select_decoder(model),
        decoder_query_mode=(
            decoder_query_mode if decoder_query_mode != "unknown" else None
        ),
    )


def _print_genotype(genotype: Genotype, model: nn.Module) -> None:
    if genotype.norm is not None:
        print(f"   → Fixing Input Normalization: {genotype.norm}")
        if hasattr(model, "forecast_encoder"):
            _print_decomposition_choice(model.forecast_encoder, "Encoder")
        if hasattr(model, "forecast_decoder"):
            _print_decomposition_choice(model.forecast_decoder, "Decoder")

    for cell in genotype.cells:
        for edge in cell.edges:
            weight = edge.op_weight if edge.op_weight is not None else float("nan")
            print(
                f"   Cell {cell.cell_idx}, Edge {edge.edge_idx}: {edge.operation} "
                f"(weight: {weight:.3f})"
            )
        print(
            f"   Cell {cell.cell_idx}: unique ops selected={len(cell.op_distribution)}, "
            f"distribution={cell.op_distribution}"
        )

    enc = genotype.encoder
    if enc is not None:
        print(f"   → Encoder Self-Attention: {enc.self_attention_type}")
        print(f"   → Encoder Attention Position: {enc.self_attention_position}")
        print(f"   → Encoder Tokenizer: {enc.patch_mode}")
        print(f"   → Encoder FFN: {enc.ffn_mode}")

    dec = genotype.decoder
    if dec is not None:
        if dec.self_attention_type != "unknown" or dec.cross_attention_type is not None:
            print(f"   → Decoder Self-Attention: {dec.self_attention_type}")
            print(f"   → Decoder Attention Position: {dec.self_attention_position}")
            print(f"   → Decoder Cross-Attention: {dec.cross_attention_type}")
            print(f"   → Decoder Cross Position: {dec.cross_attention_position}")
            print(f"   → Decoder FFN: {dec.ffn_mode}")
        print(f"   → Decoder Style: {dec.decode_style}")
        print(
            f"   → Decoder Query Generator: {genotype.decoder_query_mode or 'unknown'}"
        )


def derive_final_architecture(
    model: nn.Module,
    as_probability_vector_fn: Callable[[torch.Tensor, float], torch.Tensor]
    | None = None,
    *,
    return_genotype: bool = False,
) -> nn.Module | tuple[nn.Module, Genotype]:
    """Create optimized model with fixed operations based on search results.

    Runs :func:`select_architecture`, then converts a deep copy of *model* to
    the selected architecture, reusing the searched weights of every chosen
    op. When ``return_genotype`` is True, also returns that :class:`Genotype`
    so the architecture can be exported, inspected, or rebuilt later via
    :func:`genotype.build_model_from_genotype` without re-running search.
    """
    new_model = copy.deepcopy(model)
    new_model.eval()

    print("🔧 Deriving final architecture...")
    genotype = select_architecture(new_model, as_probability_vector_fn)
    _print_genotype(genotype, new_model)

    if genotype.norm is not None:
        apply_norm_choice(new_model, genotype.norm)
    if hasattr(new_model, "cells"):
        apply_cell_choices(new_model, genotype.cells, reuse_trained_ops=True)

    device = next(new_model.parameters()).device
    arch_mode = genotype.arch_mode

    # Transformer blocks: the converter resolves sub-choices from the trained
    # alphas itself (and keeps soft choices for non-GDAS models), so only the
    # cross-attention choice is passed through, as before.
    encoder = getattr(new_model, "forecast_encoder", None)
    if encoder is not None:
        try:
            top_encoder = _forecast_submodule(encoder)
            if top_encoder is None:
                raise ValueError("Could not locate forecast encoder transformer")
            print(f"   → Fixing Forecast Encoder: {type(top_encoder).__name__}")
            new_model.forecast_encoder = ArchitectureConverter.create_fixed_encoder(
                encoder,
            ).to(device)
        except Exception as e:
            print(f"Warning: Could not fix encoder architecture: {e}")
            print("Falling back to weight fixing...")
            ArchitectureConverter.fix_mixed_weights(encoder)
    else:
        print(f"   → Fixing Forecast Encoder: not used in arch_mode={arch_mode}")

    decoder = getattr(new_model, "forecast_decoder", None)
    if decoder is not None:
        try:
            top_decoder = _forecast_submodule(decoder)
            if top_decoder is None:
                raise ValueError("Could not locate forecast decoder transformer")
            print(f"   → Fixing Forecast Decoder: {type(top_decoder).__name__}")
            cross_attention_type = (
                genotype.decoder.cross_attention_type
                if genotype.decoder is not None
                and genotype.decoder.cross_attention_type is not None
                else _extract_cross_attention_type(decoder)
            )
            print(f"   → Fixing Decoder Cross-Attention: {cross_attention_type}")
            new_model.forecast_decoder = ArchitectureConverter.create_fixed_decoder(
                decoder,
                cross_attention_type=cross_attention_type,
            ).to(device)
        except Exception as e:
            print(f"Warning: Could not fix decoder architecture: {e}")
            print("Falling back to weight fixing...")
            ArchitectureConverter.fix_mixed_weights(decoder)
    else:
        print(f"   → Fixing Forecast Decoder: not used in arch_mode={arch_mode}")
        print(f"   → Fixing Decoder Cross-Attention: not used in arch_mode={arch_mode}")

    if genotype.decoder_query_mode is not None and hasattr(
        new_model, "freeze_decoder_query_mode"
    ):
        try:
            new_model.freeze_decoder_query_mode(genotype.decoder_query_mode)
        except Exception:
            pass

    print("✓ Architecture derivation completed")

    if not return_genotype:
        return new_model
    return new_model, genotype
