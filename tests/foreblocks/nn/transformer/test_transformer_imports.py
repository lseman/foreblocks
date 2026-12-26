"""Public import surface of the transformer package."""

import importlib
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module_name,class_name",
    [
        ("base", "BaseTransformerLayer"),
        ("encoder", "TransformerEncoderLayer"),
        ("decoder", "TransformerDecoderLayer"),
        ("mixing", "MixingTransformer"),
    ],
)
def test_layers_are_exported_from_the_package(module_name, class_name):
    package = importlib.import_module("foreblocks.nn.transformer")
    layers = importlib.import_module("foreblocks.nn.transformer.layers")
    implementation = importlib.import_module(
        f"foreblocks.nn.transformer.layers.{module_name}"
    )
    layer_class = getattr(implementation, class_name)
    assert getattr(package, class_name) is layer_class
    assert getattr(layers, class_name) is layer_class


@pytest.mark.parametrize(
    "class_name",
    ["BaseTransformerLayer", "TransformerEncoderLayer", "TransformerDecoderLayer"],
)
def test_public_layer_import_does_not_load_model_stacks(class_name):
    code = f"""
import sys
from foreblocks.nn.transformer import {class_name}
for stack in ("base", "encoder", "decoder"):
    assert f"foreblocks.nn.transformer.{{stack}}" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_transformer_configuration_does_not_import_attention_implementations():
    code = """
import sys
from foreblocks.nn.transformer import TransformerConfig
config = TransformerConfig(d_model=16, n_heads=4)
assert 'foreblocks.nn.attention.multihead' not in sys.modules
assert not any(name.startswith('foreblocks.nn.attention.algorithms.') for name in sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_residual_execution_does_not_import_stack_checkpointing():
    code = """
import sys
from foreblocks.nn.transformer.runtime.execution import LayerExecutionStrategy
assert 'foreblocks.nn.transformer.runtime.checkpointing' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_moved_runtime_helpers_keep_their_former_import_locations():
    from foreblocks.nn.transformer import base
    from foreblocks.nn.transformer.runtime import (
        checkpointing,
        execution,
        forward,
        outputs,
        preparation,
    )

    for name in preparation.__all__:
        assert getattr(forward, name) is getattr(preparation, name)
    assert forward.build_decoder_output is outputs.build_decoder_output
    assert base.StackTrace is forward.StackTrace
    for name in checkpointing.__all__:
        assert getattr(execution, name) is getattr(checkpointing, name)


@pytest.mark.parametrize(
    "legacy,current,symbol",
    [
        ("attention_config", "config.attention", "build_attention_config"),
        ("validation", "config.validation", "validate_components"),
    ],
)
def test_config_helpers_keep_existing_import_paths(legacy, current, symbol):
    root = "foreblocks.nn.transformer"
    old = importlib.import_module(f"{root}.{legacy}")
    new = importlib.import_module(f"{root}.{current}")
    assert getattr(old, symbol) is getattr(new, symbol)


def test_block_and_mixer_imports_resolve_to_the_same_types():
    from foreblocks.nn import transformer
    from foreblocks.nn.transformer import blocks, sequence_mixers
    from foreblocks.nn.transformer.blocks import specs
    from foreblocks.nn.transformer.sequence_mixers import adapter

    for name in ("GQA", "Mamba2", "Mamba3", "Raven", "DenseFFN", "MoE", "MHC"):
        assert getattr(transformer, name) is getattr(blocks, name)
        assert getattr(blocks, name) is getattr(specs, name)
    assert sequence_mixers.SequenceMixerAdapter is adapter.SequenceMixerAdapter
    assert transformer.SEQUENCE_MIXERS is sequence_mixers.SEQUENCE_MIXERS
