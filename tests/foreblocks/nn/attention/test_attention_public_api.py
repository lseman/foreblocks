"""Regression tests for the stable attention package surface."""

from __future__ import annotations

from foreblocks.nn import attention
from foreblocks.nn.attention import (
    AttentionConfig,
    AttentionShapeConfig,
    MultiAttention,
)
from foreblocks.nn.attention.algorithms import GatedDeltaNetBackend


def test_public_api_is_explicit_and_resolvable() -> None:
    assert attention.__all__
    assert len(attention.__all__) == len(set(attention.__all__))
    assert all(hasattr(attention, name) for name in attention.__all__)
    assert "torch" not in attention.__all__
    assert "GatedDeltaNetBackend" not in attention.__all__
    assert "PagedKVCache" not in attention.__all__
    assert GatedDeltaNetBackend.__name__ == "GatedDeltaNetBackend"


def test_multi_attention_consumes_grouped_config() -> None:
    config = AttentionConfig(shape=AttentionShapeConfig(d_model=16, n_heads=4))
    configured = MultiAttention(config)

    assert configured.d_model == 16
    assert configured.n_heads == 4
    assert configured.impl.context is configured.context


def test_attention_namespaces_keep_unused_implementations_unloaded() -> None:
    import subprocess
    import sys

    code = """
import sys
from foreblocks.nn import attention
from foreblocks.nn.attention import AttentionConfig, AttentionShapeConfig
from foreblocks.nn.attention import algorithms, cache, variants
assert 'foreblocks.nn.attention.multihead' not in sys.modules
assert not any(name.startswith('foreblocks.nn.attention.algorithms.linear.') for name in sys.modules)
assert 'foreblocks.nn.attention.cache.paged' not in sys.modules
assert 'foreblocks.nn.attention.variants.moba' not in sys.modules
assert set(attention.__all__).issubset(dir(attention))
for namespace in (attention, algorithms, cache, variants):
    try:
        getattr(namespace, 'not_an_export')
    except AttributeError:
        pass
    else:
        raise AssertionError(namespace.__name__)
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_standard_attention_does_not_load_other_algorithms() -> None:
    import subprocess
    import sys

    code = """
import sys
from foreblocks.nn.attention import AttentionConfig, AttentionShapeConfig, MultiAttention
module = MultiAttention(AttentionConfig(shape=AttentionShapeConfig(d_model=16, n_heads=4)))
assert not any(name.startswith('foreblocks.nn.attention.algorithms.') for name in sys.modules)
for name in ('moba', 'nsa', 'prob_sparse', 'sliding_window', 'softpick', 'spectral'):
    assert f'foreblocks.nn.attention.variants.{name}' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_linear_wrapper_loads_only_the_selected_backend() -> None:
    import subprocess
    import sys

    code = """
import sys
from foreblocks.nn.attention.algorithms import ModernLinearAttention
module = ModernLinearAttention(d_model=16, n_heads=4, backend='gla')
assert 'foreblocks.nn.attention.algorithms.linear.gla' in sys.modules
for name in ('rda', 'deltanet', 'gated_delta', 'gated_deltanet2', 'kimi'):
    assert f'foreblocks.nn.attention.algorithms.linear.{name}' not in sys.modules
assert 'foreblocks.nn.attention.algorithms.spectral.frequency' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )


def test_lazy_exports_resolve_to_the_concrete_classes() -> None:
    from importlib import import_module

    for module_name in ("algorithms", "algorithms.linear", "variants", "cache"):
        namespace = import_module(f"foreblocks.nn.attention.{module_name}")
        for name in namespace.__all__:
            exported = getattr(namespace, name)
            implementation = import_module(exported.__module__)
            assert exported is getattr(implementation, name)


def test_position_extension_preserves_parameter_paths_and_uniform_attention() -> None:
    import torch

    from foreblocks.nn.attention import (
        AttentionCacheConfig,
        AttentionPositionConfig,
        AttentionVariantConfig,
    )

    torch.manual_seed(31)
    module = MultiAttention(
        AttentionConfig(
            shape=AttentionShapeConfig(d_model=16, n_heads=4, dropout=0),
            cache=AttentionCacheConfig(use_mla=False),
            position=AttentionPositionConfig(encoding="none"),
            variant=AttentionVariantConfig(backend="eager", use_swiglu=False),
        )
    ).eval()
    keys = set(module.state_dict())
    assert keys == {
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "out_proj.weight",
        "out_proj.bias",
    }
    module.register_position_transform(
        "uniform", lambda q, k, context: (torch.zeros_like(q), k)
    )
    values = torch.randn(2, 8, 16, requires_grad=True)
    actual, _, _ = module(values)
    expected = module.out_proj(
        module.v_proj(values).mean(dim=1, keepdim=True)
    ).expand_as(actual)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    assert set(module.state_dict()) == keys


def test_linear_decoder_attention_ignores_masked_encoder_tokens():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    layer = AttentionLayer(8, method="linear", nhead=4, n_kv_heads=2).eval()
    query = torch.randn(2, 8)
    memory = torch.randn(2, 5, 8, requires_grad=True)
    padding = torch.tensor([[False, True, False, False, False],
                            [True, True, True, True, True]])
    mask = torch.tensor([[True, False, False, False, False]])
    out, _ = layer(query, memory, mask, padding)
    expected, _ = layer(query[:1], memory[:1, 2:])
    torch.testing.assert_close(out[:1], expected)
    gradient, = torch.autograd.grad(out.sum(), memory)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(gradient[padding | mask]) == 0


def test_decoder_attention_respects_dilated_and_padding_masks():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    query = torch.randn(2, 8)
    mask = torch.tensor([[False, True, True, False, False]])
    padding = torch.tensor([[False, False, False, False, True], [True] * 5])
    for method in ("dot", "mha", "multiscale", "probsparse", "sliding_window", "lsh"):
        layer = AttentionLayer(8, method=method, nhead=2, n_kv_heads=1,
                               large_batch_limit=2).eval()
        if method == "lsh":
            layer.random_rotations.zero_()  # All keys share a bucket.
        memory = torch.randn(2, 5, 8, requires_grad=True)
        out, weights = layer(query, memory, mask, padding)
        assert torch.isfinite(out).all()
        grad, = torch.autograd.grad(out.sum(), memory)
        assert grad[padding | mask].count_nonzero() == 0
        assert grad[0, 0].count_nonzero() > 0
        if weights is not None:
            assert weights[padding | mask].count_nonzero() == 0
            torch.testing.assert_close(weights[0].sum(), torch.ones(()))


def test_lsh_decoder_routes_grouped_heads_by_hash_sign():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    layer = AttentionLayer(4, method="lsh", nhead=2, n_kv_heads=1,
                           n_hashes=1, dropout=0).eval()
    with torch.no_grad():
        layer.random_rotations.copy_(torch.tensor([[[1.], [0.]]]))
        layer.q_proj.weight.copy_(torch.eye(4))
        layer.k_proj.weight.copy_(torch.eye(4)[:2])
        layer.v_proj.weight.copy_(torch.eye(4)[2:])
        layer.out_proj.weight.copy_(torch.eye(4))
    query = torch.tensor([[1., 0., -1., 0.]])
    memory = torch.tensor([[[2., 0., 7., 8.], [-2., 0., 3., 4.]]])
    context, _ = layer._lsh_attention(query, memory)
    torch.testing.assert_close(context, torch.tensor([[7., 8., 3., 4.]]))
    context, _ = layer._lsh_attention(query, memory[:, :1])
    torch.testing.assert_close(context, torch.tensor([[7., 8., 0., 0.]]))


def test_dot_decoder_reports_projected_attention_probabilities():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    layer = AttentionLayer(12, method="dot", nhead=4, n_kv_heads=2, dropout=0).eval()
    query = torch.randn(2, 12)
    memory = torch.randn(2, 3, 12)
    q, k, _ = layer._project_qkv(query[:, None], memory)
    # With one-hot values, the context contains each key's probability.
    values = torch.eye(3).expand_as(k)
    mask = torch.zeros(2, 4, 1, 3, dtype=torch.bool)
    mask[0, 1, :, :] = True
    mask[1, :, :, 1] = True
    for blocked in (None, mask):
        _, weights = layer(query, memory, attn_mask=blocked)
        expected = layer._torch_sdpa(q, k, values, blocked).mean(1)[:, 0]
        torch.testing.assert_close(weights, expected)


def test_cuda_grouped_decoder_attention_preserves_compact_kv(monkeypatch):
    import pytest
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    layer = AttentionLayer(128, nhead=4, n_kv_heads=2, dropout=0).eval().cuda().half()
    q, k, v = (torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True)
               for shape in ((2, 4, 1, 32), (2, 2, 64, 32), (2, 2, 64, 32)))
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1)
    )

    def expanded(_):
        pytest.fail("decoder expanded grouped keys or values before SDPA")

    monkeypatch.setattr(layer, "_repeat_kv", expanded)
    for limit in (4, 65536):
        layer.large_batch_limit = limit
        actual = layer._torch_sdpa(q, k, v)
        torch.testing.assert_close(actual, expected, atol=5e-4, rtol=5e-3)
        for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual.sum(), (q, k, v)),
            torch.autograd.grad(expected.sum(), (q, k, v), retain_graph=True),
        ):
            torch.testing.assert_close(actual_grad, expected_grad, atol=5e-4, rtol=5e-3)


def test_grouped_decoder_sdpa_preserves_each_query_mask():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    layer = AttentionLayer(16, nhead=4, n_kv_heads=2, dropout=0, large_batch_limit=2)
    q, k, v = (torch.randn(shape, dtype=torch.float64, requires_grad=True)
               for shape in ((2, 4, 2, 4), (2, 2, 7, 4), (2, 2, 7, 4)))
    mask = torch.rand(2, 4, 2, 7) > 0.5
    mask[0, 1, 0] = True
    actual = layer._torch_sdpa(q, k, v, mask)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=~mask
    )
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (q, k, v), upstream),
                               torch.autograd.grad(expected, (q, k, v), upstream))


def test_sliding_decoder_projects_only_visible_encoder_tokens():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    layer = AttentionLayer(8, encoder_hidden_size=12, method="sliding_window",
                           window_size=3, nhead=2, dropout=0).eval()
    query = torch.randn(2, 8)
    memory = torch.randn(2, 17, 12, requires_grad=True)
    lengths = []
    handle = layer.encoder_projection.register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[1])
    )
    actual, _ = layer(query, memory)
    handle.remove()
    assert lengths == [3]
    expected, _ = layer(query, memory[:, -3:])
    torch.testing.assert_close(actual, expected)
    gradient, = torch.autograd.grad(actual.sum(), memory)
    assert gradient[:, :-3].count_nonzero() == 0


def test_nan_padding_matches_zero_padding_in_decoder_outputs_and_gradients():
    import torch

    from foreblocks.nn.attention.layer import AttentionLayer

    query = torch.randn(2, 8)
    memory = torch.randn(2, 7, 4)
    padding = torch.tensor([[False, True, False, False, True, False, True], [True] * 7])
    for method in sorted(AttentionLayer._VALID_METHODS):
        layer = AttentionLayer(8, encoder_hidden_size=4, method=method, nhead=2,
                               n_kv_heads=1, window_size=4, dropout=0).eval()
        def evaluate(fill):
            source = memory.masked_fill(padding.unsqueeze(-1), fill).requires_grad_()
            output, weights = layer(query, source, key_padding_mask=padding)
            loss = output.square().sum()
            if weights is not None:
                loss = loss + weights.square().sum()
            gradients = torch.autograd.grad(loss, (source, layer.encoder_projection.weight))
            return output, weights, gradients

        actual = evaluate(float("nan"))
        torch.testing.assert_close(actual, evaluate(0))
        assert actual[2][0][padding].count_nonzero() == 0


def test_builtin_attention_construction_policies():
    from foreblocks.nn.attention.construction import PROJECTED_VARIANTS
    from foreblocks.nn.attention.variants.registry import (
        ATTENTION_VARIANTS,
        BACKEND_DISCOVERY_VARIANTS,
    )

    assert set(ATTENTION_VARIANTS.names()) >= PROJECTED_VARIANTS
    assert {"standard", "sype", "moba", "dilated_window"} <= PROJECTED_VARIANTS
    assert PROJECTED_VARIANTS.isdisjoint({"autocor", "frequency", "dwt"})
    assert PROJECTED_VARIANTS - {"sype", "moba"} == BACKEND_DISCOVERY_VARIANTS
