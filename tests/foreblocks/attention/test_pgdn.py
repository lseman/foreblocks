"""PGDN against the scalar recurrence, including its second streaming state."""

from copy import deepcopy

import pytest
import torch

from foreblocks.nn.attention.algorithms.linear import (
    ModernLinearAttention,
    PreconditionedGatedDeltaNetBackend,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def reference(q, k, v, g, beta, gp, bp, memory, statistic, center, bound):
    outputs = []
    for t in range(q.size(2)):
        statistic = (
            gp[:, :, t, None].exp() * statistic
            + bp[:, :, t, None] * k[:, :, t].square()
        )
        r = (statistic + 1e-6).log() - center[None, :, None]
        write = k[:, :, t] * torch.exp(
            -torch.log(q.new_tensor(bound)) * r / (1 + r.abs())
        )
        memory = g[:, :, t, None, None].exp() * memory
        error = v[:, :, t] - torch.einsum("bhkv,bhk->bhv", memory, k[:, :, t])
        memory = memory + torch.einsum(
            "bhk,bhv->bhkv", write, beta[:, :, t, None] * error
        )
        outputs.append(torch.einsum("bhkv,bhk->bhv", memory, q[:, :, t]))
    return torch.stack(outputs, 2), memory, statistic


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("chunk", [0, 4, 16])
@pytest.mark.parametrize("strong_decay", [False, True])
def test_scan_matches_independent_recurrence_and_gradients(
    device, dtype, chunk, strong_decay
):
    torch.manual_seed(37)
    module = PreconditionedGatedDeltaNetBackend(
        8, 2, d_key=3, d_val=4, chunk_size=chunk
    ).to(device=device, dtype=dtype)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    q, k = (torch.nn.functional.normalize(rand(2, 2, 9, 3), dim=-1) for _ in range(2))
    v = rand(2, 2, 9, 4)
    g, gp = (-rand(2, 2, 9).abs() - (80 if strong_decay else 0.01) for _ in range(2))
    beta, bp = (rand(2, 2, 9).sigmoid() for _ in range(2))
    memory, statistic = rand(2, 2, 3, 4), rand(2, 2, 3).square()
    inputs = [t.requires_grad_() for t in (q, k, v, g, beta, gp, bp, memory, statistic)]
    clones = [t.detach().clone().requires_grad_() for t in inputs]
    center = module.log_atk_scale.detach().clone().requires_grad_()
    out, states = module._scan(*inputs[:7], tuple(inputs[7:]))
    expected = reference(*clones, center, 1.5)
    actual = (out, *states)
    tolerance = 3e-5 if dtype == torch.float32 else 1e-10
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=tolerance, rtol=tolerance)
    weights = [torch.randn_like(t) for t in actual]
    grads = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(actual, weights)),
        [*inputs, module.log_atk_scale],
    )
    expected_grads = torch.autograd.grad(
        sum((a * w).sum() for a, w in zip(expected, weights)), [*clones, center]
    )
    for a, b in zip(grads, expected_grads):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=tolerance * 10, rtol=tolerance * 10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["chunk", "recurrent"])
@pytest.mark.parametrize("position", ["none", "rope"])
def test_padding_compaction_streaming_and_frozen_states(device, mode, position):
    torch.manual_seed(23)
    module = (
        ModernLinearAttention(
            16,
            2,
            backend="pgdn",
            dropout=0,
            mode=mode,
            chunk_size=4,
            pos_encoding_type=position,
        )
        .to(device)
        .eval()
    )
    x = torch.randn(2, 11, 16, device=device)
    mask = torch.tensor(
        [[1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1], [0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0]],
        device=device,
        dtype=torch.bool,
    )
    dirty = x.masked_fill(mask[..., None], float("nan"))
    with torch.no_grad():
        full_state = {}
        full = module(
            dirty, dirty, dirty, key_padding_mask=mask, layer_state=full_state
        )[0]
        assert torch.isfinite(full).all() and not full[mask].count_nonzero()
        for row in range(2):
            compact = x[row : row + 1, ~mask[row]]
            compact_state = {}
            expected = module(compact, compact, compact, layer_state=compact_state)[0]
            torch.testing.assert_close(
                full[row, ~mask[row]], expected[0], atol=3e-5, rtol=3e-5
            )
            for actual, expected_state in zip(
                full_state["pgdn_state"], compact_state["pgdn_state"]
            ):
                torch.testing.assert_close(
                    actual[row : row + 1], expected_state, atol=3e-5, rtol=3e-5
                )
        state, outputs = {}, []
        for start, end in [(0, 3), (3, 4), (4, 11)]:
            piece = dirty[:, start:end]
            outputs.append(
                module(
                    piece,
                    piece,
                    piece,
                    key_padding_mask=mask[:, start:end],
                    layer_state=state,
                )[0]
            )
        torch.testing.assert_close(torch.cat(outputs, 1), full, atol=3e-5, rtol=3e-5)
        before = deepcopy(state)
        padded = torch.full((2, 7, 16), float("nan"), device=device)
        output = module(
            padded,
            padded,
            padded,
            key_padding_mask=torch.ones(2, 7, device=device, dtype=torch.bool),
            layer_state=state,
        )[0]
        assert not output.count_nonzero()
        for a, b in zip(state["pgdn_state"], before["pgdn_state"]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        for key in state["pgdn_conv"]:
            torch.testing.assert_close(
                state["pgdn_conv"][key], before["pgdn_conv"][key], atol=0, rtol=0
            )


@pytest.mark.parametrize("device", DEVICES)
def test_chunk_and_recurrent_module_parameter_gradients(device):
    torch.manual_seed(17)
    module = (
        ModernLinearAttention(16, 2, backend="pgdn", dropout=0, chunk_size=4)
        .to(device)
        .double()
    )
    replica = deepcopy(module)
    replica.impl.chunk_size = 0
    x = torch.randn(2, 9, 16, device=device, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    state, other = {}, {}
    actual = module(x, x, x, layer_state=state)[0]
    expected = replica(y, y, y, layer_state=other)[0]
    (
        actual.square().sum() + sum(t.square().sum() for t in state["pgdn_state"])
    ).backward()
    (
        expected.square().sum() + sum(t.square().sum() for t in other["pgdn_state"])
    ).backward()
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(x.grad, y.grad, atol=1e-9, rtol=1e-9)
    for (name, a), (_, b) in zip(module.named_parameters(), replica.named_parameters()):
        assert a.grad is not None, name
        torch.testing.assert_close(a.grad, b.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_keeps_states_fp32_and_gradients_finite(device):
    module = ModernLinearAttention(16, 2, backend="pgdn", dropout=0, chunk_size=4).to(
        device
    )
    x = torch.randn(2, 9, 16, device=device, requires_grad=True)
    state = {}
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        output = module(x, x, x, layer_state=state)[0]
        loss = output.float().square().mean()
    loss.backward()
    assert all(t.dtype == torch.float32 for t in state["pgdn_state"])
    assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(squash_x=2.1),
        dict(squash_x=0.5),
        dict(squash_eps=0),
        dict(d_key=-1),
        dict(cross_attention=True),
        dict(pos_encoding_type="alibi"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        PreconditionedGatedDeltaNetBackend(16, 2, **kwargs)


def test_distinct_encoder_inputs_are_rejected():
    module = ModernLinearAttention(16, 2, backend="pgdn")
    x = torch.randn(1, 4, 16)
    with pytest.raises(ValueError, match="self-attention"):
        module(x, x.clone(), x)


def test_transformer_registry_and_checkpoint_roundtrip():
    from foreblocks.nn.attention import AttentionConfig, AttentionShapeConfig
    from foreblocks.nn.transformer.attention_backends import (
        build_layer_attention_backend,
    )

    config = AttentionConfig(
        shape=AttentionShapeConfig(d_model=16, n_heads=2, dropout=0)
    )
    module = build_layer_attention_backend("pgdn", config).eval()
    assert isinstance(module, PreconditionedGatedDeltaNetBackend)
    replica = build_layer_attention_backend("pgdn", config).eval()
    replica.load_state_dict(module.state_dict())
    x = torch.randn(2, 9, 16)
    torch.testing.assert_close(module(x)[0], replica(x)[0])


@pytest.mark.parametrize("device", DEVICES)
def test_future_tokens_cannot_change_prefix(device):
    torch.manual_seed(67)
    module = (
        ModernLinearAttention(16, 2, backend="pgdn", dropout=0, chunk_size=4)
        .to(device)
        .eval()
    )
    x = torch.randn(2, 11, 16, device=device)
    changed = x.clone()
    changed[:, 5:] = 100 * torch.randn_like(changed[:, 5:])
    with torch.no_grad():
        before = module(x, x, x)[0]
        after = module(changed, changed, changed)[0]
    torch.testing.assert_close(before[:, :5], after[:, :5], atol=1e-6, rtol=1e-6)


def test_identity_preconditioner_reduces_to_gated_delta():
    from foreblocks.nn.attention.algorithms.linear import GatedDeltaNetBackend

    torch.manual_seed(71)
    pgdn = (
        PreconditionedGatedDeltaNetBackend(16, 2, squash_x=1, dropout=0, chunk_size=4)
        .double()
        .eval()
    )
    gdn = GatedDeltaNetBackend(16, 2, dropout=0, chunk_size=4).double().eval()
    gdn.load_state_dict(pgdn.core.state_dict())
    x = torch.randn(2, 11, 16, dtype=torch.float64)
    with torch.no_grad():
        actual, states = pgdn.forward_standalone(x)
        expected, memory = gdn.forward_standalone(x)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(states[0], memory, atol=1e-10, rtol=1e-10)


def test_pgdn_forecasting_stack_forward_backward():
    from foreblocks.nn.transformer import TransformerConfig, TransformerEncoder

    model = TransformerEncoder(
        TransformerConfig(
            input_size=2,
            output_size=2,
            d_model=16,
            n_heads=2,
            num_layers=1,
            ff_dim=32,
            dropout=0,
            patching="none",
            attention="pgdn",
        )
    )
    x = torch.randn(2, 9, 2, requires_grad=True)
    output = model(x).last_hidden_state
    assert output.shape == (2, 9, 16)
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    backend = model.layers[0]._self_attn()
    assert backend.a_atk_proj.weight.grad is not None
    assert torch.isfinite(backend.a_atk_proj.weight.grad).all()


def test_standalone_rope_continuation_uses_valid_prefix_lengths():
    torch.manual_seed(53)
    module = PreconditionedGatedDeltaNetBackend(
        16, 2, dropout=0, pos_encoding_type="rope", use_short_conv=False
    ).eval()
    x = torch.randn(2, 7, 16)
    padding = torch.tensor([[True, False, True], [False, False, False]])
    full_padding = torch.nn.functional.pad(padding, (0, 4))
    with torch.no_grad():
        full, full_state = module.forward_standalone(x, key_padding_mask=full_padding)
        _, prefix = module.forward_standalone(x[:, :3], key_padding_mask=padding)
        tail, state = module.forward_standalone(
            x[:, 3:], prefix, position_offset=(~padding).sum(-1)
        )
    torch.testing.assert_close(tail, full[:, 3:], atol=3e-5, rtol=3e-5)
    for actual, expected in zip(state, full_state):
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [1, 4, 16, 17])
def test_fused_decode_matches_recurrence_across_cache_updates(monkeypatch, length):
    from unittest.mock import Mock

    from foreblocks.nn.attention.algorithms.linear import pgdn

    if not pgdn.HAS_TRITON:
        pytest.skip("requires Triton")
    fused = Mock(wraps=pgdn.pgdn_step)
    monkeypatch.setattr(pgdn, "pgdn_step", fused)
    torch.manual_seed(11)
    model = PreconditionedGatedDeltaNetBackend(24, 3, d_key=7, d_val=19).cuda().eval()
    x = torch.randn(2, length, 24, device="cuda")
    slow_state = fast_state = None
    for step in range(4):
        padding = torch.zeros(2, length, dtype=torch.bool, device="cuda")
        padding[step % 2, ::2] = True
        expected, slow_state = model.forward_standalone(x, slow_state, padding)
        with torch.no_grad():
            actual, fast_state = model.forward_standalone(x, fast_state, padding)
        for got, want in zip((actual, *fast_state), (expected, *slow_state)):
            torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
    assert fused.call_count == (4 if length <= 16 else 0)


@pytest.mark.parametrize("device", DEVICES)
def test_failed_chunk_preserves_pgdn_memory_history_and_positions(device, monkeypatch):
    model = PreconditionedGatedDeltaNetBackend(
        8, 2, dropout=0, use_short_conv=True, pos_encoding_type="rope"
    ).to(device)
    x = torch.randn(2, 4, 8, device=device)
    padding = torch.tensor([[False, True, False, True], [False] * 4], device=device)
    state = {}
    model(x, key_padding_mask=padding, layer_state=state)
    expected_state = state.copy()
    expected = model(x, key_padding_mask=padding, layer_state=expected_state)[0]
    before = state.copy()
    histories = state["pgdn_conv"].copy()

    def fail(*args):
        raise RuntimeError("output projection failed")

    with monkeypatch.context() as patch:
        patch.setattr(model.core.o_proj, "forward", fail)
        with pytest.raises(RuntimeError, match="projection failed"):
            model(x, key_padding_mask=padding, layer_state=state)
    assert all(state[key] is value for key, value in before.items())
    assert all(state["pgdn_conv"][key] is value for key, value in histories.items())
    torch.testing.assert_close(model(x, key_padding_mask=padding, layer_state=state)[0], expected)
    torch.testing.assert_close(state, expected_state)


@pytest.mark.parametrize("device", DEVICES)
def test_pgdn_chunk_retains_only_final_statistic(device):
    model = PreconditionedGatedDeltaNetBackend(32, 4, chunk_size=64).to(device)
    with torch.no_grad():
        _, _, state = model(torch.randn(2, 64, 32, device=device), layer_state={})
    _, statistic = state["pgdn_state"]
    assert statistic.is_contiguous()
    assert statistic.untyped_storage().nbytes() == statistic.numel() * statistic.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_pgdn_kernel_handles_strided_state_and_center():
    pytest.importorskip("triton")
    from foreblocks.kernels.attention.pgdn import pgdn_step

    torch.manual_seed(93)

    def rand(*shape):
        return torch.rand(*shape, device="cuda")

    q, k = (torch.nn.functional.normalize(rand(2, 3, 7, 5), dim=-1) for _ in range(2))
    v = rand(2, 3, 7, 19)
    g, b, gp, bp = (rand(2, 3, 7) for _ in range(4))
    memory = rand(2, 3, 19, 5).transpose(-1, -2)
    statistic = rand(2, 3, 10)[..., ::2]
    center = rand(6)[::2]
    args = q, k, v, -g, b, -gp, bp, memory, statistic, center
    expected = reference(*args, 2.0)
    output, state = pgdn_step(*args, 1e-6, 2.0)
    torch.testing.assert_close((output, *state), expected, atol=2e-6, rtol=2e-6)
    with pytest.raises(RuntimeError, match="inference-only"):
        pgdn_step(q.requires_grad_(), *args[1:], 1e-6, 2.0)
