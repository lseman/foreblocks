"""Kimi gates follow log-rate parameterization; delta updates match two writes."""

import math

import pytest
import torch
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.kimi import (
    _HeadwiseRMSNorm,
    _KDA_Fast,
    _kda_seq_step,
)


def test_decay_uses_exponentiated_log_rate_and_correct_gradient():
    model = _KDA_Fast(16, 4, shortconv_mode="off", safe_updates=False).double()
    with torch.no_grad():
        model.A_log.copy_(torch.tensor([-1.0, 0.0, math.log(2), math.log(4)]))
        model.dt_bias.zero_()
    x = torch.zeros(2, 3, 16, dtype=torch.float64)
    alpha, g, beta = model._compute_gate_params(x, 8, 3)
    rate = model.A_log.exp()
    expected = (-rate * math.log(2)).exp()
    torch.testing.assert_close(
        alpha.reshape(2, 4, 3, 4), expected[None, :, None, None].expand(2, 4, 3, 4)
    )
    torch.testing.assert_close(
        g.reshape(2, 4, 3, 4),
        (-rate * math.log(2))[None, :, None, None].expand(2, 4, 3, 4),
    )
    torch.testing.assert_close(beta, torch.full_like(beta, 0.5))
    alpha.sum().backward()
    torch.testing.assert_close(
        model.A_log.grad, -rate.detach() * math.log(2) * expected.detach() * 24
    )
    assert (alpha < 1).all()
    assert (g < 0).all()


def test_safe_decay_clamp_preserves_gate_contract():
    model = _KDA_Fast(
        8, 2, shortconv_mode="off", safe_updates=True, alpha_min=0.1
    ).double()
    with torch.no_grad():
        model.A_log.fill_(math.log(10))
        model.dt_bias.zero_()
    alpha, g, _ = model._compute_gate_params(
        torch.zeros(1, 3, 8, dtype=torch.float64), 2, 3
    )
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.1))
    torch.testing.assert_close(g, torch.full_like(g, math.log(0.1)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_combined_update_outputs_and_all_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(81)
    tensors = [
        torch.randn(6, 5, 7, device=device, dtype=torch.float64),
        F.normalize(torch.randn(6, 5, device=device, dtype=torch.float64), dim=-1),
        torch.randn(6, 7, device=device, dtype=torch.float64),
        F.normalize(torch.randn(6, 5, device=device, dtype=torch.float64), dim=-1),
        torch.rand(6, 5, device=device, dtype=torch.float64),
        torch.rand(6, 1, device=device, dtype=torch.float64),
    ]
    tensors = [x.requires_grad_() for x in tensors]
    refs = [x.detach().clone().requires_grad_() for x in tensors]
    actual, state = _kda_seq_step(*tensors)
    s, k, v, q, alpha, beta = refs
    decayed = alpha.unsqueeze(-1) * s
    prediction = torch.bmm(k.unsqueeze(1), decayed).squeeze(1)
    ref_state = decayed - beta.unsqueeze(-1) * torch.bmm(
        k.unsqueeze(-1), prediction.unsqueeze(1)
    )
    ref_state = ref_state + beta.unsqueeze(-1) * torch.bmm(
        k.unsqueeze(-1), v.unsqueeze(1)
    )
    expected = torch.bmm(ref_state.transpose(1, 2), q.unsqueeze(-1)).squeeze(-1)
    grad_outputs = [torch.randn_like(x) for x in (actual, state)]
    actual_grads = torch.autograd.grad((actual, state), tensors, grad_outputs)
    expected_grads = torch.autograd.grad((expected, ref_state), refs, grad_outputs)
    for a, b in zip(
        (actual, state, *actual_grads), (expected, ref_state, *expected_grads)
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("scale", [1e-4, 1e3])
def test_kimi_norm_low_precision_is_finite(dtype, scale):
    norm = _HeadwiseRMSNorm(2, 7).to(dtype)
    x = (torch.randn(2, 2, 3, 7, dtype=dtype) * scale).requires_grad_()
    ref_x = x.detach().float().requires_grad_()
    expected = (ref_x * (ref_x.square().mean(-1, keepdim=True) + norm.eps).rsqrt()).to(
        dtype
    )
    actual = norm(x)
    grad = torch.randn_like(x)
    actual.backward(grad)
    expected.backward(grad)
    assert x.grad.isfinite().all()
    tol = 0.05 if dtype == torch.bfloat16 else 0.004
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(x.grad.float(), ref_x.grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_gate_exp_uses_float32_intermediates(dtype):
    model = _KDA_Fast(8, 2, shortconv_mode="off", safe_updates=True, alpha_min=0.1).to(
        dtype
    )
    with torch.no_grad():
        model.A_log.fill_(12)
        model.dt_bias.zero_()
    alpha, g, beta = model._compute_gate_params(torch.zeros(1, 3, 8, dtype=dtype), 2, 3)
    assert alpha.dtype == g.dtype == dtype
    assert alpha.isfinite().all() and g.isfinite().all() and beta.isfinite().all()
    torch.testing.assert_close(alpha, torch.full_like(alpha, 0.1))
    alpha.float().sum().backward()
    assert model.A_log.grad.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_autocast_retains_fp32_state_range():
    torch.manual_seed(83)
    model = _KDA_Fast(8, 2, shortconv_mode="off", chunk_size=0).cuda()
    x = torch.randn(2, 3, 8, device="cuda", requires_grad=True)
    state = torch.full((2, 2, 4, 4), 1e7, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        output, next_state = model(x, state)
    assert next_state.dtype == torch.float32
    assert next_state.abs().max() > torch.finfo(torch.float16).max
    assert output.isfinite().all() and next_state.isfinite().all()
    grad, = torch.autograd.grad(next_state.sum(), state)
    assert grad.isfinite().all() and grad.abs().max() > 0


@pytest.mark.parametrize("chunk_size", [0, 64])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_fla_retains_wider_state_on_padding(chunk_size, monkeypatch):
    from unittest.mock import Mock

    from foreblocks.integrations.fla.backend import is_fla_available
    from foreblocks.nn.attention.algorithms.linear import kimi

    if not is_fla_available("fla.ops.kda"):
        pytest.skip("requires FLA KDA")
    fused = Mock(wraps=kimi.fla_kda_forward)
    monkeypatch.setattr(kimi, "fla_kda_forward", fused)
    model = _KDA_Fast(64, 2, shortconv_mode="off", chunk_size=chunk_size).cuda().half()
    x = torch.zeros(1, 3, 64, device="cuda", dtype=torch.float16)
    state = torch.full((1, 2, 32, 32), 1e6, device="cuda")
    padding = torch.ones(1, 3, device="cuda", dtype=torch.bool)
    with torch.no_grad():
        _, final = model(x, state=state, padding_mask=padding)
    fused.assert_called_once()
    torch.testing.assert_close(final, state)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("backend,state_key,conv_key", [
    ("kimi", "S", "kimi_conv"),
    ("gated_delta", "gdn_state", "gdn_conv"),
    ("gated_deltanet2", "gdn2_state", "gdn2_conv"),
])
def test_empty_delta_chunk_preserves_stream(device, backend, state_key, conv_key):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from foreblocks.nn.attention.algorithms.linear import ModernLinearAttention

    model = ModernLinearAttention(32, 2, backend=backend, chunk_size=4, dropout=0).to(device)
    x = torch.randn(2, 3, 32, device=device)
    empty = x[:, :0].detach().requires_grad_()
    initial = {}
    y = model(empty, empty, empty, is_causal=True, layer_state=initial)[0]
    assert y.shape == empty.shape
    assert initial[state_key].count_nonzero() == 0
    assert torch.autograd.grad(y.sum(), empty)[0].shape == empty.shape
    with torch.no_grad():
        prefix = initial
        model(x, x, x, is_causal=True, layer_state=prefix)
        resumed = prefix.copy()
        model(empty, empty, empty, is_causal=True, layer_state=resumed)
        assert resumed[state_key] is prefix[state_key]
        for name, history in prefix[conv_key].items():
            assert resumed[conv_key][name] is history
        expected = model(x, x, x, is_causal=True, layer_state=prefix)[0]
        actual = model(x, x, x, is_causal=True, layer_state=resumed)[0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_kimi_chunk_solve_matches_recurrence_with_resets(device, dtype):
    from foreblocks.nn.attention.algorithms.linear.kimi import _kda_chunk_parallel

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(342)
    def rand(*shape):
        return torch.rand(*shape, device=device, dtype=dtype)

    length = 49
    decay = rand(4, length, 5)
    decay[:, 7, :] = 0
    decay[:, 15:19, 0] = 1
    decay[:, 26:, 3] = 0.001
    args = [
        rand(4, 5, 7),
        F.normalize(rand(2, 2, length, 5), dim=-1),
        F.normalize(rand(2, 2, length, 5), dim=-1),
        rand(4, length, 7),
        decay,
        rand(4, length, 1),
    ]
    args = [x.requires_grad_() for x in args]
    actual = torch.empty_like(args[3])
    final = _kda_chunk_parallel(*args, actual, 64)
    state, q, k, v, alpha, beta = args
    outputs = []
    for t in range(length):
        y, state = _kda_seq_step(
            state, k.flatten(0, 1)[:, t], v[:, t], q.flatten(0, 1)[:, t],
            alpha[:, t], beta[:, t],
        )
        outputs.append(y)
    expected = torch.stack(outputs, 1)
    weights = [torch.randn_like(x) for x in (actual, final)]
    grads = torch.autograd.grad((actual, final), args, weights)
    refs = torch.autograd.grad((expected, state), args, weights)
    tol = 2e-5 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(
        (actual, final, *grads), (expected, state, *refs), atol=tol, rtol=tol
    )
