"""DeltaNet chunk solves match the independent sequential delta recurrence."""

import pytest
import torch
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.deltanet import DeltaNetBackend


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("length,chunk_size", [(1, 64), (7, 4), (19, 8)])
def test_chunk_outputs_state_and_all_gradients(device, dtype, length, chunk_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(61)
    model = DeltaNetBackend(15, 3, 0, chunk_size=chunk_size).to(
        device=device, dtype=dtype
    )
    tensors = [
        F.normalize(torch.randn(2, 3, length, 5, device=device, dtype=dtype), dim=-1)
        for _ in range(2)
    ]
    tensors += [
        torch.randn(2, 3, length, 5, device=device, dtype=dtype),
        torch.randn(2, 3, 5, 5, device=device, dtype=dtype),
        torch.rand(2, 3, length, 1, device=device, dtype=dtype),
    ]
    tensors = [x.requires_grad_() for x in tensors]
    refs = [x.detach().clone().requires_grad_() for x in tensors]
    saved_state = tensors[3].detach().clone()
    actual, state = model._chunk_forward(*tensors)
    expected, ref_state = model._recurrent_forward(*refs)
    gradients = [torch.randn_like(x) for x in (actual, state)]
    actual_grads = torch.autograd.grad((actual, state), tensors, gradients)
    expected_grads = torch.autograd.grad((expected, ref_state), refs, gradients)
    tol = 1e-10 if dtype == torch.float64 else 3e-5
    for a, b in zip(
        (actual, state, *actual_grads), (expected, ref_state, *expected_grads)
    ):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    torch.testing.assert_close(tensors[3], saved_state, atol=0, rtol=0)


def test_direct_chunk_solve_retains_cross_call_gradients():
    torch.manual_seed(62)
    model = DeltaNetBackend(8, 2, 0, chunk_size=4).double()
    q, k = [
        F.normalize(
            torch.randn(1, 2, 11, 4, dtype=torch.float64), dim=-1
        ).requires_grad_()
        for _ in range(2)
    ]
    v = torch.randn_like(q, requires_grad=True)
    beta = torch.rand(1, 2, 11, 1, dtype=torch.float64, requires_grad=True)
    initial = torch.randn(1, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    values = [q, k, v, initial, beta]
    _, state = model._chunk_forward(
        q[:, :, :5], k[:, :, :5], v[:, :, :5], initial, beta[:, :, :5]
    )
    actual, _ = model._chunk_forward(
        q[:, :, 5:], k[:, :, 5:], v[:, :, 5:], state, beta[:, :, 5:]
    )
    expected, _ = model._recurrent_forward(*values)
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, values, grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected[:, :, 5:], values, grad)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b)
    assert actual_grads[1][:, :, :5].abs().sum() > 0
    assert actual_grads[2][:, :, :5].abs().sum() > 0
