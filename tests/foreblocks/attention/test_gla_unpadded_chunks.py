"""Unpadded GLA chunks must match the independent gated-state recurrence."""

import pytest
import torch
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.gla import GLABackend


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("length,chunk_size", [(1, 64), (7, 4), (65, 64)])
def test_chunk_outputs_state_and_all_gradients(device, dtype, length, chunk_size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(63)
    model = GLABackend(15, 3, 0, chunk_size=chunk_size).to(device=device, dtype=dtype)
    tensors = [
        F.normalize(torch.randn(2, 3, length, 5, device=device, dtype=dtype), dim=-1)
        for _ in range(2)
    ]
    tensors += [
        torch.randn(2, 3, length, 5, device=device, dtype=dtype),
        -torch.rand(2, 3, length, 5, device=device, dtype=dtype) / 16,
        torch.randn(2, 3, 5, 5, device=device, dtype=dtype),
    ]
    tensors = [x.requires_grad_() for x in tensors]
    refs = [x.detach().clone().requires_grad_() for x in tensors]
    saved = tensors[-1].detach().clone()
    actual, state = model._chunk_forward(*tensors)
    expected, ref_state = model._recurrent_forward(*refs)
    gradients = [torch.randn_like(x) for x in (actual, state)]
    actual_grads = torch.autograd.grad((actual, state), tensors, gradients)
    expected_grads = torch.autograd.grad((expected, ref_state), refs, gradients)
    tol = 1e-10 if dtype == torch.float64 else 4e-5
    for a, b in zip(
        (actual, state, *actual_grads), (expected, ref_state, *expected_grads)
    ):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    torch.testing.assert_close(tensors[-1], saved, atol=0, rtol=0)
