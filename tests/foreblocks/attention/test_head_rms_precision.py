"""Shared gated-delta normalization is stable and preserves flattened heads."""

import pytest
import torch

from foreblocks.nn.attention.algorithms.linear.gated_common import HeadRMSNorm


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("flattened", [False, True])
@pytest.mark.parametrize("scale", [1e-4, 1e3])
def test_head_norm_outputs_and_gradients(dtype, flattened, scale):
    torch.manual_seed(56)
    norm = HeadRMSNorm(3, 7).to(dtype)
    norm.weight.data.uniform_(0.5, 1.5)
    x = (torch.randn(2, 3, 5, 7, dtype=dtype) * scale).requires_grad_()
    acc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    ref_x = x.detach().to(acc_dtype).requires_grad_()
    ref_weight = norm.weight.detach().to(acc_dtype).requires_grad_()
    actual = norm(x.reshape(6, 5, 7)).reshape(x.shape) if flattened else norm(x)
    expected = (
        ref_x
        * (ref_x.square().mean(-1, keepdim=True) + norm.eps).rsqrt()
        * ref_weight[None, :, None, :]
    ).to(dtype)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    tol = (
        0.05
        if dtype == torch.bfloat16
        else 0.004
        if dtype == torch.float16
        else 2e-5
        if dtype == torch.float32
        else 1e-10
    )
    assert x.grad.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(x.grad.to(acc_dtype), ref_x.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(
        norm.weight.grad.to(acc_dtype), ref_weight.grad, atol=tol, rtol=tol
    )
