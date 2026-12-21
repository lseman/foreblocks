"""Shared gated-delta normalization is stable and preserves flattened heads."""

import pytest
import torch

from foreblocks.nn.attention.algorithms.linear.gated_common import HeadRMSNorm
from foreblocks.nn.attention.algorithms.linear.kimi import _HeadwiseRMSNorm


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


@pytest.mark.parametrize("norm_class", [HeadRMSNorm, _HeadwiseRMSNorm])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_head_norm_large_values_match_double(dtype, norm_class):
    norm = norm_class(2, 4).to(dtype)
    x = (torch.arange(1, 9).reshape(1, 2, 1, 4) * 1e25).to(dtype).requires_grad_()
    ref = x.detach().double().requires_grad_()
    expected = ref * (ref.square().mean(-1, keepdim=True) + norm.eps).rsqrt()
    result = norm(x)
    torch.testing.assert_close(result, expected.to(dtype))
    grad, = torch.autograd.grad(result.sum(), x)
    ref_grad, = torch.autograd.grad(expected.sum(), ref)
    torch.testing.assert_close(grad, ref_grad.to(dtype), atol=1e-32, rtol=0.01)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype,large", [(torch.float16, 60000), (torch.float32, 1e30), (torch.bfloat16, 1e30)])
def test_delta_head_direction_matches_double(device, dtype, large):
    from foreblocks.nn.attention.algorithms.linear.base import normalize_head_direction

    value = torch.tensor([[large, -large], [0, 0], [1e-5, 0]], dtype=dtype, device=device).requires_grad_()
    ref = value.detach().double().requires_grad_()
    actual = normalize_head_direction(value, 1e-3)
    expected = torch.nn.functional.normalize(ref, dim=-1, eps=1e-3)
    torch.testing.assert_close(actual, expected.to(dtype))
    (grad,) = torch.autograd.grad(actual.sum(), value)
    (ref_grad,) = torch.autograd.grad(expected.sum(), ref)
    torch.testing.assert_close(grad, ref_grad.to(dtype), atol=0, rtol=0.01)
