"""Small low-precision RMSNorm inputs need stable forward/backward intermediates."""

import math

import pytest
import torch

from foreblocks.nn.normalization.rms_norm import RMSNorm


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["affine", "plain", "simple"])
@pytest.mark.parametrize("scale", [1e-4, 1e3])
def test_small_rmsnorm_matches_float32_reference(device, dtype, kind, scale):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(44)
    norm = RMSNorm(
        16, elementwise_affine=kind == "affine", use_simple_rmsnorm=kind == "simple"
    ).to(device=device, dtype=dtype)
    x = (torch.randn(2, 7, 16, device=device, dtype=dtype) * scale).requires_grad_()
    ref_x = x.detach().float().requires_grad_()
    expected = ref_x * (ref_x.square().mean(-1, keepdim=True) + norm.eps).rsqrt()
    if kind == "simple":
        expected = expected * math.sqrt(16)
    ref_weight = None
    if norm.weight is not None:
        ref_weight = norm.weight.detach().float().requires_grad_()
        expected = expected * ref_weight
    expected = expected.to(dtype)
    actual = norm(x)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    assert actual.dtype == dtype
    assert x.grad.isfinite().all()
    tol = 0.04 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(x.grad.float(), ref_x.grad, atol=tol, rtol=tol)
    if ref_weight is not None:
        torch.testing.assert_close(
            norm.weight.grad.float(), ref_weight.grad, atol=tol, rtol=tol
        )
