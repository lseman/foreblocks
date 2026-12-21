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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_affine_rmsnorm_amp_preserves_activation_dtype(dtype):
    norm = RMSNorm(64).to(device="cuda", dtype=dtype)
    x = torch.full((8, 96, 64), 300.0, device="cuda", dtype=dtype, requires_grad=True)
    with torch.autocast("cuda", dtype=dtype):
        y = norm(x)
    assert y.dtype == dtype
    torch.testing.assert_close(y, torch.ones_like(y))
    y.mean().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(norm.weight.grad).all()


@pytest.mark.parametrize("simple", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_simple_block_rmsnorm_large_fp16_inputs(simple, device):
    from foreblocks.nn.blocks.simple import RMSNorm as BlockNorm

    model = BlockNorm(16, use_simple_rmsnorm=simple).to(device=device, dtype=torch.float16)
    x = torch.linspace(-1000, 1000, 64, device=device).half().reshape(4, 16).requires_grad_()
    baseline = x.detach().float().requires_grad_()
    expected = baseline * (baseline.square().mean(-1, keepdim=True) + model.eps).rsqrt()
    if simple:
        expected = expected * 4
    actual = model(x)
    torch.testing.assert_close(actual, expected.half())
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x)[0],
                               torch.autograd.grad(expected.sum(), baseline)[0].half())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA dispatch")
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.float64])
def test_rmsnorm_mixed_scale_dtype_is_independent_of_kernel_threshold(weight_dtype):
    from foreblocks.kernels.normalization.rms_norm import rms_norm

    x = torch.randn(128, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    weight = torch.randn(64, device="cuda", dtype=weight_dtype, requires_grad=True)
    eager = rms_norm(x, weight, min_numel=x.numel() + 1)
    actual = rms_norm(x, weight, min_numel=0)
    torch.testing.assert_close(actual, eager)
    upstream = torch.randn_like(eager)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, weight), upstream),
                               torch.autograd.grad(eager, (x, weight), upstream))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA dispatch")
@pytest.mark.parametrize("mixed_scale", [False, True])
def test_residual_norm_matches_reference_gradients(mixed_scale):
    from foreblocks.nn.residual.fusions import fused_dropout_add_norm

    norm = RMSNorm(64).cuda()
    if not mixed_scale:
        norm.half()
    value = 1000 if mixed_scale else 40000
    residual = torch.full((32, 64), value, device="cuda", dtype=torch.float16, requires_grad=True)
    update = residual.detach().clone().requires_grad_()
    actual = fused_dropout_add_norm(residual, update, norm, 0.0, True)
    summed = residual.float() + update.float()
    baseline = summed * (summed.square().mean(-1, keepdim=True) + norm.eps).rsqrt() * norm.weight
    expected = baseline.to(torch.promote_types(norm.weight.dtype, residual.dtype))
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    inputs = (residual, update, norm.weight)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, upstream),
                               torch.autograd.grad(expected, inputs, upstream), atol=2e-5, rtol=0.002)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA dispatch")
@pytest.mark.parametrize("fused", [False, True])
def test_frozen_rmsnorm_scale_skips_gradient_workspace(monkeypatch, fused):
    from importlib import import_module
    kernels = import_module("foreblocks.kernels.normalization.rms_norm")
    if not kernels.TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    def unexpected(*args):
        pytest.fail("allocated a reduction workspace for a frozen scale")
    monkeypatch.setattr(kernels, "_new_grad_weight_partials", unexpected)
    x = torch.randn(64, 128, device="cuda", requires_grad=True)
    weight = torch.randn(128, device=x.device)
    update = torch.randn_like(x)
    if fused:
        actual = kernels.fused_add_rmsnorm(x, update, weight, 1e-5)
        ref_input = x + update
    else:
        actual = kernels.rms_norm(x, weight, 1e-5)
        ref_input = x
    reference = kernels.rms_norm_fallback(ref_input, weight, 1e-5)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, upstream)[0],
                               torch.autograd.grad(reference, x, upstream)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA dispatch")
@pytest.mark.parametrize("fused", [False, True])
def test_rmsnorm_scale_only_backward_matches_reference(fused):
    from foreblocks.kernels.normalization.rms_norm import fused_add_rmsnorm, rms_norm, rms_norm_fallback

    x = torch.randn(64, 128, device="cuda")
    weight = torch.randn(128, device="cuda", requires_grad=True)
    update = torch.randn_like(x)
    actual = fused_add_rmsnorm(x, update, weight, 1e-5) if fused else rms_norm(x, weight, 1e-5)
    expected = rms_norm_fallback(x + update if fused else x, weight, 1e-5)
    upstream = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, weight, upstream)[0],
                               torch.autograd.grad(expected, weight, upstream)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_scale_bias_preserves_eager_rounding(dtype):
    from foreblocks.kernels.normalization.rms_norm import TRITON_AVAILABLE, triton_scale_bias

    if not TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    torch.manual_seed(7)
    x = torch.randn(128, 64, device="cuda", dtype=dtype)
    alpha, beta = torch.randn(2, 64, device="cuda", dtype=dtype)
    torch.testing.assert_close(triton_scale_bias(x, alpha, beta), x * alpha + beta, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_affine_helpers_preserve_training_gradients():
    from foreblocks.kernels.normalization.rms_norm import (
        TRITON_AVAILABLE, triton_fused_rmsnorm_scale_bias, triton_scale_bias,
    )

    if not TRITON_AVAILABLE:
        pytest.skip("requires Triton")
    x = torch.randn(3, 7, device="cuda", requires_grad=True)
    w, alpha, beta = [torch.randn(7, device="cuda", requires_grad=True) for _ in range(3)]
    for out, ref, params in [
        (triton_scale_bias(x, alpha, beta), x * alpha + beta, (x, alpha, beta)),
        (triton_fused_rmsnorm_scale_bias(x, w, alpha, beta, 1e-5),
         x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w * alpha + beta,
         (x, w, alpha, beta)),
    ]:
        grad = torch.randn_like(out)
        torch.testing.assert_close(torch.autograd.grad(out, params, grad),
                                   torch.autograd.grad(ref, params, grad))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fused_residual_norm_broadcast_and_promotion(device):
    from foreblocks.kernels.normalization.rms_norm import fused_add_rmsnorm

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    residual = torch.randn(2, 4, 8, device=device, dtype=torch.float16, requires_grad=True)
    update = torch.randn(1, 1, 8, device=device, requires_grad=True)
    weight = torch.randn(8, device=device, dtype=torch.float64, requires_grad=True)
    actual = fused_add_rmsnorm(residual, update, weight, 1e-5)
    x = residual + update
    expected = x * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * weight
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    inputs = (residual, update, weight)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_large_finite_rmsnorm_rows_match_double_reference(device):
    from foreblocks.kernels.normalization.rms_norm import rms_norm

    torch.manual_seed(93)
    x = (torch.randn(256, 32, device=device) * 1e22).requires_grad_()
    w = torch.randn(32, device=device, requires_grad=True)
    actual = rms_norm(x, w)
    ref = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6) * w.double()
    grad = torch.randn_like(actual)
    torch.testing.assert_close(actual, ref.float(), rtol=2e-5, atol=1e-6)
    dx, dw = torch.autograd.grad(actual, (x, w), grad)
    rx, rw = torch.autograd.grad(ref, (x, w), grad.double())
    torch.testing.assert_close(dx, rx, rtol=3e-5, atol=1e-28)
    torch.testing.assert_close(dw, rw, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_global_adaptive_rmsnorm_large_batches_match_fp64(device):
    from foreblocks.nn.normalization.rms_norm import AdaptiveRMSNorm

    module = AdaptiveRMSNorm(7, global_rms=True, use_bias=True).to(device)
    scales = torch.tensor([1e22, 1e-4], device=device)[:, None, None]
    x = (torch.randn(2, 7, 13, device=device).transpose(1, 2) * scales).requires_grad_()
    actual = module(x)
    y = x.double()
    reference = y * (y.square().mean((-2, -1), keepdim=True) + module.eps).rsqrt()
    reference = reference * module.weight * module.alpha + module.beta
    torch.testing.assert_close(actual, reference.float())
    grad = torch.randn_like(actual)
    inputs = (x, *module.parameters())
    grads = torch.autograd.grad(actual, inputs, grad)
    expected = torch.autograd.grad(reference, inputs, grad.double())
    torch.testing.assert_close(grads[0][0], expected[0][0], atol=1e-28, rtol=3e-5)
    torch.testing.assert_close(grads, expected, atol=5e-5, rtol=3e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("broadcast", [True, False])
def test_residual_sum_exceeding_fp16_range_normalizes_before_cast(device, broadcast):
    from foreblocks.kernels.normalization.rms_norm import fused_add_rmsnorm

    x = torch.full((2, 3, 8), 50000., device=device, dtype=torch.float16, requires_grad=True)
    shape = (1, 1, 8) if broadcast else x.shape
    update = torch.linspace(10000., 40000., 8, device=device, dtype=x.dtype).expand(shape).clone().requires_grad_()
    weight = torch.ones(8, device=device, dtype=x.dtype, requires_grad=True)
    actual = fused_add_rmsnorm(x, update, weight, 1e-5)
    total = x.double() + update.double()
    expected = total * (total.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * weight.double()
    torch.testing.assert_close(actual, expected.half())
    grad = torch.randn_like(actual)
    inputs = (x, update, weight)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad.double()))
