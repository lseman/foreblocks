"""CUDA attention must train Q/K/V through RoPE and residual additions."""

from unittest.mock import patch

import pytest
import torch

from foreblocks.kernels.attention.rotary import (
    triton_apply_rope,
    triton_apply_rope_bthd,
)
from foreblocks.kernels.elementwise.add import triton_add
from foreblocks.nn.transformer import TransformerEncoder

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def reference_rope(x, cos, sin, offset, interleaved=False, conjugate=False):
    length = x.size(2)
    positions = torch.arange(length, device=x.device)[None, :] + offset
    c, s = cos[positions].unsqueeze(1).float(), sin[positions].unsqueeze(1).float()
    if conjugate:
        s = -s
    rotary = cos.size(1) * 2
    if interleaved:
        a, b = x[..., :rotary:2].float(), x[..., 1:rotary:2].float()
        y = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
    else:
        a, b = x[..., : rotary // 2].float(), x[..., rotary // 2 : rotary].float()
        y = torch.cat((a * c - b * s, a * s + b * c), dim=-1)
    return torch.cat((y.to(x.dtype), x[..., rotary:]), dim=-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layout", ["bhtd", "bthd"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("conjugate", [False, True])
def test_rope_outputs_and_input_gradients(
    dtype, layout, interleaved, partial, conjugate
):
    torch.manual_seed(41)
    x = torch.randn(2, 3, 7, 16, device="cuda", dtype=dtype).requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    half = 5 if partial else 8
    cos = torch.randn(13, half * 2, device="cuda", dtype=dtype)[:, ::2]
    sin = torch.randn(half, 13, device="cuda", dtype=dtype).t()
    offsets = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    if layout == "bthd":
        out = triton_apply_rope_bthd(
            x.transpose(1, 2),
            cos,
            sin,
            offsets,
            interleaved=interleaved,
            conjugate=conjugate,
        ).transpose(1, 2)
    else:
        out, _ = triton_apply_rope(
            x, x[:, :1], cos, sin, offsets, interleaved=interleaved, conjugate=conjugate
        )
    expected = reference_rope(ref_x, cos, sin, offsets[:, None], interleaved, conjugate)
    grad = torch.randn_like(out)
    saved_grad = grad.clone()
    out.backward(grad)
    expected.backward(grad)
    tol = 0.04 if dtype == torch.bfloat16 else 0.004 if dtype == torch.float16 else 2e-6
    torch.testing.assert_close(out, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=tol, rtol=tol)
    torch.testing.assert_close(grad, saved_grad, atol=0, rtol=0)


@pytest.mark.parametrize("layout", ["bhtd", "bthd"])
def test_inplace_rope_nonleaf_gradients(layout):
    x = torch.randn(2, 3, 7, 16, device="cuda", requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    cos, sin = [torch.randn(9, 8, device="cuda") for _ in range(2)]
    working = x * 1
    if layout == "bthd":
        out = triton_apply_rope_bthd(
            working.transpose(1, 2), cos, sin, inplace=True
        ).transpose(1, 2)
    else:
        out, _ = triton_apply_rope(working, x[:, :1] * 1, cos, sin, inplace=True)
    grad = torch.randn_like(out)
    out.backward(grad)
    reference_rope(ref_x, cos, sin, 0).backward(grad)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("strided", [False, True])
def test_residual_add_keeps_both_gradients(strided):
    inputs = [torch.randn(2, 3, 7, device="cuda", requires_grad=True) for _ in range(2)]
    r, u = [x.transpose(1, 2) if strided else x for x in inputs]
    out = triton_add(r, u)
    torch.testing.assert_close(out, r + u)
    grad = torch.randn_like(out)
    out.backward(grad)
    for x in inputs:
        torch.testing.assert_close(x.grad, grad.transpose(1, 2) if strided else grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_cuda_transformer_all_attention_projections_train(dtype):
    torch.manual_seed(43)
    model = (
        TransformerEncoder(
            input_size=3,
            d_model=32,
            n_heads=2,
            n_kv_heads=1,
            num_layers=2,
            ff_dim=48,
            dropout=0,
            patching="none",
        )
        .cuda()
        .to(dtype)
    )
    reference = TransformerEncoder(model.config).cuda().to(dtype)
    reference.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 11, 3, device="cuda", dtype=dtype)
    target = torch.randn(2, 11, 32, device="cuda")
    with patch(
        "foreblocks.nn.embeddings.rotary.apply_rotary_emb",
        side_effect=AssertionError("unexpected RoPE fallback"),
    ):
        actual = model(x).last_hidden_state
    with (
        patch(
            "foreblocks.nn.attention.preparation.position.triton_apply_rope",
            side_effect=RuntimeError("use differentiable reference"),
        ),
        patch("foreblocks.nn.residual.fusions.TRITON_AVAILABLE", False),
    ):
        expected = reference(x).last_hidden_state
    (actual.float() - target).square().mean().backward()
    (expected.float() - target).square().mean().backward()
    tol = 0.03 if dtype == torch.bfloat16 else 0.004 if dtype == torch.float16 else 3e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    for name, parameter in model.named_parameters():
        if any(
            part in name
            for part in (
                "q_proj.weight",
                "k_up_proj.weight",
                "v_up_proj.weight",
                "feed_forward.block.w1.weight",
            )
        ):
            assert parameter.grad is not None, name
            assert parameter.grad.isfinite().all(), name
            assert parameter.grad.abs().sum() > 0, name
    for (name, a), (_, b) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        if a.grad is None or b.grad is None:
            assert a.grad is None and b.grad is None, name
        else:
            torch.testing.assert_close(
                a.grad, b.grad, atol=tol / 10, rtol=tol, msg=name
            )


def test_leaf_inplace_rope_rejected_before_mutation():
    x = torch.randn(2, 3, 7, 16, device="cuda", requires_grad=True)
    saved = x.detach().clone()
    cos, sin = [torch.randn(9, 8, device="cuda") for _ in range(2)]
    for layout in ["bhtd", "bthd"]:
        with pytest.raises(RuntimeError, match="leaf tensor"):
            if layout == "bthd":
                triton_apply_rope_bthd(x.transpose(1, 2), cos, sin, inplace=True)
            else:
                triton_apply_rope(x, x, cos, sin, inplace=True)
        torch.testing.assert_close(x, saved)


def test_separate_rope_tables_train_both_query_and_key():
    from foreblocks.kernels.attention.rotary import triton_apply_rope_pair

    inputs = [
        torch.randn(2, h, 7, 16, device="cuda", requires_grad=True) for h in [4, 2]
    ]
    refs = [x.detach().clone().requires_grad_() for x in inputs]
    cos_q, sin_q, cos_k, sin_k = [torch.randn(9, 8, device="cuda") for _ in range(4)]
    outputs = triton_apply_rope_pair(
        *inputs, cos_q, sin_q, cos_k, sin_k, seqlen_offset=1
    )
    expected = [
        reference_rope(x, c, s, 1)
        for x, c, s in zip(refs, [cos_q, cos_k], [sin_q, sin_k])
    ]
    for out, ref, x, ref_x in zip(outputs, expected, inputs, refs):
        grad = torch.randn_like(out)
        out.backward(grad)
        ref.backward(grad)
        torch.testing.assert_close(x.grad, ref_x.grad, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("training", [False, True])
def test_rope_rebuilds_inference_cache_before_autograd(training):
    model = TransformerEncoder(
        input_size=3,
        d_model=32,
        n_heads=2,
        num_layers=1,
        ff_dim=48,
        dropout=0,
        patching="none",
    ).cuda()
    x = torch.randn(2, 11, 3, device="cuda")
    with torch.inference_mode():
        model.eval()(x)
    model.train(training)
    y = model(x).last_hidden_state
    (y * torch.randn_like(y)).sum().backward()
    for name, parameter in model.named_parameters():
        if "q_proj.weight" in name:
            assert parameter.grad is not None and parameter.grad.isfinite().all(), name
