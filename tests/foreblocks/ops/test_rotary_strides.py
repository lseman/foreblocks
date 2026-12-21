"""RoPE parity for independently strided cosine and sine caches."""

import pytest
import torch

from foreblocks.kernels.attention.rotary import (
    triton_apply_rope,
    triton_apply_rope_bthd,
)

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("layout", ["bhtd", "bthd"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_independently_strided_caches(layout, interleaved, conjugate, dtype):
    torch.manual_seed(42)
    # Different strides along both axes, with partial rotary dimensions.
    cos = torch.randn(23, 12, device="cuda", dtype=dtype)[:, ::2]
    sin = torch.randn(6, 46, device="cuda", dtype=dtype)[:, ::2].t()
    x = torch.randn(2, 3, 9, 16, device="cuda", dtype=dtype)
    offset = 2
    c = cos[offset:offset + 9].float()[None, None]
    s = sin[offset:offset + 9].float()[None, None]
    if conjugate:
        s = -s
    expected = x.clone()
    if interleaved:
        a, b = x[..., :12:2].float(), x[..., 1:12:2].float()
        expected[..., :12:2] = a * c - b * s
        expected[..., 1:12:2] = a * s + b * c
    else:
        a, b = x[..., :6].float(), x[..., 6:12].float()
        expected[..., :6] = a * c - b * s
        expected[..., 6:12] = a * s + b * c
    kwargs = dict(seqlen_offset=offset, interleaved=interleaved, conjugate=conjugate)
    if layout == "bthd":
        actual = triton_apply_rope_bthd(x.transpose(1, 2), cos, sin, **kwargs)
        actual = actual.transpose(1, 2)
    else:
        actual, actual_k = triton_apply_rope(x, x[:, :1], cos, sin, **kwargs)
        torch.testing.assert_close(actual_k, expected[:, :1], atol=0.04, rtol=0.01)
    tol = 0.04 if dtype == torch.bfloat16 else 0.004 if dtype == torch.float16 else 2e-6
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(actual[..., 12:], x[..., 12:], atol=0, rtol=0)


@pytest.mark.parametrize("layout", ["bhtd", "bthd"])
def test_cache_shape_mismatch_rejected(layout):
    x = torch.randn(2, 3, 9, 16, device="cuda")
    cos = torch.ones(12, 6, device="cuda")
    sin = torch.zeros(12, 5, device="cuda")
    with pytest.raises(ValueError, match="matching shapes"):
        if layout == "bthd":
            triton_apply_rope_bthd(x.transpose(1, 2), cos, sin)
        else:
            triton_apply_rope(x, x, cos, sin)


@pytest.mark.parametrize("offset_stride", [0, 2])
def test_strided_batch_offsets_preserve_outputs_and_gradients(offset_stride):
    x = torch.randn(2, 1, 3, 8, device="cuda", requires_grad=True)
    cos, sin = [torch.randn(12, 4, device="cuda") for _ in range(2)]
    storage = torch.tensor([2, 5, 7, 3], device="cuda")
    offsets = storage[:1].expand(2) if offset_stride == 0 else storage[::2]
    actual = triton_apply_rope(x, x, cos, sin, seqlen_offset=offsets)[0]
    expected = torch.cat(
        [
            triton_apply_rope(
                x[i : i + 1], x[i : i + 1], cos, sin, seqlen_offset=int(offsets[i])
            )[0]
            for i in range(2)
        ]
    )
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
    )


@pytest.mark.parametrize("interleaved", [False, True])
def test_tensor_offsets_outside_cache_preserve_tokens_and_gradients(interleaved):
    x = torch.randn(2, 4, 1, 8, device="cuda", requires_grad=True)
    offsets = torch.tensor([-1, 2], device=x.device)
    cos = torch.full((4, 3), -1.0, device=x.device)
    actual = triton_apply_rope_bthd(
        x, cos, torch.zeros_like(cos), seqlen_offset=offsets, interleaved=interleaved
    )
    positions = offsets[:, None] + torch.arange(4, device=x.device)
    valid = ((positions >= 0) & (positions < 4))[:, :, None, None]
    expected = torch.cat((torch.where(valid, -x[..., :6], x[..., :6]), x[..., 6:]), -1)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(expected, x, grad)[0]
    )


@pytest.mark.parametrize("interleaved", [False, True])
def test_odd_width_rotary_kernel_preserves_unpaired_channels(interleaved):
    from foreblocks.nn.embeddings.rotary import apply_rotary_emb_torch

    x = torch.randn(2, 3, 7, 13, device="cuda", requires_grad=True).transpose(1, 2)
    phase = torch.randn(7, 5, device=x.device)
    actual = triton_apply_rope_bthd(x, phase.cos(), phase.sin(), interleaved=interleaved)
    expected = apply_rotary_emb_torch(x, phase.cos(), phase.sin(), interleaved)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[..., 10:], x[..., 10:], atol=0, rtol=0)
    grad = torch.randn_like(x)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0],
                               torch.autograd.grad(expected, x, grad)[0])
