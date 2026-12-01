"""Chunked normalized attention preserves recurrent state and its gradients."""

import pytest
import torch

from foreblocks.ops.attention.chunked_causal_linear_attention import (
    chunked_causal_linear_attn,
)


def recurrent(q, k, v, initial):
    dtype = torch.promote_types(q.dtype, torch.float32)
    q, k, v = [x.to(dtype) for x in (q, k, v)]
    z, s = initial
    outputs = []
    for t in range(q.size(2)):
        z = z + k[:, :, t]
        s = s + k[:, :, t, :, None] * v[:, :, t, None, :]
        outputs.append(
            (q[:, :, t, :, None] * s).sum(-2)
            / ((q[:, :, t] * z).sum(-1, keepdim=True) + 1e-6)
        )
    return torch.stack(outputs, 2), (z, s)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("length,chunk", [(1, 4), (7, 3), (17, 8)])
def test_outputs_final_state_and_all_gradients(device, length, chunk):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(51)
    tensors = [
        torch.rand(2, 3, length, 5, device=device, dtype=torch.float64),
        torch.rand(2, 3, length, 5, device=device, dtype=torch.float64),
        torch.randn(2, 3, length, 7, device=device, dtype=torch.float64),
        torch.rand(2, 3, 5, device=device, dtype=torch.float64),
        torch.randn(2, 3, 5, 7, device=device, dtype=torch.float64),
    ]
    tensors = [x.requires_grad_() for x in tensors]
    refs = [x.detach().clone().requires_grad_() for x in tensors]
    saved = [x.detach().clone() for x in tensors]
    actual, state = chunked_causal_linear_attn(
        *tensors[:3],
        chunk_size=chunk,
        initial_state=tuple(tensors[3:]),
        output_final_state=True,
    )
    expected, ref_state = recurrent(*refs[:3], tuple(refs[3:]))
    grad_outputs = [torch.randn_like(x) for x in (actual, *state)]
    grads = torch.autograd.grad((actual, *state), tensors, grad_outputs)
    ref_grads = torch.autograd.grad((expected, *ref_state), refs, grad_outputs)
    for a, b in zip((actual, *state, *grads), (expected, *ref_state, *ref_grads)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    for a, b in zip(tensors, saved):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_low_precision_streamed_chunks_match_full(dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(52)
    q, k = [torch.rand(2, 3, 19, 17, device="cuda", dtype=dtype) for _ in range(2)]
    v = torch.randn(2, 3, 19, 23, device="cuda", dtype=dtype)
    initial = (
        torch.rand(2, 3, 17, device="cuda"),
        torch.randn(2, 3, 17, 23, device="cuda"),
    )
    expected, ref_state = recurrent(q, k, v, initial)
    state = initial
    outputs = []
    with torch.no_grad():
        for start, end in [(0, 7), (7, 18), (18, 19)]:
            out, state = chunked_causal_linear_attn(
                q[:, :, start:end],
                k[:, :, start:end],
                v[:, :, start:end],
                initial_state=state,
                output_final_state=True,
                chunk_size=4,
            )
            outputs.append(out)
    tol = 0.01 if dtype == torch.bfloat16 else 0.001 if dtype == torch.float16 else 2e-6
    torch.testing.assert_close(
        torch.cat(outputs, 2).float(), expected, atol=tol, rtol=tol
    )
    for a, b in zip(state, ref_state):
        assert a.dtype == torch.float32
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_two_chunks_retain_autograd_history():
    torch.manual_seed(53)
    q, k = [
        torch.rand(1, 2, 13, 5, dtype=torch.float64, requires_grad=True)
        for _ in range(2)
    ]
    v = torch.randn(1, 2, 13, 7, dtype=torch.float64, requires_grad=True)
    refs = [x.detach().clone().requires_grad_() for x in (q, k, v)]
    _, state = chunked_causal_linear_attn(
        q[:, :, :6], k[:, :, :6], v[:, :, :6], output_final_state=True, chunk_size=4
    )
    actual = chunked_causal_linear_attn(
        q[:, :, 6:], k[:, :, 6:], v[:, :, 6:], initial_state=state, chunk_size=4
    )
    expected = chunked_causal_linear_attn(*refs, chunk_size=4)[:, :, 6:]
    actual.square().sum().backward()
    expected.square().sum().backward()
    for a, b in zip((q, k, v), refs):
        torch.testing.assert_close(a.grad, b.grad)
    assert k.grad[:, :, :6].abs().sum() > 0
    assert v.grad[:, :, :6].abs().sum() > 0


def test_rda_inference_state_does_not_retain_tokenwise_storage():
    from foreblocks.nn.attention.algorithms.linear.rda import RDABackend

    model = RDABackend(16, 2, 0).eval()
    x = torch.randn(2, 137, 16)
    state = {}
    with torch.no_grad():
        model(x, x, x, is_causal=True, layer_state=state)
    for key in ("k_sum", "kv_sum"):
        value = state[key]
        assert value.untyped_storage().nbytes() == value.numel() * value.element_size()


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_nonpositive_chunk_size_rejected(chunk_size):
    q = torch.rand(1, 2, 7, 5)
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_causal_linear_attn(q, q, q, chunk_size=chunk_size)


def test_incompatible_initial_state_rejected():
    q = torch.rand(1, 2, 7, 5)
    with pytest.raises(ValueError, match="initial state shapes"):
        chunked_causal_linear_attn(
            q, q, q, initial_state=(torch.zeros(1, 2, 4), torch.zeros(1, 2, 5, 5))
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_autocast_preserves_chunk_accumulation(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(54)
    q, k, v = [torch.rand(2, 3, 17, 7, device=device) for _ in range(3)]
    expected, ref_state = chunked_causal_linear_attn(
        q, k, v, chunk_size=4, output_final_state=True
    )
    with torch.autocast(device, dtype=torch.bfloat16):
        out, state = chunked_causal_linear_attn(
            q, k, v, chunk_size=4, output_final_state=True
        )
    for a, b in zip((out, *state), (expected, *ref_state)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_recurrence_independent_input_strides():
    from foreblocks.kernels.attention.linear import (
        can_use_fused_recurrent_linear_attn,
        fused_recurrent_causal_linear_attn,
    )

    q = torch.rand(2, 5, 3, 7, device="cuda").transpose(1, 2)
    k = torch.rand(1, 3, 5, 14, device="cuda")[..., ::2].expand_as(q)
    v = torch.randn(2, 3, 9, 5, device="cuda").transpose(2, 3)
    if not can_use_fused_recurrent_linear_attn(q, k, v):
        pytest.skip("requires Triton linear attention")
    initial = (q.new_zeros(2, 3, 7), q.new_zeros(2, 3, 7, 9))
    expected, ref_state = recurrent(q, k, v, initial)
    out, state = fused_recurrent_causal_linear_attn(q, k, v, output_final_state=True)
    for a, b in zip((out, *state), (expected, *ref_state)):
        torch.testing.assert_close(a, b)
