"""Masked short convolutions skip padding in values, history, and gradients."""

import pytest
import torch
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.base import streaming_causal_conv1d


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kernel", [1, 4, 12])
@pytest.mark.parametrize("activation", [None, "silu"])
def test_batched_compaction_matches_removed_tokens(device, kernel, activation):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(71)
    conv = torch.nn.Conv1d(7, 7, kernel, groups=7).to(
        device=device, dtype=torch.float64
    )
    x = torch.randn(3, 9, 7, device=device, dtype=torch.float64, requires_grad=True)
    history = torch.randn(
        3, 7, kernel - 1, device=device, dtype=torch.float64, requires_grad=True
    )
    mask = torch.zeros(3, 9, device=device, dtype=torch.bool)
    mask[0, [0, 2, 5, 8]] = True
    mask[1] = True
    saved_history = history.detach().clone()
    cache = {"history": history}
    actual = streaming_causal_conv1d(
        x, conv, cache, padding_mask=mask, activation=activation
    )
    actual_state = cache["history"]
    refs = [
        t.detach().clone().requires_grad_()
        for t in (x, history, conv.weight, conv.bias)
    ]
    ref_x, ref_history, weight, bias = refs
    outputs, states = [], []
    for b in range(3):
        indices = (~mask[b]).nonzero().flatten()
        packed = ref_x[b : b + 1].index_select(1, indices).transpose(1, 2)
        joined = torch.cat((ref_history[b : b + 1], packed), dim=-1)
        row = ref_x[b : b + 1] * 0 + weight.sum() * 0 + bias.sum() * 0
        if indices.numel():
            valid = F.conv1d(joined, weight, bias, groups=7).transpose(1, 2)
            if activation == "silu":
                valid = F.silu(valid)
            row = row.index_copy(1, indices, valid)
        outputs.append(row)
        states.append(joined[..., -(kernel - 1) :] if kernel > 1 else joined[..., :0])
    expected, expected_state = torch.cat(outputs), torch.cat(states)
    grad_outputs = [torch.randn_like(t) for t in (actual, actual_state)]
    actual_grads = torch.autograd.grad(
        (actual, actual_state), (x, history, conv.weight, conv.bias), grad_outputs
    )
    expected_grads = torch.autograd.grad((expected, expected_state), refs, grad_outputs)
    for a, b in zip(
        (actual, actual_state, *actual_grads),
        (expected, expected_state, *expected_grads),
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(history, saved_history, atol=0, rtol=0)
    torch.testing.assert_close(actual_state[1], history[1], atol=0, rtol=0)
    assert actual[1].count_nonzero() == 0
    assert actual_grads[0][mask].count_nonzero() == 0
