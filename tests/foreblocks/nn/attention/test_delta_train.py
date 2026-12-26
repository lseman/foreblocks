"""Checkpointed training scans against an independent differentiable recurrence."""

import pytest
import torch
import torch.nn.functional as F

from foreblocks.kernels.attention.delta_train import HAS_TRITON, train_delta

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or not torch.cuda.is_available(), reason="requires Triton CUDA"
)


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("d,vw,t", [(16, 32, 72), (32, 64, 64), (64, 96, 128)])
def test_scan_outputs_state_and_all_gradients(separate, d, vw, t):
    torch.manual_seed(101)

    def rand(width):
        return torch.rand(3, width, t, device="cuda").transpose(1, 2)

    q, k = (F.normalize(rand(d), dim=-1) for _ in range(2))
    v, a, b = rand(vw), rand(1 if separate else d), rand(1)
    s = torch.randn(3, vw, d, device="cuda").transpose(1, 2)
    a[:, 7:9] = 0
    a[0] = 1
    b[0] = 0
    inputs = [q, k, v, a, b, s]
    if separate:
        inputs.append(k * (0.5 + rand(d)))
    inputs = [x.requires_grad_() for x in inputs]
    out, final = train_delta(*inputs)
    refs = [x.detach().double().requires_grad_() for x in inputs]
    q, k, v, a, b, state = refs[:6]
    w = refs[6] if separate else k
    outputs = []
    for step in range(t):
        state = state * a[:, step, :, None]
        error = v[:, step] - (k[:, step, :, None] * state).sum(1)
        state = state + w[:, step, :, None] * (b[:, step] * error)[:, None, :]
        outputs.append((q[:, step, :, None] * state).sum(1))
    ref = torch.stack(outputs, 1)
    weights = [torch.randn_like(x) for x in (out, final)]
    grads = torch.autograd.grad((out, final), inputs, weights)
    expected = torch.autograd.grad((ref, state), refs, weights)
    for actual, target in zip((out, final, *grads), (ref, state, *expected)):
        torch.testing.assert_close(actual, target.float(), atol=5e-5, rtol=1e-4)


@pytest.mark.parametrize("name", ["kimi", "pgdn"])
@pytest.mark.parametrize("amp", [False, True])
def test_training_layer_padding_state_and_parameters(name, amp, monkeypatch):
    from foreblocks.nn.attention.algorithms.linear import (
        ModernLinearAttention,
        kimi,
        pgdn,
    )

    monkeypatch.setenv("FOREBLOCKS_DISABLE_FLA_KDA", "1")
    torch.manual_seed(155)
    calls = []

    def observe(*args):
        result = train_delta(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(kimi if name == "kimi" else pgdn, "train_delta", observe)
    opts = dict(backend=name, dropout=0, pos_encoding_type="rope")
    model = ModernLinearAttention(128, 4, **opts).cuda()
    ref = ModernLinearAttention(128, 4, use_triton=False, **opts).cuda()
    ref.load_state_dict(model.state_dict())
    data = torch.randn(2, 136, 128, device="cuda")
    mask = torch.rand(2, 136, device="cuda") < 0.15
    mask[0, 72:] = True
    data[mask] = float("nan")
    weight = torch.randn_like(data)

    def run(m):
        x = data.clone().requires_grad_()
        state = {}
        outputs = []
        with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            for z, pad in zip(x.split([72, 64], 1), mask.split([72, 64], 1)):
                out, _, state = m(
                    z, z, z, is_causal=True, layer_state=state, key_padding_mask=pad
                )
                outputs.append(out)
        y = torch.cat(outputs, 1).float()
        y.backward(weight)
        return y, x.grad, {n: p.grad for n, p in m.named_parameters()}

    actual, expected = run(model), run(ref)
    assert calls == [True, True]
    tol = 0.03 if amp else 2e-4
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def test_unsupported_shapes_and_precision_defer_to_chunk_solver():
    def launch(length, width, dtype):
        x = torch.zeros(2, length, width, dtype=dtype, device="cuda")
        state = x.new_zeros(2, width, width)
        return train_delta(x, x, x, x, x[..., :1], state)

    assert launch(65, 32, torch.float32) is None
    assert launch(64, 24, torch.float32) is None
    assert launch(64, 32, torch.float64) is None
    with torch.no_grad():
        assert launch(64, 32, torch.float32) is None
