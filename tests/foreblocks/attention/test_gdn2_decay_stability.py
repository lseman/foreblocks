"""GDN2 chunked decay remains finite when cumulative prefixes underflow."""

import pytest
import torch
import torch.nn.functional as F

from foreblocks.nn.attention.algorithms.linear.gated_deltanet2 import (
    GatedDeltaNet2Backend,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("decay", [0.01, 0.95])
def test_strong_decay_outputs_state_and_all_gradients(device, dtype, scalar, decay):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(91)
    model = GatedDeltaNet2Backend(
        8, 2, d_key=3, d_val=5, chunk_size=64, use_short_conv=False
    ).to(device=device, dtype=dtype)
    shape = (2, 65)
    tensors = [
        torch.randn(2, 3, 5, device=device, dtype=dtype),
        F.normalize(torch.randn(*shape, 3, device=device, dtype=dtype), dim=-1),
        F.normalize(torch.randn(*shape, 3, device=device, dtype=dtype), dim=-1),
        torch.randn(*shape, 5, device=device, dtype=dtype),
        torch.rand(*shape, 3, 1, device=device, dtype=dtype),
        torch.rand(*shape, 5, 1, device=device, dtype=dtype),
        torch.full((*shape, 1 if scalar else 3, 1), decay, device=device, dtype=dtype),
    ]
    if not scalar:
        tensors[-1] = tensors[-1] * (0.6 + 0.4 * torch.rand_like(tensors[-1]))
    tensors = [x.requires_grad_() for x in tensors]
    refs = [x.detach().clone().requires_grad_() for x in tensors]
    saved = tensors[0].detach().clone()
    initial, q, k, v, b, w, alpha = tensors
    alpha = alpha.expand(-1, -1, 3, -1) if scalar else alpha
    actual = torch.zeros_like(v)
    state = model._chunk_parallel(initial, q, k, v, b, w, alpha, actual, 64)
    s, qr, kr, vr, br, wr, ar = refs
    ar = ar.expand(-1, -1, 3, -1) if scalar else ar
    outputs = []
    for t in range(65):
        decayed = s * ar[:, t]
        erase = br[:, t, :, 0] * kr[:, t]
        read = (erase[:, :, None] * decayed).sum(1)
        delta = wr[:, t, :, 0] * vr[:, t] - read
        s = decayed + kr[:, t, :, None] * delta[:, None, :]
        outputs.append((qr[:, t, :, None] * s).sum(1))
    expected = torch.stack(outputs, 1)
    grad_outputs = [torch.randn_like(x) for x in (actual, state)]
    grads = torch.autograd.grad((actual, state), tensors, grad_outputs)
    ref_grads = torch.autograd.grad((expected, s), refs, grad_outputs)
    tol = 4e-4 if dtype == torch.float32 else 1e-9
    for a, r in zip((actual, state, *grads), (expected, s, *ref_grads)):
        assert a.isfinite().all()
        torch.testing.assert_close(a, r, atol=tol, rtol=tol)
    torch.testing.assert_close(tensors[0], saved, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_strong_decay_public_module_with_padding_matches_sequential(device):
    import math
    from unittest.mock import patch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(92)
    kwargs = dict(
        d_model=8, n_heads=2, d_key=4, d_val=5, use_short_conv=False, dropout=0
    )
    model = GatedDeltaNet2Backend(**kwargs, chunk_size=64).to(device)
    reference = GatedDeltaNet2Backend(**kwargs, chunk_size=0).to(device)
    with torch.no_grad():
        model.A_log.fill_(math.log(-math.log(0.01) / math.log(2)))
        model.dt_bias.zero_()
        model.gk_proj.weight.zero_()
    reference.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 129, 8, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    initial = torch.randn(2, 2, 4, 5, device=device, requires_grad=True)
    ref_initial = initial.detach().clone().requires_grad_()
    padding = torch.zeros(2, 129, device=device, dtype=torch.bool)
    padding[0, ::5] = True
    padding[1] = True
    with patch(
        "foreblocks.nn.attention.algorithms.linear.gated_deltanet2.can_use_fla_gdn2_chunk",
        return_value=False,
    ):
        actual, state = model.forward_standalone(x, initial, key_padding_mask=padding)
        expected, ref_state = reference.forward_standalone(
            ref_x, ref_initial, key_padding_mask=padding
        )
    gradients = [torch.randn_like(t) for t in (actual, state)]
    actual_grads = torch.autograd.grad(
        (actual, state), [x, initial, *model.parameters()], gradients
    )
    ref_grads = torch.autograd.grad(
        (expected, ref_state), [ref_x, ref_initial, *reference.parameters()], gradients
    )
    for a, b in zip((actual, state, *actual_grads), (expected, ref_state, *ref_grads)):
        assert a.isfinite().all()
        torch.testing.assert_close(a, b, atol=4e-4, rtol=4e-4)
    torch.testing.assert_close(state[1], initial[1], atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["gdn", "gdn2"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_chunk_training_amp_preserves_large_fp32_state(backend, device):
    from foreblocks.nn.attention.algorithms.linear.gated_delta import (
        GatedDeltaNetBackend,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cls = GatedDeltaNetBackend if backend == "gdn" else GatedDeltaNet2Backend
    model = cls(16, 2, chunk_size=64, use_short_conv=False, dropout=0).to(device)
    x = torch.randn(2, 12, 16, device=device, requires_grad=True)
    state = torch.full((2, 2, 8, 8), 80000.0, device=device, requires_grad=True)
    with torch.autocast(device, dtype=torch.float16):
        out, final = model.forward_standalone(x, state=state)
    assert torch.isfinite(out).all() and torch.isfinite(final).all()
    (out.float().mean() + final.mean() * 1e-5).backward()
    for value in (x, state):
        assert value.grad is not None and torch.isfinite(value.grad).all()


def test_rope_odd_width_and_masked_cached_decode():
    from foreblocks.nn.attention.algorithms.linear.wrapper import ModernLinearAttention

    torch.manual_seed(32)
    module = ModernLinearAttention(
        12, 4, dropout=0, backend="gdn2", pos_encoding_type="rope"
    ).eval()
    x = torch.randn(2, 9, 12)
    mask = torch.tensor(
        [
            [True, False, True, False, False, False, True, False, False],
            [False, False, False, False, True, True, False, False, False],
        ]
    )
    state = {"other": 1}
    with torch.no_grad():
        full = module(x, x, x, key_padding_mask=mask)[0]
        for start, end in [(0, 4), (4, 9)]:
            part = x[:, start:end]
            actual = module(
                part, part, part, key_padding_mask=mask[:, start:end], layer_state=state
            )[0]
            torch.testing.assert_close(actual, full[:, start:end], atol=1e-5, rtol=1e-4)
        assert module.impl._rotary_emb.dim == 2
        torch.testing.assert_close(state["gdn2_position"], (~mask).sum(-1))
        module.reset_state(state)
        assert state == {"other": 1}


def test_standalone_and_preprojected_gdn2_share_position_offsets():
    torch.manual_seed(71)
    module = GatedDeltaNet2Backend(
        16, 2, pos_encoding_type="rope", use_short_conv=False, dropout=0
    ).eval()
    x = torch.randn(2, 9, 16)
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[0, 1] = True
    with torch.no_grad():
        full, full_memory = module.forward_standalone(x, key_padding_mask=mask)
        _, prefix = module.forward_standalone(x[:, :4], key_padding_mask=mask[:, :4])
        offsets = (~mask[:, :4]).sum(-1)
        tail = x[:, 4:]
        standalone, memory = module.forward_standalone(
            tail, prefix, position_offset=offsets
        )
        state = {"gdn2_state": prefix, "gdn2_position": offsets}
        projected, _, returned = module(
            tail,
            module.k_proj(tail),
            module.v_proj(tail),
            layer_state=state,
            skip_cross_attention=True,
        )
    assert returned is None
    torch.testing.assert_close(state["gdn2_position"], offsets + 5)
    for actual in (standalone, projected):
        torch.testing.assert_close(actual, full[:, 4:], atol=1e-5, rtol=1e-4)
    for actual in (memory, state["gdn2_state"]):
        torch.testing.assert_close(actual, full_memory, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("chunk_size", [0, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("backend", ["gdn2", "gdn", "legacy"])
def test_small_decay_survives_low_precision_streaming(
    chunk_size, dtype, device, monkeypatch, backend
):
    monkeypatch.setenv("FOREBLOCKS_DISABLE_FLA_GDN2", "1")
    from foreblocks.nn.attention.algorithms.linear.gated_delta import (
        GatedDeltaNetBackend,
    )

    monkeypatch.setenv("FOREBLOCKS_DISABLE_FLA_GATED_DELTA_RULE", "1")
    options = dict(chunk_size=chunk_size, use_short_conv=False, dropout=0)
    if backend == "gdn2":
        model = GatedDeltaNet2Backend(8, 2, **options)
    else:
        model = GatedDeltaNetBackend(8, 2, use_mamba_gate=backend == "gdn", **options)
    model.to(device=device, dtype=dtype)
    with torch.no_grad():
        if backend == "legacy":
            model.alpha_proj.weight.zero_()
            model.alpha_proj.bias.fill_(9)
        else:
            model.A_log.zero_()
            model.dt_bias.fill_(-9)
            model.gk_proj.weight.zero_()
            model.gk_proj.bias.zero_()
        x = torch.zeros(2, 96, 8, dtype=dtype, device=device)
        padding = torch.zeros(2, 96, dtype=torch.bool, device=device)
        padding[1, ::2] = True
        memory = torch.ones(2, 2, 4, 4, dtype=dtype, device=device)
        for part, mask in zip(x.split(24, 1), padding.split(24, 1)):
            y, memory = model.forward_standalone(part, memory, key_padding_mask=mask)
            assert y.dtype == dtype and memory.dtype == torch.float32
        expected = torch.exp(
            -F.softplus(torch.tensor(-9.0, device=device)) * (~padding).sum(1)[:, None]
        )
        torch.testing.assert_close(
            memory, expected[:, :, None, None].expand_as(memory), atol=5e-6, rtol=5e-6
        )
