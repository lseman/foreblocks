"""Dense transformer FFNs preserve outputs, gradients, dropout and checkpoints."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from foreblocks.nn.moe.feedforward import _StandardFeedForwardBlock

pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(7, 16), (2, 7, 16), (2, 3, 7, 16)])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_dense_swiglu_outputs_and_all_gradients(dtype, shape, dropout):
    torch.manual_seed(29)
    model = _StandardFeedForwardBlock(16, 32, dropout=dropout).cuda().to(dtype)
    reference = deepcopy(model)
    reference.use_triton = False
    # Noncontiguous model-space inputs exercise arbitrary leading dimensions.
    x = torch.randn(*shape[:-1], 32, device="cuda", dtype=dtype)[
        ..., ::2
    ].requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    torch.manual_seed(30)
    with patch.object(
        model, "_forward_swiglu_grouped", side_effect=AssertionError("repacked weights")
    ) as grouped:
        actual = model(x)
        grouped.assert_not_called()
    torch.manual_seed(30)
    expected = reference(ref_x)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    tol = 0.04 if dtype == torch.bfloat16 else 0.004 if dtype == torch.float16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    torch.testing.assert_close(x.grad, ref_x.grad, atol=tol, rtol=tol)
    for a, b in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=tol, rtol=tol)
    assert model.state_dict().keys() == reference.state_dict().keys()


@pytest.mark.parametrize(
    "option", ["triton_use_fp16_acc", "triton_use_shared_b", "autocast"]
)
def test_specialized_settings_retain_grouped_path(option):
    model = _StandardFeedForwardBlock(16, 32).cuda()
    if option != "autocast":
        setattr(model, option, True)
    x = torch.randn(2, 7, 16, device="cuda")
    with (
        torch.autocast("cuda", enabled=option == "autocast"),
        patch.object(model, "_forward_swiglu_grouped", return_value=x) as grouped,
    ):
        assert model._forward_swiglu_triton(x) is x
        grouped.assert_called_once_with(x)


def test_dense_swiglu_eval_disables_dropout():
    model = _StandardFeedForwardBlock(16, 32, dropout=0.8).cuda().eval()
    reference = deepcopy(model)
    reference.use_triton = False
    x = torch.randn(2, 7, 16, device="cuda")
    torch.testing.assert_close(model(x), reference(x), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_transformer_outputs_and_parameter_gradients(dtype):
    from foreblocks.nn.transformer import TransformerEncoder

    torch.manual_seed(31)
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
    for module in reference.modules():
        if isinstance(module, _StandardFeedForwardBlock):
            module.use_triton = False
    x = torch.randn(2, 11, 3, device="cuda", dtype=dtype)
    target = torch.randn(2, 11, 32, device="cuda")
    actual = model(x).last_hidden_state
    expected = reference(x).last_hidden_state
    (actual.float() - target).square().mean().backward()
    (expected.float() - target).square().mean().backward()
    tol = 0.03 if dtype == torch.bfloat16 else 0.003 if dtype == torch.float16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    for (name, a), (_, b) in zip(
        model.named_parameters(), reference.named_parameters()
    ):
        if a.grad is None or b.grad is None:
            assert a.grad is None and b.grad is None, name
        else:
            torch.testing.assert_close(
                a.grad, b.grad, atol=tol / 10, rtol=tol, msg=name
            )
    restored = TransformerEncoder(model.config).cuda().to(dtype)
    restored.load_state_dict(reference.state_dict(), strict=True)
    torch.testing.assert_close(restored(x).last_hidden_state, actual)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_swiglu_long_packed_sequence_and_second_derivative():
    from foreblocks.kernels.activations.swiglu import swiglu_gate

    a, b = [
        torch.randn(1, 65537, 3, device="cuda", requires_grad=True) for _ in range(2)
    ]
    y = swiglu_gate(a, b)
    ref = torch.nn.functional.silu(a) * b
    torch.testing.assert_close(y, ref)
    first = torch.autograd.grad(y.sum(), (a, b))
    expected = torch.autograd.grad(ref.sum(), (a, b), create_graph=True)
    for actual, other in zip(first, expected):
        torch.testing.assert_close(actual, other)
    da, db = torch.autograd.grad(swiglu_gate(a, b).sum(), (a, b), create_graph=True)
    for actual, other in zip(
        torch.autograd.grad((da + db).sum(), (a, b)),
        torch.autograd.grad(sum(expected).sum(), (a, b)),
    ):
        torch.testing.assert_close(actual, other)
