import copy

import pytest
import torch

from darts.architecture.common.norms import RMSNorm
from darts.architecture.darts.darts_cell import DARTSCell
from darts.architecture.darts.mixed_op import MixedOp


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
def test_sampled_rmsnorm_large_values_and_gradients(device, scale_dtype):
    torch.manual_seed(17)
    norm = RMSNorm(64).to(device=device, dtype=scale_dtype)
    channels = torch.arange(0, 64, 2, device=device)
    x = torch.linspace(-450, 450, 32, device=device, dtype=torch.float16)
    x = x.repeat(8, 32, 1).requires_grad_()
    actual = norm.forward_channels(x, channels)
    reference_x = x.detach().float().requires_grad_()
    reference_w = norm.scale.detach().float().requires_grad_()
    expected = reference_x * torch.rsqrt(
        reference_x.square().mean(-1, keepdim=True) + norm.eps
    )
    expected = expected * reference_w[channels]
    grad = torch.randn_like(x) / 32
    actual_grads = torch.autograd.grad(actual, (x, norm.scale), grad)
    expected_grads = torch.autograd.grad(
        expected, (reference_x, reference_w), grad.float()
    )
    assert actual.dtype == scale_dtype
    torch.testing.assert_close(actual.float(), expected, atol=0.001, rtol=0.001)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad.float(), expected_grad, atol=0.002, rtol=0.004
        )


def test_tracking_interval_counts_usages_and_only_observed_gradients():
    edge = MixedOp(4, 4, 3, ["Identity", "ResidualMLP"])
    edge.importance_tracking_interval = 3
    for index in [0, 1, 0, 1, 0, 0]:
        x = torch.ones(2, requires_grad=True)
        edge._track_contribution(index, x).sum().backward()
    assert edge.usage_counter.tolist() == [4, 2]
    assert edge.importance_observations.tolist() == [2, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("checkpoint", [False, True])
def test_batched_cell_routes_preserve_outputs_and_gradients(monkeypatch, checkpoint):
    cell = DARTSCell(
        8, 8, 6, selected_ops=["Identity", "ResidualMLP"], use_checkpoint=checkpoint
    ).cuda()
    reference = copy.deepcopy(cell)
    # Freeze sampling noise to compare the exact same discrete choices.
    monkeypatch.setattr(
        torch.nn.functional,
        "gumbel_softmax",
        lambda logits, **kw: (logits / kw["tau"]).softmax(0),
    )
    monkeypatch.setattr(reference, "_sample_cell_routes", lambda: {})
    x = torch.randn(2, 6, 8, device="cuda")
    results = []
    for model in (reference, cell):
        torch.manual_seed(42)
        out = model(x)
        out.square().mean().backward()
        results.append(
            (
                out,
                {n: p.grad for n, p in model.named_parameters() if p.grad is not None},
            )
        )
    torch.testing.assert_close(results[0], results[1])
