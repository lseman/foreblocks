import pytest
import torch
from torch import nn

from darts.architecture.darts.mixed_op import MixedOp


def test_single_path_preserves_output_and_weight_gradient(monkeypatch):
    edge = MixedOp(4, 4, 3, ["Identity", "ResidualMLP"], use_hierarchical=False,
                   adaptive_sampling=False)
    linear = nn.Linear(4, 4)
    edge.ops[0] = linear
    monkeypatch.setattr(torch.nn.functional, "gumbel_softmax",
                        lambda logits, **kwargs: logits.softmax(dim=0))
    with torch.no_grad():
        edge._alphas.copy_(torch.tensor([1., 0.]))
    x = torch.randn(2, 3, 4)
    actual, expected = edge(x), linear(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), linear.weight, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), linear.weight)[0])
    assert torch.autograd.grad(actual.sum(), edge._alphas)[0].abs().sum() > 0


@pytest.mark.parametrize("fair", [True, False])
def test_gdas_sample_frequencies_match_ranked_probabilities(fair):
    torch.manual_seed(13)
    edge = MixedOp(4, 4, 3, ["Identity", "ResidualMLP", "TimeConv"],
                   adaptive_sampling=True, use_fair_darts_hierarchical=fair)
    edge.ops = nn.ModuleList(nn.Identity() for _ in edge.available_ops)
    with torch.no_grad():
        edge.group_alphas.zero_()
        for logits in edge.op_alphas.values():
            logits.zero_()
        expected = edge.get_alphas()
        x = torch.ones(1, 3, 4)
        for _ in range(1600):
            edge(x)
        torch.testing.assert_close(edge.usage_counter / 1600, expected, atol=.04, rtol=0)


def test_fair_weight_paths_cover_each_operation_despite_collapsed_logits():
    from darts.training.training_loop import _fair_weight_paths

    edge = MixedOp(
        4, 4, 3, ["Identity", "ResidualMLP", "TimeConv"],
        use_hierarchical=False,
    )
    edge.ops = nn.ModuleList(nn.Linear(4, 4) for _ in edge.available_ops)
    with torch.no_grad():
        edge._alphas.copy_(torch.tensor([100.0, -100.0, -100.0]))
    x = torch.ones(1, 3, 4)

    # Leaving the context between weight batches must preserve a partial cycle.
    for draws in (2, 4):
        with _fair_weight_paths(edge, True):
            for _ in range(draws):
                edge(x).sum().backward()
    torch.testing.assert_close(edge.usage_counter, torch.full((3,), 2.0))
    assert all(op.weight.grad is not None for op in edge.ops)
    assert edge._alphas.grad is None

    edge(x).sum().backward()
    torch.testing.assert_close(edge.usage_counter, torch.tensor([3.0, 2.0, 2.0]))
    assert edge._alphas.grad is not None
