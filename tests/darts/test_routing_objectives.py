import pytest
import torch
from torch import nn

from darts.architecture.darts.cell_selection import _edge_selection_weights
from darts.architecture.darts.mixed_op import MixedOp
from darts.training.edge_regularization import _extract_edge_probs
from darts.training.regularization import ArchitectureRegularizer, RegularizationType


@pytest.mark.parametrize("hierarchical", [False, True])
def test_efficiency_step_moves_probability_to_lower_cost_op(hierarchical):
    edge = MixedOp(4, 4, 8, ["Identity", "TimeConv"], use_hierarchical=hierarchical)
    index = edge.available_ops.index("Identity")
    before = edge.get_alphas()[index]
    regularizer = ArchitectureRegularizer([RegularizationType.EFFICIENCY])
    loss = regularizer.compute_regularization(edge, list(edge.parameters()))["total"]
    loss.backward()
    assert all(p.grad is None for p in edge.ops.parameters())
    torch.optim.SGD(edge.parameters(), lr=0.1).step()
    assert edge.get_alphas()[index] > before


def test_diversity_backpropagates_to_both_edges():
    edges = nn.ModuleList(
        MixedOp(4, 4, 8, ["Identity", "TimeConv"], use_hierarchical=False)
        for _ in range(2)
    )
    with torch.no_grad():
        edges[0]._alphas.copy_(torch.tensor([0.0, 1.0]))
        edges[1]._alphas.copy_(torch.tensor([1.0, 0.0]))
    loss = ArchitectureRegularizer(
        [RegularizationType.DIVERSITY]
    ).compute_regularization(edges, list(edges.parameters()))["total"]
    loss.backward()
    assert all(edge._alphas.grad.abs().sum() > 0 for edge in edges)


def test_singleton_entropy_is_finite_and_has_zero_gradient():
    alpha = nn.Parameter(torch.tensor([-3.0], dtype=torch.float16))
    model = nn.ParameterList([alpha])
    loss = ArchitectureRegularizer([RegularizationType.ENTROPY]).compute_regularization(
        model, [alpha]
    )["total"]
    loss.backward()
    assert loss.item() == 0
    assert alpha.grad.item() == 0


def test_flat_gdas_matches_eval_pruning_and_finalization():
    torch.manual_seed(17)
    edge = MixedOp(
        4,
        4,
        8,
        ["Identity", "TimeConv"],
        use_hierarchical=False,
        temperature=0.5,
        competition_power=1.5,
    )
    with torch.no_grad():
        edge._alphas.copy_(torch.tensor([0.0, 0.7]))
        edge.eval()
        expected = torch.stack([weight for _, weight in edge._get_weights()])
        torch.testing.assert_close(expected, (edge._alphas * 3).softmax(0))
        torch.testing.assert_close(edge.get_alphas(), expected)
        torch.testing.assert_close(_edge_selection_weights(edge), expected)
        edge.train()
        torch.testing.assert_close(_extract_edge_probs(edge), expected)
        draws = torch.stack(
            [edge.sample_gdas_probabilities().argmax() for _ in range(2000)]
        )
        torch.testing.assert_close(
            draws.float().mean(), expected[1], rtol=0, atol=0.035
        )
