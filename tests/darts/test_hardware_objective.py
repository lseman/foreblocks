import pytest
import torch

from darts.architecture.darts.mixed_op import MixedOp
from darts.training.hardware import HardwareCostTable, HardwareObjective


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
def test_hardware_lookup_reuses_measurements_and_preserves_modes(device):
    edge = MixedOp(4, 4, 8, ["Identity", "ResidualMLP"]).to(device)
    edge.train()
    edge.ops[0].eval()
    modes = [module.training for module in edge.modules()]
    table = HardwareCostTable(batch_size=2, repeats=2)
    costs = table.for_edge(edge)
    assert len(table.entries) == 2
    torch.testing.assert_close(table.for_edge(edge), costs)
    assert [module.training for module in edge.modules()] == modes
    assert (costs[:, 0] > 0).all()
    assert costs[edge.available_ops.index("ResidualMLP"), 1] > 0
    if device == "cuda":
        assert table.cuda_peak_memory_bytes > 0

    penalty = HardwareObjective(((edge, costs),), 1.0, 1.0).penalty(costs)
    penalty.backward()
    assert edge.group_alphas.grad is not None


def test_hardware_objective_encourages_lower_combined_cost():
    edge = MixedOp(4, 4, 8, ["Identity", "ResidualMLP"], use_hierarchical=False)
    with torch.no_grad():
        edge._alphas.zero_()
    costs = torch.tensor([[1.0, 2.0], [4.0, 1.0]])
    objective = HardwareObjective(((edge, costs),), latency_weight=0.5, memory_weight=1.0)

    penalty = objective.penalty(costs)
    torch.testing.assert_close(penalty, torch.tensor(2.75))
    penalty.backward()
    assert edge._alphas.grad[0] < 0 < edge._alphas.grad[1]
    assert all(parameter.grad is None for parameter in edge.ops.parameters())
