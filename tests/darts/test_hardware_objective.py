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


@pytest.mark.parametrize("source,extra_bytes", [("input", 0), ("buffer", 0), ("clone", 128)])
def test_cpu_memory_cost_counts_unique_backing_storage(source, extra_bytes):
    class Slice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("base", torch.zeros(1, 8, 4))
            self.register_buffer("alias", self.base[:, 2:])

        def forward(self, x):
            if source == "input":
                return x[:, 2:]
            if source == "buffer":
                return self.alias
            return x.clone()[:, 2:]

    edge = MixedOp(4, 4, 8, ["Identity"])
    cost = HardwareCostTable(repeats=1)._measure(edge, Slice(), torch.zeros(1, 8, 4))
    assert cost.memory_bytes == 128 + extra_bytes


def test_hardware_table_distinguishes_hidden_widths_under_same_candidate_name():
    edge = MixedOp(4, 4, 8, ["Identity"])
    table = HardwareCostTable(repeats=1)
    for hidden in (8, 16, 8):
        edge.ops[0] = torch.nn.Sequential(
            torch.nn.Linear(4, hidden, bias=False),
            torch.nn.Linear(hidden, 4, bias=False),
        )
        table.for_edge(edge)
    rows = [row for row in table.records() if row["operation"] == "Identity"]
    assert len(rows) == 2
    assert rows[1]["memory_bytes"] - rows[0]["memory_bytes"] == 2 * 4 * 8 * 4


def test_hardware_table_tracks_autocast_output_storage():
    edge = MixedOp(4, 4, 8, ["Identity"])
    edge.ops[0] = torch.nn.Linear(4, 4, bias=False)
    table = HardwareCostTable(repeats=1)
    table.for_edge(edge)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        table.for_edge(edge)
    table.for_edge(edge)
    rows = [row for row in table.records() if row["operation"] == "Identity"]
    assert [(row["autocast_dtype"], row["memory_bytes"]) for row in rows] == [
        (None, 64 + 128),
        ("torch.bfloat16", 64 + 64),
    ]


@pytest.mark.parametrize("amp", [False, True])
def test_search_profiles_candidates_in_training_precision(amp):
    from torch.utils.data import DataLoader, TensorDataset
    from darts.architecture.darts.time_series_darts import TimeSeriesDARTS
    from darts.config import DARTSTrainConfig
    from darts.training.optimizers import AlphaTracker
    from darts.training.training_loop import _train_darts_rungs

    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=2,
        num_cells=1, num_nodes=2, arch_mode="encoder_only", selected_ops=["Identity", "TimeConv"],
    )
    x = torch.randn(8, 12, 3)
    loader = DataLoader(TensorDataset(x, x[:, -2:]), batch_size=2)
    table = HardwareCostTable(repeats=1)
    config = DARTSTrainConfig(
        epochs=1, warmup_epochs=0, verbose=False, use_amp=amp,
        hardware_memory_weight=0.01, max_train_batches=1, max_val_batches=1,
    )
    list(_train_darts_rungs(model, loader, loader, config=config, device="cpu",
                           alpha_tracker=AlphaTracker(), hardware_table=table))
    expected = str(torch.get_autocast_dtype("cpu")) if amp else None
    assert {row["autocast_dtype"] for row in table.records()} == {expected}


def test_hardware_table_accounts_for_buffer_storage_layout():
    class BufferedIdentity(torch.nn.Module):
        def __init__(self, length, shared):
            super().__init__()
            self.register_buffer("first", torch.zeros(length)[:4])
            self.register_buffer("second", self.first.view(4) if shared else torch.zeros(4))

        def forward(self, x):
            return x

    table = HardwareCostTable(repeats=1)
    edge = MixedOp(4, 4, 8, ["Identity"])
    for length, shared in [(4, True), (16, True), (16, False), (4, True)]:
        edge.ops[0] = BufferedIdentity(length, shared)
        table.for_edge(edge)
    assert [r["memory_bytes"] for r in table.records() if r["operation"] == "Identity"] == [
        16, 64, 80
    ]
