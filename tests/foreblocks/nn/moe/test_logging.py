"""MoE log collection with and without optional plotting dependencies."""

import subprocess
import sys

import pytest
import torch

from foreblocks.nn.moe import layer as moe
from foreblocks.nn.moe.logging import MoELogger


def test_logging_without_plotting():
    code = """
import sys
sys.modules["matplotlib"] = None
from foreblocks.nn.moe.logging import MoELogger, ReportInputs, build_moe_report
from foreblocks.nn.moe.layer import MoEFeedForwardDMoE
assert "matplotlib.pyplot" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_logger_counts_active_assignments_and_roundtrips(tmp_path):
    logger = MoELogger()
    logger.log_router(
        3,
        torch.zeros(2, 3, dtype=torch.bfloat16),
        torch.tensor([[0, 2], [1, 0]]),
        per_token_k=torch.tensor([1, 2]),
    )
    path = tmp_path / "router.json"
    logger.to_json(path)
    data = MoELogger.from_json(path).state_dict()
    assert data["expert_util"][0] == pytest.approx([2 / 3, 1 / 3, 0])
    assert data["router_entropy"] == pytest.approx([torch.tensor(3.0).log().item()])


def test_padded_layer_logs_one_record_per_call(monkeypatch):
    monkeypatch.setattr(moe, "optimized_topk_routing", moe.eager_topk_routing)
    logger = MoELogger()
    layer = moe.MoEFeedForwardDMoE(
        8,
        16,
        num_experts=4,
        compile_router=False,
        use_grouped_kernel=False,
        moe_logger=logger,
    )
    x = torch.randn(2, 3, 8)
    layer(x)
    layer(x, padding_mask=torch.ones(2, 3, dtype=torch.bool))
    data = logger.state_dict()
    assert len(data["step"]) == len(data["router_entropy"]) == 2
    assert data["router_entropy"][-1] == 0
    assert data["expert_util"][-1] == [0.0] * 4
