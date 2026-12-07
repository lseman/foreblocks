import pytest
import torch
from torch import nn

from darts.architecture.darts.time_series_darts import SearchableNorm


class _NaNBranch(nn.Module):
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.full_like(value, float("nan"))


def test_fixed_identity_does_not_evaluate_inactive_normalization_branches() -> None:
    norm = SearchableNorm(num_features=1)
    norm.inst_norm = _NaNBranch()
    norm.rms_norm = _NaNBranch()
    values = torch.tensor([[[1.0], [2.0], [3.0]]])

    output = norm(values, torch.zeros(4), selected_norm="identity")

    torch.testing.assert_close(output, values)
    assert torch.isfinite(output).all()


def test_fixed_normalization_rejects_unknown_name() -> None:
    norm = SearchableNorm(num_features=1)
    with pytest.raises(ValueError, match="unsupported selected normalization"):
        norm(torch.ones(1, 3, 1), torch.zeros(4), selected_norm="unknown")
