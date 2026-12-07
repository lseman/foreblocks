import pytest
import torch
import torch.nn.functional as F

from darts.architecture.common.interpolation import (
    deterministic_linear_interpolate_1d,
)


@pytest.mark.parametrize("input_size,output_size", [(3, 7), (7, 3), (4, 1)])
def test_deterministic_interpolation_matches_pytorch_forward(
    input_size: int, output_size: int
) -> None:
    values = torch.randn(2, 3, input_size, dtype=torch.float64)

    expected = F.interpolate(
        values, size=output_size, mode="linear", align_corners=False
    )
    actual = deterministic_linear_interpolate_1d(values, output_size)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_deterministic_interpolation_validates_shape_and_size() -> None:
    with pytest.raises(ValueError, match="at least one dimension"):
        deterministic_linear_interpolate_1d(torch.tensor(1.0), 2)
    with pytest.raises(ValueError, match="positive"):
        deterministic_linear_interpolate_1d(torch.ones(2), 0)
    with pytest.raises(ValueError, match="must not be empty"):
        deterministic_linear_interpolate_1d(torch.empty(2, 0), 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_deterministic_interpolation_cuda_backward_is_allowed() -> None:
    values = torch.randn(2, 3, 7, device="cuda", requires_grad=True)
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        deterministic_linear_interpolate_1d(values, 11).square().mean().backward()
    finally:
        torch.use_deterministic_algorithms(previous)

    assert values.grad is not None
    assert torch.isfinite(values.grad).all()
