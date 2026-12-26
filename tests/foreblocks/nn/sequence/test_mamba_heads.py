import pytest
import torch

from foreblocks.nn.sequence.mamba import Mamba2Block, Mamba3Block


@pytest.mark.parametrize("block", [Mamba2Block, Mamba3Block])
@pytest.mark.parametrize("field", ["num_heads", "head_dim", "n_groups", "d_inner"])
def test_invalid_head_dimensions(block, field):
    with pytest.raises(ValueError, match=field):
        block(64, **{field: 0})


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_mamba2_step_matches_scan(groups):
    torch.manual_seed(17)
    model = Mamba2Block(
        16, head_dim=8, n_groups=groups, d_state=8, use_triton_ssd=False
    ).eval()
    x = torch.randn(3, 5, 16)
    state = model.make_state(batch=3)
    decoded = torch.stack([model.step(token, state) for token in x.unbind(1)], dim=1)
    torch.testing.assert_close(decoded, model(x))


def test_mamba2_step_accepts_singleton_time_axis():
    model = Mamba2Block(16, num_heads=1, d_state=8).eval()
    x = torch.randn(3, 1, 16)
    decoded = model.step(x, model.make_state(batch=3))
    torch.testing.assert_close(decoded, model(x)[:, 0])
    with pytest.raises(ValueError, match="step expects"):
        model.step(x.expand(-1, 2, -1), model.make_state(batch=3))
