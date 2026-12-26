import pytest
import torch

from foreblocks.nn.sequence.mamba.mamba3 import Mamba3Block


@pytest.mark.parametrize("groups", [1, 2])
def test_explicit_heads_match_incremental_decoding(groups):
    torch.manual_seed(17)
    model = Mamba3Block(16, num_heads=2, n_groups=groups).eval()
    x = torch.randn(3, 5, 16)
    state = model.make_state(batch=3)
    decoded = torch.cat([model.step(token, state) for token in x.unbind(1)], dim=1)
    torch.testing.assert_close(decoded, model(x))


def test_groups_must_divide_head_count():
    with pytest.raises(ValueError, match="n_groups"):
        Mamba3Block(16, num_heads=4, n_groups=3)
