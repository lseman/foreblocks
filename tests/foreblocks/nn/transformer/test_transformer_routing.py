import pytest
import torch

from foreblocks.nn.transformer.runtime.routing import (
    gather_query_mask,
    gather_square_mask,
)


@pytest.mark.parametrize("shape", [(5, 5), (2, 5, 5), (1, 3, 5, 5), (2, 3, 5, 5)])
@pytest.mark.parametrize("capacity", [0, 3])
def test_routed_masks_preserve_heads_and_token_order(shape, capacity):
    mask = torch.arange(torch.Size(shape).numel()).reshape(shape)
    indices = torch.tensor([[4, 1, 3], [2, 0, 1]])[:, :capacity]
    batches = torch.broadcast_to(
        mask, (2, *shape[1:]) if mask.ndim > 2 else (2, *shape)
    )
    rows = torch.stack([m.index_select(-2, i) for m, i in zip(batches, indices)])
    square = torch.stack([m.index_select(-1, i) for m, i in zip(rows, indices)])
    torch.testing.assert_close(gather_query_mask(mask, indices), rows)
    torch.testing.assert_close(gather_square_mask(mask, indices), square)
