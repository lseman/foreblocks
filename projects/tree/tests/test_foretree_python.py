import numpy as np
import pytest

ft = pytest.importorskip("foretree")


@pytest.mark.parametrize("shape", [(4, 2), (8, 1), (2, 8)])
def test_raw_shape_must_match_binned_training_data(shape):
    tree = ft.UnifiedTree()
    tree.set_raw_matrix(np.zeros(shape))
    with pytest.raises(ValueError, match="Xraw shape must match Xb"):
        tree.fit_binned(np.zeros((8, 2), dtype=np.uint16), np.zeros(8), np.ones(8))
