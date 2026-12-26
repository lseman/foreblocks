from __future__ import annotations

import numpy as np

from select_causal_anchor_gate import causal_gate


def synthetic_panel(n_origins: int = 100, horizon: int = 5):
    origins = np.arange(50, 50 + n_origins)
    target_indices = origins[:, None] + np.arange(horizon)[None, :]
    actual = np.sin(target_indices / 9.0)
    anchor = actual + 0.4
    dtarts = actual + 0.1
    return actual, dtarts, anchor, origins, target_indices


def test_gate_is_invariant_to_future_target_changes() -> None:
    actual, dtarts, anchor, origins, target_indices = synthetic_panel()
    base_prediction, base_weights = causal_gate(
        actual,
        dtarts,
        anchor,
        origins,
        target_indices,
        window=72,
        cap=0.2,
    )
    changed = actual.copy()
    changed[60:] += 10_000.0
    changed_prediction, changed_weights = causal_gate(
        changed,
        dtarts,
        anchor,
        origins,
        target_indices,
        window=72,
        cap=0.2,
    )

    np.testing.assert_array_equal(changed_weights[:65], base_weights[:65])
    np.testing.assert_array_equal(changed_prediction[:65], base_prediction[:65])


def test_gate_uses_frozen_cap_before_minimum_feedback() -> None:
    actual, dtarts, anchor, origins, target_indices = synthetic_panel()
    _, weights = causal_gate(
        actual,
        dtarts,
        anchor,
        origins,
        target_indices,
        window=72,
        cap=0.2,
        minimum_feedback=24,
    )

    # At row 28, only the first 24 H=5 forecasts have complete targets.
    np.testing.assert_array_equal(weights[:28], np.full(28, 0.2))
