import json

import pytest

from prepare_solar_single_run_protocol import rank_validation_results


def write_result(path, seed, loss, mae):
    path.write_text(json.dumps({
        "completed": True,
        "metrics": {
            "source": "solar", "horizon": 10, "ons_id": "CJU_PI5FGID",
            "condition": "raw", "seed": seed,
            "final_validation_loss": loss, "mae": mae,
        },
    }))


def test_external_error_does_not_rank_seed(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_result(a, 11, 0.025, 9999)
    write_result(b, 23, 0.044, 1)
    assert rank_validation_results([b, a])[0]["seed"] == 11
    write_result(a, 11, 0.025, 1)
    write_result(b, 23, 0.044, 9999)
    assert rank_validation_results([b, a])[0]["seed"] == 11


def test_tie_break_is_seed_not_input_order(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    write_result(a, 11, 0.025, 9999)
    write_result(b, 23, 0.025, 1)
    assert rank_validation_results([b, a])[0]["seed"] == 11


def test_nonfinite_validation_is_rejected(tmp_path):
    path = tmp_path / "a.json"
    write_result(path, 11, float("nan"), 1)
    with pytest.raises(ValueError, match="invalid validation loss"):
        rank_validation_results([path])
