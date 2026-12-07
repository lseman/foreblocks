from __future__ import annotations

from pathlib import Path

import pytest

from verify_reviewer_determinism import run_directory


def test_run_directory_selects_named_run_from_matrix(tmp_path: Path) -> None:
    selected = tmp_path / "runs" / "hydro_r5_h5_raw_s11"
    selected.mkdir(parents=True)
    (selected / "result.json").write_text("{}", encoding="utf-8")
    other = tmp_path / "runs" / "solar_r5_h5_raw_s11"
    other.mkdir(parents=True)
    (other / "result.json").write_text("{}", encoding="utf-8")

    assert run_directory(tmp_path, "hydro_r5_h5_raw_s11") == selected
    with pytest.raises(ValueError, match="missing completed run"):
        run_directory(tmp_path, "hydro_r5_h10_raw_s11")
