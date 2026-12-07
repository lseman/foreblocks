from __future__ import annotations

from pathlib import Path

from assemble_untouched_confirmation_assets import verify_precommit


def test_untouched_asset_precommit_hash_and_scope() -> None:
    payload = verify_precommit(
        Path("estudo_rebeca/reviewer_untouched_confirmation/asset_precommit.json")
    )

    assert payload["asset_ranks"] == [1, 3]
    assert [item["ons_id"] for item in payload["assets"]["hydro"]] == [
        "PRIT60",
        "PATU",
    ]
    assert [item["ons_id"] for item in payload["assets"]["solar"]] == [
        "CJU_MGARN",
        "CJU_BAFFUT",
    ]
