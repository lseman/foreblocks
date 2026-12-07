#!/usr/bin/env python3
"""Assemble the frozen October Jirau confirmation series without scoring it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from fetch_ons_confirmation_data import normalized_scan, sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_focused_hydro_development/frozen_protocol.json"
        ),
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("estudo_rebeca/ons_confirmation_2025-12_2026-09/hydro_combined.parquet"),
    )
    parser.add_argument(
        "--october",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_focused_hydro_confirmation/raw/hydro_2026_10.parquet"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_focused_hydro_confirmation/data/hydro_jirau.parquet"
        ),
    )
    return parser.parse_args()


def verify_protocol(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.pop("sha256")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    computed = hashlib.sha256(canonical).hexdigest()
    if computed != recorded:
        raise ValueError(f"frozen protocol hash mismatch: {computed} != {recorded}")
    payload["sha256"] = recorded
    return payload


def main() -> int:
    args = parse_args()
    protocol = verify_protocol(args.protocol)
    ons_id = str(protocol["asset"]["ons_id"])
    asset_name = str(protocol["asset"]["name"])
    end = pl.lit(protocol["confirmation_period"]["end"]).str.to_datetime(strict=True)

    history = normalized_scan(args.history).filter(pl.col("id_ons") == ons_id)
    october = normalized_scan(args.october).filter(pl.col("id_ons") == ons_id)
    combined = (
        pl.concat([history, october], how="diagonal_relaxed")
        .filter(pl.col("din_instante") <= end)
        .with_columns(
            pl.lit(asset_name).alias("nom_usina"),
            pl.lit("HIDROELÉTRICA").alias("nom_tipousina"),
        )
        .unique(subset=["din_instante", "id_ons"], keep="last")
        .sort("din_instante")
        .collect()
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(args.output, compression="zstd")

    boundary = pl.datetime(2026, 10, 1)
    confirmation = combined.filter(pl.col("din_instante") >= boundary)
    manifest = {
        "frozen_protocol": str(args.protocol),
        "frozen_protocol_sha256": protocol["sha256"],
        "raw_october": str(args.october),
        "raw_october_sha256": sha256(args.october),
        "combined_path": str(args.output),
        "combined_sha256": sha256(args.output),
        "asset": {"name": asset_name, "ons_id": ons_id},
        "confirmation_rows": confirmation.height,
        "confirmation_start": str(confirmation["din_instante"].min()),
        "confirmation_end": str(confirmation["din_instante"].max()),
        "targets_scored_during_assembly": False,
    }
    manifest_path = args.output.parent / "provenance.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
