#!/usr/bin/env python3
"""Assemble precommitted ONS assets without inspecting their forecast errors."""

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
        "--precommit",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_untouched_confirmation/asset_precommit.json"
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("estudo_rebeca/ons_confirmation_2025-12_2026-09/raw"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/reviewer_untouched_confirmation/data"),
    )
    return parser.parse_args()


def verify_precommit(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.pop("sha256")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    computed = hashlib.sha256(canonical).hexdigest()
    if computed != recorded:
        raise ValueError(f"asset precommit hash mismatch: {computed} != {recorded}")
    payload["sha256"] = recorded
    return payload


def historical_scan(source: str) -> pl.LazyFrame:
    if source == "hydro":
        path = Path("estudo_rebeca/restricao_termica_all.parquet")
        hydro_ids = (
            pl.scan_parquet(path)
            .filter(pl.col("nom_tipousina") == "HIDROELÉTRICA")
            .select(pl.col("id_ons").cast(pl.String).unique())
        )
        return normalized_scan(path).join(hydro_ids, on="id_ons", how="semi")
    return normalized_scan(Path("estudo_rebeca/restricao_fotovoltaica_all.parquet"))


def main() -> int:
    args = parse_args()
    precommit = verify_precommit(args.precommit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverage: dict[str, list[dict[str, Any]]] = {}
    combined_paths: dict[str, str] = {}

    for source in ("hydro", "solar"):
        historical = historical_scan(source)
        raw_paths = sorted(args.raw_dir.glob(f"{source}_*.parquet"))
        if not raw_paths:
            raise FileNotFoundError(f"no downloaded ONS files for {source}")
        future_all = pl.concat(
            [normalized_scan(path) for path in raw_paths], how="diagonal_relaxed"
        )
        future_assets: list[pl.LazyFrame] = []
        coverage[source] = []
        for asset in precommit["assets"][source]:
            ons_id = str(asset["ons_id"])
            expected_name = str(asset["name"])
            names = (
                historical.filter(pl.col("id_ons") == ons_id)
                .select("nom_usina")
                .unique()
                .collect()
            )
            if names.height != 1 or str(names.item()) != expected_name:
                raise ValueError(
                    f"development identity mismatch for {source}/{ons_id}: {names}"
                )
            future = future_all.filter(pl.col("id_ons") == ons_id).with_columns(
                pl.lit(expected_name).alias("nom_usina")
            )
            future_assets.append(future)
            observed = (
                future.select(
                    pl.len().alias("rows"),
                    pl.col("din_instante").min().alias("start"),
                    pl.col("din_instante").max().alias("end"),
                )
                .collect()
                .row(0, named=True)
            )
            coverage[source].append(
                {
                    "rank": int(asset["rank"]),
                    "ons_id": ons_id,
                    "asset": expected_name,
                    "future_rows": int(observed["rows"]),
                    "future_start": str(observed["start"]),
                    "future_end": str(observed["end"]),
                }
            )

        combined = pl.concat(
            [historical, *future_assets], how="diagonal_relaxed"
        ).collect()
        if source == "hydro":
            combined = combined.with_columns(
                pl.lit("HIDROELÉTRICA").alias("nom_tipousina")
            )
        destination = args.output_dir / f"{source}_combined.parquet"
        combined.write_parquet(destination, compression="zstd")
        combined_paths[source] = str(destination)

    manifest = {
        "asset_precommit": str(args.precommit),
        "asset_precommit_sha256": precommit["sha256"],
        "raw_resource_provenance": str(args.raw_dir.parent / "provenance.json"),
        "combined_paths": combined_paths,
        "combined_sha256": {
            source: sha256(Path(path)) for source, path in combined_paths.items()
        },
        "coverage": coverage,
        "targets_scored_during_assembly": False,
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
