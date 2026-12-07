#!/usr/bin/env python3
"""Fetch and assemble the frozen post-November 2025 ONS confirmation panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

import polars as pl


MONTHS = ("2025_12",) + tuple(f"2026_{month:02d}" for month in range(1, 10))
URL_TEMPLATES = {
    "hydro": (
        "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/"
        "geracao_usina_2_ho/GERACAO_USINA-2_{month}.parquet"
    ),
    "solar": (
        "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/"
        "restricao_coff_fotovoltaica_tm/"
        "RESTRICAO_COFF_FOTOVOLTAICA_{month}.parquet"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path(
            "estudo_rebeca/reviewer_causal_gate_development/frozen_protocol.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("estudo_rebeca/ons_confirmation_2025-12_2026-09"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_protocol(path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    recorded = protocol.pop("sha256")
    canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
    computed = hashlib.sha256(canonical).hexdigest()
    if computed != recorded:
        raise ValueError(f"frozen protocol hash mismatch: {computed} != {recorded}")
    protocol["sha256"] = recorded
    return protocol


def download(url: str, destination: Path) -> None:
    if destination.is_file():
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "foreblocks-review/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
        while block := response.read(1024 * 1024):
            stream.write(block)
    os.replace(partial, destination)


def normalized_scan(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(path).select(
        pl.col("din_instante")
        .cast(pl.String)
        .str.to_datetime(strict=True)
        .alias("din_instante"),
        pl.col("nom_usina").cast(pl.String),
        pl.col("id_ons").cast(pl.String),
        # ONS uses an empty string for some unavailable readings. Parsing it
        # as null preserves the existing downstream rule: an hour with no
        # finite observation is filled with zero after hourly aggregation.
        pl.col("val_geracao").cast(pl.Float64, strict=False),
    )


def main() -> int:
    args = parse_args()
    protocol = verify_protocol(args.protocol)
    expected_period = protocol["confirmation_period"]
    if expected_period != {
        "start": "2025-12-01T00:00:00",
        "end": "2026-09-30T23:59:59",
    }:
        raise ValueError(f"unexpected confirmation period: {expected_period}")

    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    resources: list[dict[str, Any]] = []
    paths: dict[str, list[Path]] = {source: [] for source in URL_TEMPLATES}
    for source, template in URL_TEMPLATES.items():
        for month in MONTHS:
            url = template.format(month=month)
            destination = raw_dir / f"{source}_{month}.parquet"
            print(f"[{source} {month}] {url}", flush=True)
            download(url, destination)
            paths[source].append(destination)
            resources.append(
                {
                    "source": source,
                    "month": month,
                    "url": url,
                    "path": str(destination),
                    "bytes": destination.stat().st_size,
                    "sha256": sha256(destination),
                }
            )

    development = {
        "hydro": Path("estudo_rebeca/restricao_termica_all.parquet"),
        "solar": Path("estudo_rebeca/restricao_fotovoltaica_all.parquet"),
    }
    combined_paths: dict[str, str] = {}
    coverage: dict[str, Any] = {}
    for source in ("hydro", "solar"):
        ons_id = protocol["asset_ids"][source]
        if source == "hydro":
            historical = normalized_scan(development[source]).filter(
                pl.col("id_ons").is_not_null()
            )
            # The historical generation file contains all technologies. Keep
            # only hydro before dropping its source-specific type column.
            hydro_ids = (
                pl.scan_parquet(development[source])
                .filter(pl.col("nom_tipousina") == "HIDROELÉTRICA")
                .select(pl.col("id_ons").cast(pl.String).unique())
            )
            historical = historical.join(hydro_ids, on="id_ons", how="semi")
        else:
            historical = normalized_scan(development[source])
        historical_names = (
            historical.filter(pl.col("id_ons") == ons_id)
            .select("nom_usina")
            .unique()
            .collect()
        )
        if historical_names.height != 1:
            raise ValueError(
                f"expected one development asset name for {source}/{ons_id}, "
                f"got {historical_names.height}"
            )
        historical_name = str(historical_names.item())
        future = pl.concat(
            [normalized_scan(path) for path in paths[source]],
            how="diagonal_relaxed",
        ).filter(pl.col("id_ons") == ons_id).with_columns(
            pl.lit(historical_name).alias("nom_usina")
        )
        combined = pl.concat([historical, future], how="diagonal_relaxed").collect()
        if source == "hydro":
            combined = combined.with_columns(
                pl.lit("HIDROELÉTRICA").alias("nom_tipousina")
            )
        destination = args.output_dir / f"{source}_combined.parquet"
        combined.write_parquet(destination, compression="zstd")
        combined_paths[source] = str(destination)
        future_asset = future.collect()
        coverage[source] = {
            "ons_id": ons_id,
            "asset": historical_name,
            "future_rows": future_asset.height,
            "future_start": str(future_asset["din_instante"].min()),
            "future_end": str(future_asset["din_instante"].max()),
            "combined_rows": combined.height,
            "combined_sha256": sha256(destination),
        }

    manifest = {
        "frozen_protocol": str(args.protocol),
        "frozen_protocol_sha256": protocol["sha256"],
        "resources": resources,
        "combined_paths": combined_paths,
        "coverage": coverage,
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
