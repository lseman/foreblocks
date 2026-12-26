#!/usr/bin/env python3
"""Prepare fixed Jirau/Gilbues assets through the same 25 October endpoint."""

import json
from pathlib import Path

import polars as pl

from fetch_ons_confirmation_data import URL_TEMPLATES, download, normalized_scan, sha256


ROOT = Path("estudo_rebeca/reviewer_common_october_exploratory")
HYDRO = Path("estudo_rebeca/reviewer_focused_hydro_confirmation/data/hydro_jirau.parquet")
HISTORY = Path("estudo_rebeca/ons_confirmation_2025-12_2026-09/solar_combined.parquet")
SOLAR = ROOT / "data/solar_gilbues.parquet"
MANIFEST = ROOT / "data/provenance.json"


def prepare():
    if MANIFEST.exists():
        report = json.loads(MANIFEST.read_text())
        for field in ("hydro", "solar"):
            path = Path(report[field]["path"])
            if sha256(path) != report[field]["sha256"]:
                raise ValueError(f"existing common-period asset changed: {path}")
        return report
    raw = ROOT / "raw/solar_2026_10.parquet"
    raw.parent.mkdir(parents=True, exist_ok=True)
    url = URL_TEMPLATES["solar"].format(month="2026_10")
    print(f"Fetching October solar observations: {url}", flush=True)
    download(url, raw)
    ons_id = "CJU_PI5FGID"
    history = normalized_scan(HISTORY).filter(pl.col("id_ons") == ons_id)
    names = history.select("nom_usina").unique().collect()
    if names.height != 1:
        raise ValueError("expected a single historical Gilbues asset name")
    name = str(names.item())
    start = pl.datetime(2026, 10, 1)
    end = pl.datetime(2026, 10, 26)
    earlier = history.filter(pl.col("din_instante") < start)
    october = normalized_scan(raw).filter(
        (pl.col("id_ons") == ons_id)
        & (pl.col("din_instante") >= start)
        & (pl.col("din_instante") < end)
    ).with_columns(pl.lit(name).alias("nom_usina"))
    combined = pl.concat([earlier, october], how="diagonal_relaxed").sort("din_instante").collect()
    if combined.height != combined["din_instante"].n_unique():
        raise ValueError("duplicate Gilbues timestamps; do not silently discard readings")
    solar_october = combined.filter(pl.col("din_instante") >= start)
    hourly = solar_october.group_by_dynamic("din_instante", every="1h").agg(pl.len())
    if hourly.height != 600 or solar_october.height != 1200:
        raise ValueError(f"incomplete October solar coverage: {hourly.height} hours, {solar_october.height} readings")
    if str(hourly["din_instante"].min()) != "2026-10-01 00:00:00" or str(hourly["din_instante"].max()) != "2026-10-25 23:00:00":
        raise ValueError("unexpected solar October endpoints")
    hydro = normalized_scan(HYDRO).collect()
    hydro_october = hydro.filter((pl.col("din_instante") >= start) & (pl.col("din_instante") < end))
    if hydro_october.height != 600 or hydro_october["din_instante"].n_unique() != 600:
        raise ValueError("existing Jirau file does not cover the required 600 hours")
    SOLAR.parent.mkdir(parents=True, exist_ok=True)
    if SOLAR.exists():
        raise FileExistsError(f"preserve unmanifested asset: {SOLAR}")
    combined.write_parquet(SOLAR, compression="zstd")
    report = {
        "role": "common_period_exploratory_comparison",
        "test_start": "2026-10-01T00:00:00",
        "test_end_exclusive": "2026-10-26T00:00:00",
        "test_hour_count": 600,
        "development_end_exclusive": "2026-10-01T00:00:00",
        "hydro": {"path": str(HYDRO), "sha256": sha256(HYDRO), "ons_id": "ROUHJI"},
        "solar": {"path": str(SOLAR), "sha256": sha256(SOLAR), "ons_id": ons_id, "asset": name,
                  "october_readings": solar_october.height, "total_readings": combined.height},
        "solar_october_resource": {"url": url, "path": str(raw), "sha256": sha256(raw)},
        "history_sha256": sha256(HISTORY),
        "aggregation": "unchanged existing runner: hourly sum, missing hours zero-filled; no future interpolation",
        "scores_computed_during_assembly": False,
    }
    MANIFEST.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
