"""Hourly ONS panel on elapsed hour-ends. Development files only unless months are requested explicitly."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "looped_transformer/ons_downloads/data/hidrologia"
VARS = dict(vol="val_volumeutil", inflow="val_vazaoafluente", outflow="val_vazaodefluente", level="val_nivelmontante")
DEV = [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 7)]


def load(months):
    grid = pd.date_range(f"{months[0][0]}-{months[0][1]:02}-01 01:00",
                         pd.Timestamp(year=months[-1][0], month=months[-1][1], day=1) + pd.offsets.MonthBegin(1), freq="h")
    frames = [pd.read_csv(DATA / f"DADOS_HIDROLOGICOS_HO_{y}_{m:02}.csv", sep=";", encoding="utf-8-sig",
                          usecols=["din_instante", "id_reservatorio", "nom_reservatorio", "nom_bacia", *VARS.values()]) for y, m in months]
    raw = pd.concat(frames, ignore_index=True)
    for c in ("id_reservatorio", "nom_reservatorio", "nom_bacia"):
        raw[c] = raw[c].str.strip()
    t = pd.to_datetime(raw.din_instante)
    end = t.dt.ceil("h")
    ok = ((end == t) | ((end - t == pd.Timedelta(minutes=1)) & (end.dt.hour == 0))) & end.isin(grid)
    raw["end"] = end
    g = raw[ok].groupby(["end", "id_reservatorio"])
    out = {}
    for k, c in VARS.items():
        s = g[c]
        out[k] = s.first().mask(s.nunique(dropna=False) > 1).unstack().reindex(grid).astype(float)
    meta = raw.groupby("id_reservatorio")[["nom_reservatorio", "nom_bacia"]].first()
    return out, meta


if __name__ == "__main__":
    out, meta = load(DEV)
    pd.to_pickle(dict(panel=out, meta=meta), HERE / "dev_panel.pkl")
    v = out["vol"]
    print(v.shape, v.index[0], v.index[-1])
    for k, f in out.items():
        print(k, "coverage median", f.notna().mean().median().round(3), "sites>95%", int((f.notna().mean() > .95).sum()))
