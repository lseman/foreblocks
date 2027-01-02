"""Exploratory long-history ridge control and range sensitivity."""

from moe_report import panel, root, summary
from transformer_dev import windows, errors
import pandas as pd
import torch
import numpy as np


def checks():
    torch.set_num_threads(1)
    d = panel("expand")
    rows = []
    for month, g in d.groupby(level="month"):
        o = torch.load(
            f"cache/A2026-{month:02}-01.pt", map_location="cpu", weights_only=False
        )
        end = o["ns"]
        for site in g.index.unique("site"):
            i = o["names"].index(site)
            levels = o["level"][:, i]
            scale = levels[end - 720 : end - 180].float().diff().std().clamp_min(1e-6)
            parts = [
                windows(o, i, a, b, scale)
                for a, b in [
                    (end - 552, end - 185),
                    (end - 180, end - 5),
                    (end - 1, o["n"] - 5),
                ]
            ]
            val, err = errors(None, parts)
            longval, longerr = errors(
                None, [(x, torch.cat([z, x], 1), y) for x, z, y in parts]
            )
            selected = longerr if longval.square().mean() < val.square().mean() else err
            values = levels[end - 720 : o["n"]]
            rows.append(
                dict(
                    month=month,
                    site=site,
                    original=err.square().mean().item(),
                    extended=longerr.square().mean().item(),
                    selected=selected.square().mean().item(),
                    low=float(values.min()),
                    high=float(values.max()),
                )
            )
    extra = pd.DataFrame(rows).set_index(["month", "site"])
    extra.to_csv(root / "controls.csv")
    d = d.join(extra)
    np.testing.assert_allclose(d.original, d.ridge, rtol=1e-10)
    for tag, sub, ref in [
        ("extended", d, "extended"),
        ("selected", d, "selected"),
        ("bounded", d[(d.low >= 0) & (d.high <= 100)], "ridge"),
    ]:
        tmp = sub.copy()
        tmp["ridge"] = tmp[ref]
        print(summary(tag, tmp)[1])


if __name__ == "__main__":
    checks()
