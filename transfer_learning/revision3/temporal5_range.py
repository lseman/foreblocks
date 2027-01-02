"""Post hoc sensitivity. Flag complete test quarters before aggregating saved losses."""

import panel
from pathlib import Path
import numpy as np
import pandas as pd
from temporal5_stats import load, metrics, root

panel.DATA = Path("archive")
vol = panel.load([(y, m) for y in [2011, 2012] for m in range(1, 13)])[0]["vol"]
log = np.log(load()[metrics]).groupby(level=[0, 1]).mean()


def flagged(site, q):
    start = pd.Timestamp(q)
    a = vol.loc[
        (vol.index > start) & (vol.index <= start + pd.DateOffset(months=3)), site
    ]
    return ((a < 0) | (a > 100)).any()


log["flag"] = [flagged(*key) for key in log.index]
log.flag.to_csv(root / "range_flags.csv")
for key, g in log.groupby("flag"):
    print(
        key,
        len(g),
        [
            round(np.exp((g[a] - g[b]).mean()), 5)
            for a, b in [
                ("frozen", "ridge"),
                ("frozen", "patch"),
                ("adapted", "scratch"),
            ]
        ],
    )
