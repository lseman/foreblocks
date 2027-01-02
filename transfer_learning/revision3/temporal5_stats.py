"""Paired site and circular quarter-block bootstrap on the complete panel."""

from pathlib import Path
import numpy as np
import pandas as pd

root = Path("../outputs/temporal5")
qs = [str(x.date()) for x in pd.date_range("2011-01-01", "2012-10-01", freq="QS")]
metrics = ["ridge", "patch", "frozen", "adapted", "scratch"]


def load():
    rows = []
    for q in qs:
        donors = set((root / f"donors_{q}.txt").read_text().splitlines())
        assert len(donors) == 20
        for s in (1, 2, 3):
            df = pd.read_csv(root / f"{q}_{s}.csv")
            assert len(df) > 0 and df.seed.eq(s).all() and df.q.eq(q).all()
            assert not donors.intersection(df.site)
            assert (
                np.isfinite(df[metrics]).all().all() and (df[metrics] > 0).all().all()
            )
            rows.append(df)
    d = pd.concat(rows).set_index(["site", "q", "seed"]).sort_index()
    assert d.index.is_unique and d.groupby(level=[0, 1]).size().eq(3).all()
    assert d.groupby(level=[0, 1])[["origins", "ridge"]].nunique().eq(1).all().all()
    return d


def contrast(diff, block):
    a = diff.unstack("q").reindex(columns=qs).to_numpy()
    valid = np.isfinite(a)
    x = np.nan_to_num(a)
    rng = np.random.default_rng(502)
    draws = []
    for _ in range(10000):
        sites = np.bincount(rng.integers(len(x), size=len(x)), minlength=len(x))
        starts = rng.integers(8, size=8 // block)
        periods = (starts[:, None] + np.arange(block)) % 8
        weights = np.bincount(periods.ravel(), minlength=8)
        n = sites @ valid @ weights
        if n:
            draws.append(sites @ x @ weights / n)
    draws = np.asarray(draws)
    lo, hi = np.exp(np.quantile(draws, [0.025, 0.975]))
    p = min(1, 2 * max(1 / len(draws), min((draws >= 0).mean(), (draws <= 0).mean())))
    return dict(
        ratio=np.exp(diff.mean()),
        lo=lo,
        hi=hi,
        p=p,
        wins=int((diff < 0).sum()),
        pairs=len(diff),
        sites=len(a),
        site_wins=int((diff.groupby(level=0).mean() < 0).sum()),
    )


if __name__ == "__main__":
    d = load()
    log = np.log(d[metrics]).groupby(level=[0, 1]).mean()
    rows = []
    for block in (2, 4, 1):
        for a, b in [
            ("frozen", "ridge"),
            ("frozen", "patch"),
            ("adapted", "scratch"),
            ("adapted", "ridge"),
            ("adapted", "frozen"),
            ("scratch", "ridge"),
        ]:
            rows.append(
                dict(
                    block=block, contrast=f"{a}/{b}", **contrast(log[a] - log[b], block)
                )
            )
    out = pd.DataFrame(rows)
    h = 0
    for j, k in enumerate(out.p.iloc[:3].sort_values().index):
        h = max(h, min(1, (3 - j) * out.loc[k, "p"]))
        out.loc[k, "holm"] = h
        out.loc[k, "passes"] = h < 0.05 and out.loc[k, "ratio"] < 1
    out.to_csv(root / "contrasts.csv", index=False)
    np.sqrt(d[metrics]).mean().to_csv(root / "rmse.csv")
    ratios = np.exp(log.sub(log.ridge, axis=0).groupby(level=1).mean())
    ratios.to_csv(root / "quarters.csv")
    print(out.round(5).to_string(index=False))
    print(ratios)
