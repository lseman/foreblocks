"""Development summaries. Resample whole reservoirs conditional on observed quarters."""

from pathlib import Path
import pandas as pd
import numpy as np

root = Path("../outputs/moe")


def panel(tag):
    files = [
        root / f"{tag}_{m}_{s}.csv" for m in ("01", "04", "07", "10") for s in (1, 2, 3)
    ]
    d = (
        pd.concat(map(pd.read_csv, files))
        .set_index(["month", "site", "seed"])
        .sort_index()
    )
    if (
        not d.index.is_unique
        or not d.groupby(level=[0, 1]).size().eq(3).all()
        or not np.isfinite(d).all().all()
        or (d <= 0).any().any()
    ):
        raise ValueError("Incomplete, zero or invalid panel")
    if (
        not d.groupby(level=[0, 1])[["ridge", "scale", "origins"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError("Unmatched baseline")
    return d


def summary(tag, d):
    rows = []
    for model, control in [
        ("attention", "ridge"),
        ("plain", "ridge"),
        ("local", "ridge"),
        ("attention_half", "ridge"),
        ("attention", "plain"),
    ]:
        diff = np.log(d[model] / d[control]).groupby(level=[0, 1]).mean()
        grouped = diff.groupby(level="site").agg(["sum", "size"])
        rng = np.random.default_rng(786)
        draw = rng.integers(len(grouped), size=(10000, len(grouped)))
        boot = grouped["sum"].values[draw].sum(1) / grouped["size"].values[draw].sum(1)
        lo, hi = np.exp(np.quantile(boot, [0.025, 0.975]))
        rmse = lambda c: (np.sqrt(d[c]) * d.scale).mean()
        rows.append(
            dict(
                panel=tag,
                model=model,
                control=control,
                ratio=np.exp(diff.mean()),
                lo=lo,
                hi=hi,
                wins=(diff < 0).sum(),
                pairs=len(diff),
                sites=len(grouped),
                site_wins=(grouped["sum"] < 0).sum(),
                rmse=rmse(model),
                baseline_rmse=rmse(control),
            )
        )
        if model == "attention" and control == "ridge":
            print(
                tag,
                "quarter ratios",
                np.exp(diff.groupby(level=0).mean()).round(4).to_dict(),
            )
            np.exp(diff).rename("mse_ratio").to_csv(root / f"{tag}_ratios.csv")
    return rows


if __name__ == "__main__":
    pilot = panel("pilot")
    large = panel("expand")
    assert pilot.index.intersection(large.index).empty
    old = (
        pd.concat(
            pd.read_csv(root.parent / f"dev_{m}_{s}.csv")
            for m in ("01", "04", "07", "10")
            for s in (1, 2, 3)
        )
        .set_index(["month", "site", "seed"])
        .sort_index()
    )
    pd.testing.assert_series_equal(pilot.ridge, old.ridge, rtol=1e-10, atol=1e-12)
    raw = panel("raw")
    pd.testing.assert_series_equal(raw.origins, large.origins)
    report = pd.DataFrame(
        summary("pilot", pilot) + summary("expand", large) + summary("raw", raw)
    )
    report.to_csv(root / "summary.csv", index=False)
    print(report.round(5).to_string(index=False))
