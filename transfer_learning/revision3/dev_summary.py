"""Descriptive ratios only. Seeds are paired replicates within a target-quarter."""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

out = Path("../outputs")
prefix = "blend" if "--blend" in sys.argv else "dev"
d = pd.concat(
    pd.read_csv(out / f"{prefix}_{m:02}_{s}.csv")
    for m in (1, 4, 7, 10)
    for s in (1, 2, 3)
)
keys = ["month", "site"]
a = d.set_index(keys + ["seed"])
if (
    not a.index.is_unique
    or not a.groupby(level=keys).size().eq(3).all()
    or not (np.isfinite(a) & (a > 0)).all().all()
):
    raise ValueError("Invalid or unmatched replicates")
means = np.log(a).groupby(level=keys).mean()
rows = []
for model, control in [
    ("multi_transfer", "multi_scratch"),
    ("multi_transfer", "ridge"),
    ("multi_transfer", "single_transfer"),
    ("single_transfer", "single_scratch"),
    ("single_transfer", "ridge"),
]:
    diff = means[model] - means[control]
    rows.append(
        dict(
            candidate=model,
            control=control,
            ratio=np.exp(diff.mean()),
            wins=(diff < 0).sum(),
            pairs=len(diff),
            sites=diff.index.get_level_values("site").nunique(),
        )
    )
results = pd.DataFrame(rows)
results.to_csv(
    out / ("blend_summary.csv" if prefix == "blend" else "pilot_summary.csv"),
    index=False,
)
print(results.to_string(index=False))
