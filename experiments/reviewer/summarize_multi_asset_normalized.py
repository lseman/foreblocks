#!/usr/bin/env python3
"""Reconstruct training-window scaling and report standardised external errors."""

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from foreblocks.core.evaluation.causal_forecasting import make_purged_forecast_splits
from run_reviewer_experiments import (
    configure_source_paths, confirmation_split_kwargs, load_asset_series,
)
from run_multi_asset_external_h10 import ROOT, load


def main():
    manifest=json.loads((ROOT/"data/provenance.json").read_text())
    comparisons=pd.read_csv(ROOT/"all_comparisons.csv")
    rows=[]
    for asset in manifest["assets"]:
        source=asset["source"]
        configure_source_paths(hydro_path=Path(asset["path"]) if source=="hydro" else None,
                               solar_path=Path(asset["path"]) if source=="solar" else None)
        series=load_asset_series(source,1,asset["name"],asset["ons_id"])
        splits=make_purged_forecast_splits(series.values,lookback=50,horizon=10,
                    **confirmation_split_kwargs(series.timestamps,"2026-10-01"))
        # Identical estimator to make_loaders in the archived DTARTS runner.
        training=np.concatenate([splits.train.inputs.reshape(-1),splits.train.targets.reshape(-1)])
        mean,scale=float(training.mean()),float(training.std())
        assert np.isfinite(scale) and scale>0
        method=load(ROOT/"dtarts"/asset["key"]/"runs"/f"{source}_r1_h10_raw_s11/predictions.npz")
        np.testing.assert_array_equal(method["actual"],splits.test.targets)
        actual=np.asarray(method["actual"],dtype=np.float64)
        predicted=np.asarray(method["predicted"],dtype=np.float64)
        normalised_mae=float(np.abs((actual-mean)/scale-(predicted-mean)/scale).mean())
        for row in comparisons[comparisons.ons_id==asset["ons_id"]].to_dict("records"):
            np.testing.assert_allclose(normalised_mae,row["dtarts_mae"]/scale,rtol=1e-10)
            rows.append({**row,"training_mean_mw":mean,"training_std_mw":scale,
                         "dtarts_normalised_mae":normalised_mae,
                         "baseline_normalised_mae":row["baseline_mae"]/scale,
                         "normalisation_fit":"training input and target windows only; same estimator as DTARTS runner"})
    out=pd.DataFrame(rows)
    out.to_csv(ROOT/"normalised_comparisons.csv",index=False)
    paper=Path("paper_revisao")
    out.to_csv(paper/"multi_asset_external_h10_metrics.csv",index=False)
    shutil.copyfile(ROOT/"frozen_protocol.json",paper/"multi_asset_external_h10_protocol.json")
    shutil.copyfile(ROOT/"data/provenance.json",paper/"multi_asset_external_h10_provenance.json")
    print(out[out.baseline=="seasonal_naive"][["asset","training_mean_mw","training_std_mw",
          "dtarts_normalised_mae","baseline_normalised_mae"]].to_string(index=False))


if __name__=="__main__":
    main()
