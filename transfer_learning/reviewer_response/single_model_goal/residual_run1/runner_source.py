"""Test the two regular-LR, all-screen-seed winners after rejecting high head LR."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import experiment as exp

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"residual_run1")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    exp.torch.set_num_threads(2)
    notebook = json.loads((exp.ROOT/"transfer.ipynb").read_text())
    functions = exp.api.load_notebook_functions(notebook)
    cfg = functions["ModelCfg"](batch_size=512)
    with (exp.ROOT/"time_series_dict.pkl").open("rb") as f:
        series = pickle.load(f)["S.DO FACÃO"]
    loader,x,y = functions["make_loaders_from_1d"](series,50,5,512)
    candidates = ["residual10_mlp","weighted10_mlp"]
    manifest = dict(status="running",candidates=candidates,epochs=20,
        selection_seeds=list(range(6100,6105)),confirmation_seeds=list(range(7100,7105)),audit_seeds=list(range(8100,8105)),
        motivation="High-head-LR generation1 candidate failed confirmation; these regular-LR candidates improved all three original screening seeds",
        selection="Select lower mean; prefer one-parameter residual-only gate if means differ by less than1%",
        criterion="Confirmation >=3% mean reduction and >=4/5 paired wins; positive mean gain in audit",
        metric="Single-model best boundary-purged validation MSE, same20 epochs and checkpoints for every arm",
        limitation="Previously inspected saved-array validation; seed confirmation is not new-data testing",
        library=exp.api.foreblocks.__file__,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    (args.output/"runner_source.py").write_text(Path(__file__).read_text())
    rows = []
    selected = None
    for phase in ["selection","confirmation","audit"]:
        keys = ["baseline"]+(candidates if phase=="selection" else [selected])
        for seed in manifest[f"{phase}_seeds"]:
            hashes = []
            for key in keys:
                row = exp.trial(cfg,key,seed,loader,x,y,args.output,phase,20)
                rows.append(row)
                hashes.append(row["backbone_initial_sha256"])
            assert len(set(hashes))==1
        frame = exp.pd.DataFrame(rows)
        subset = frame[frame.phase==phase]
        summary = subset.groupby("configuration").best_validation_mse.agg(["mean","std","count"])
        summary.to_csv(args.output/f"{phase}_summary.csv")
        paired = subset.pivot(index="seed",columns="configuration",values="best_validation_mse")
        paired.to_csv(args.output/f"{phase}_paired.csv")
        if phase=="selection":
            plain,weighted = summary.loc["residual10_mlp","mean"],summary.loc["weighted10_mlp","mean"]
            selected = "weighted10_mlp" if weighted<.99*plain else "residual10_mlp"
            manifest["selected"] = selected
        delta = paired[selected]-paired.baseline
        manifest[f"{phase}_result"] = dict(baseline_mean=float(paired.baseline.mean()),candidate_mean=float(paired[selected].mean()),
            relative_improvement=float(1-paired[selected].mean()/paired.baseline.mean()),wins=int((delta<0).sum()),seeds=len(delta))
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    frame.drop(columns=["curve","horizon_mse","fine_weights"]).to_csv(args.output/"metrics.csv",index=False)
    c,a = manifest["confirmation_result"],manifest["audit_result"]
    manifest["criterion_met"] = c["relative_improvement"]>=.03 and c["wins"]>=4 and a["relative_improvement"]>0
    manifest["status"] = "complete"
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__":
    main()
