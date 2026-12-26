#!/usr/bin/env python3
"""Run four fixed H=10 plant evaluations, serially on GPU 0."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import polars as pl

from fetch_ons_confirmation_data import normalized_scan, sha256
from foreblocks.core.evaluation.causal_forecasting import (
    diebold_mariano_test, forecast_metrics,
)


ROOT = Path("estudo_rebeca/reviewer_multi_asset_external_h10")
ASSETS = (
    ("hydro", "itaipu", "Itaipu 60 Hz", "PRIT60"),
    ("hydro", "tucurui", "Tucuruí", "PATU"),
    ("solar", "arinos", "CONJ. ARINOS 2 500 KV", "CJU_MGARN"),
    ("solar", "futura", "CONJ. FUTURA", "CJU_BAFFUT"),
)
MODELS = ("persistence", "seasonal_naive", "ridge", "mlp", "tcn")


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    temporary.replace(path)


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    plan_path = ROOT/"frozen_protocol.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        for path, digest in plan["source_sha256"].items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"frozen runner changed: {path}")
    else:
        # Commit the assets and evaluation rule before inspecting their October targets.
        paths = [Path(__file__), Path("experiments/reviewer/run_reviewer_dtarts.py"),
                 Path("experiments/reviewer/run_reviewer_experiments.py")]
        plan = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "role": "fixed_procedure_multi_asset_external_evaluation",
                "assets": [dict(source=s, key=k, name=n, ons_id=i) for s,k,n,i in ASSETS],
                "development_start": "2025-01-01T00:00:00",
                "development_end_exclusive": "2026-10-01T00:00:00",
                "test_start": "2026-10-01T00:00:00",
                "test_end_exclusive": "2026-10-26T00:00:00",
                "lookback": 50, "horizon": 10, "dtarts_seed": 11,
                "run_selection": "one prespecified complete search per asset; no seed comparison or replacement",
                "baseline_seeds": [11,23], "models": list(MODELS),
                "num_candidates": 10, "top_k": 5, "search_epochs": 32,
                "final_epochs_maximum": 50, "phase1_workers": 1,
                "prediction": "standalone DTARTS; no anchor or combination",
                "training_rule": "chronological 80/20 development split; validation selects child and epoch count; fixed-epoch train-plus-validation refit",
                "failure_rule": "retain numerical failure, no alternate seed; finish every asset regardless of external performance",
                "comparators": "report seasonal naive and two-fit MLP separately, plus all five fixed baselines in machine-readable results",
                "gpu": 0, "source_sha256": {str(p):sha256(p) for p in paths},
                "coverage_note": "additional-asset October targets; earlier periods for some assets were used in prior development/evaluations, not claimed as new untouched evidence"}
        plan["sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
        write_json(plan_path,plan)
    manifest_path = ROOT/"data/provenance.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for asset in manifest["assets"]:
            if sha256(Path(asset["path"])) != asset["sha256"]:
                raise ValueError("prepared plant file changed")
        return plan,manifest
    data_dir = ROOT/"data"
    data_dir.mkdir(exist_ok=True)
    raw = {"hydro": Path("estudo_rebeca/reviewer_focused_hydro_confirmation/raw/hydro_2026_10.parquet"),
           "solar": Path("estudo_rebeca/reviewer_common_october_exploratory/raw/solar_2026_10.parquet")}
    histories = {s:Path(f"estudo_rebeca/reviewer_untouched_confirmation/data/{s}_combined.parquet")
                 for s in ("hydro","solar")}
    start,end = pl.datetime(2026,10,1),pl.datetime(2026,10,26)
    assets = []
    for source,key,name,ons_id in ASSETS:
        history = normalized_scan(histories[source]).filter(
            (pl.col("id_ons")==ons_id) & (pl.col("din_instante")<start))
        future = normalized_scan(raw[source]).filter(
            (pl.col("id_ons")==ons_id) & (pl.col("din_instante")>=start)
            & (pl.col("din_instante")<end))
        frame = pl.concat([history,future]).with_columns(
            pl.lit(name).alias("nom_usina")).sort("din_instante").collect()
        if frame["din_instante"].n_unique()!=len(frame):
            raise ValueError(f"duplicate timestamp for {key}")
        if source=="hydro":
            frame=frame.with_columns(pl.lit("HIDROELÉTRICA").alias("nom_tipousina"))
        hourly = frame.group_by_dynamic("din_instante",every="1h").agg(pl.len())
        expected = pl.datetime_range(pl.datetime(2025,1,1),pl.datetime(2026,10,25,23),interval="1h",eager=True)
        if not hourly["din_instante"].equals(expected.alias("din_instante")):
            raise ValueError(f"incomplete hourly coverage for {key}")
        october = hourly.filter(pl.col("din_instante")>=start)
        if len(october)!=600:
            raise ValueError("expected exactly 600 October hours")
        destination=data_dir/f"{key}.parquet"
        frame.write_parquet(destination,compression="zstd")
        assets.append({"source":source,"key":key,"name":name,"ons_id":ons_id,
                       "path":str(destination),"sha256":sha256(destination),
                       "hourly_observations":len(hourly),"test_hours":len(october),
                       "null_raw_readings":frame["val_geracao"].null_count()})
    manifest={"frozen_protocol_sha256":plan["sha256"],"assets":assets,
              "inputs_sha256":{str(p):sha256(p) for p in [*raw.values(),*histories.values()]},
              "aggregation":"existing runner: hourly sum, absent/nonfinite hours zero-filled; no future interpolation",
              "external_scores_computed_during_preparation":False}
    write_json(manifest_path,manifest)
    return plan,manifest


def commands(asset):
    source,key=asset["source"],asset["key"]
    common=["--sources",source,"--horizons","10","--conditions","raw",
            "--lookback","50","--confirmation-start","2026-10-01",
            f"--{source}-path",asset["path"]]
    baseline=[sys.executable,"experiments/reviewer/run_reviewer_experiments.py",*common,
              "--asset-ranks","1","--seeds","11","23","--filter-trials","24",
              "--skip-filter-sensitivity","--output-dir",str(ROOT/"baselines"/key)]
    search=[sys.executable,"experiments/reviewer/run_reviewer_dtarts.py",*common,
            "--asset-rank","1","--seeds","11","--num-candidates","10",
            "--top-k","5","--phase1-workers","1","--search-epochs","32",
            "--phase3-rung-epochs","32","--final-epochs","50","--final-restarts","1",
            "--include-warm-start","--warm-start-only","--nonfinite-policy","archive",
            "--panel-dir",str(ROOT/"baselines"/key),"--output-dir",str(ROOT/"dtarts"/key)]
    return [(f"baselines_{key}",baseline),(f"dtarts_{key}",search)]


def load(path):
    with np.load(path) as z:
        return {key:z[key] for key in ("actual","predicted","origins","target_indices")}


def compare(method, baseline):
    for field in ("actual","origins","target_indices"):
        if not np.array_equal(method[field],baseline[field]):
            raise ValueError(f"unaligned additional-asset predictions: {field}")
    b=forecast_metrics(baseline["actual"],baseline["predicted"])
    if not np.isfinite(method["predicted"]).all():
        return {"finite_dtarts":False,"baseline_mae":b["mae"],"baseline_rmse":b["rmse"]}
    m=forecast_metrics(method["actual"],method["predicted"])
    paired=diebold_mariano_test(np.abs(method["actual"]-method["predicted"]).mean(axis=1),
                               np.abs(baseline["actual"]-baseline["predicted"]).mean(axis=1),horizon=10)
    return {"finite_dtarts":True,"dtarts_mae":m["mae"],"dtarts_rmse":m["rmse"],
            "dtarts_mse":m["mse"],"baseline_mae":b["mae"],"baseline_rmse":b["rmse"],
            "mae_skill_pct":100*(1-m["mae"]/b["mae"]),**paired}


def summarize(manifest):
    rows=[]
    for asset in manifest["assets"]:
        source,key=asset["source"],asset["key"]
        method=load(ROOT/"dtarts"/key/"runs"/f"{source}_r1_h10_raw_s11/predictions.npz")
        if (len(method["origins"])!=591 or method["target_indices"].min()!=15312
                or method["target_indices"].max()!=15911):
            raise ValueError("unexpected October H=10 target coverage")
        for model in MODELS:
            labels=(11,23) if model in ("mlp","tcn") else ("det",)
            members=[load(ROOT/"baselines"/key/"predictions"/
                          f"{source}_r1_h10_raw_{model}_s{s}.npz") for s in labels]
            reference=members[0]
            for member in members[1:]:
                for field in ("actual","origins","target_indices"):
                    if not np.array_equal(member[field],reference[field]):
                        raise ValueError("unaligned baseline ensemble")
            reference["predicted"]=np.mean([m["predicted"] for m in members],axis=0)
            rows.append({"source":source,"asset":asset["name"],"ons_id":asset["ons_id"],
                         "horizon":10,"dtarts_seed":11,"baseline":model,
                         **compare(method,reference)})
    f=pd.DataFrame(rows)
    f.to_csv(ROOT/"all_comparisons.csv",index=False)
    f[f.baseline.isin(("seasonal_naive","mlp"))].to_csv(ROOT/"primary_comparisons.csv",index=False)
    write_json(ROOT/"report.json",{"assets":4,"horizon":10,"dtarts_searches":4,
               "finite_dtarts_assets":int(f.groupby("asset").finite_dtarts.first().sum()),
               "run_selection":"seed fixed before scoring; no selection by external error",
               "period":"2026-10-01 through 2026-10-25",
               "primary_comparisons":"seasonal_naive and mlp, separately; nominal p-values",
               "paper_updated":False})


def alive(pid):
    try:
        os.kill(pid,0)
    except ProcessLookupError:
        return False
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--wait-for-pid",type=int)
    args=parser.parse_args()
    plan,manifest=prepare()
    if args.prepare_only:
        print(json.dumps(manifest,indent=2,ensure_ascii=False)); return
    status_path=ROOT/"status.json"
    old=json.loads(status_path.read_text()) if status_path.exists() else {}
    if old.get("state") in ("queued","running") and alive(old["pid"]):
        raise RuntimeError("additional-asset batch already active")
    state={"state":"queued","pid":os.getpid(),"wait_for_pid":args.wait_for_pid,
           "started_utc":datetime.now(timezone.utc).isoformat(),
           "completed_jobs":old.get("completed_jobs",[]),"failed_jobs":[],
           "frozen_protocol_sha256":plan["sha256"],"current_job":None}
    def update():
        state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        write_json(status_path,state)
    update()
    print(f"Queued four H=10 searches on GPU 0; waiting for PID {args.wait_for_pid}",flush=True)
    while args.wait_for_pid and alive(args.wait_for_pid):
        time.sleep(30)
        update()
    env=os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES":"0","CUBLAS_WORKSPACE_CONFIG":":4096:8",
                "PYTHONPATH":"src:experiments/reviewer","PYTHONUNBUFFERED":"1",
                "MPLCONFIGDIR":"/tmp/foreblocks-mpl","TQDM_DISABLE":"1"})
    logs=ROOT/"logs"; logs.mkdir(exist_ok=True)
    try:
        for asset in manifest["assets"]:
            for name,command in commands(asset):
                if name in state["completed_jobs"]: continue
                state.update(state="running",current_job=name); update()
                print("Starting",name,flush=True)
                with (logs/f"{name}.log").open("a",buffering=1) as log:
                    result=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:
                    state["failed_jobs"].append({"job":name,"exit_code":result.returncode})
                    break
                state["completed_jobs"].append(name); update()
        if state["failed_jobs"]:
            state["state"]="failed"
        else:
            summarize(manifest)
            state.update(state="complete",current_job=None)
    except Exception as exc:
        state.update(state="failed",error=str(exc))
        raise
    finally:
        update()


if __name__=="__main__":
    main()
