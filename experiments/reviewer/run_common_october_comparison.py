#!/usr/bin/env python3
"""Run the declared common-October exploratory comparison on GPU 0."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare_common_october_data import ROOT, prepare


SEEDS = (11, 23, 37, 53, 71)
CELLS = (("hydro", 15), ("solar", 5), ("solar", 10), ("solar", 15))


def jobs_for(data):
    paths = ["--hydro-path", data["hydro"]["path"], "--solar-path", data["solar"]["path"]]
    jobs = []
    for source, horizons in (("hydro", (15,)), ("solar", (5, 10, 15))):
        jobs.append((f"baselines_{source}", [
            sys.executable, "experiments/reviewer/run_reviewer_experiments.py",
            "--sources", source, "--asset-ranks", "1", "--horizons", *map(str, horizons),
            "--conditions", "raw", "--seeds", "11", "23",
            "--filter-trials", "24", "--skip-filter-sensitivity",
            "--confirmation-start", "2026-10-01", *paths,
            "--output-dir", str(ROOT / "baselines" / source),
        ]))
    for source, horizon in CELLS:
        cell = f"{source}_h{horizon}"
        jobs.append((cell, [
            sys.executable, "experiments/reviewer/run_reviewer_dtarts.py",
            "--sources", source, "--asset-rank", "1", "--horizons", str(horizon),
            "--conditions", "raw", "--seeds", *map(str, SEEDS),
            "--lookback", "50", "--num-candidates", "10", "--top-k", "5",
            "--phase1-workers", "1", "--search-epochs", "32",
            "--phase3-rung-epochs", "32", "--final-epochs", "50",
            "--final-restarts", "1", "--include-warm-start", "--warm-start-only",
            "--nonfinite-policy", "archive", "--confirmation-start", "2026-10-01", *paths,
            "--panel-dir", str(ROOT / "baselines" / source),
            "--output-dir", str(ROOT / "dtarts" / cell),
        ]))
    return jobs


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main():
    data = prepare()
    jobs = jobs_for(data)
    files = [Path(__file__), Path("experiments/reviewer/run_reviewer_dtarts.py"),
             Path("experiments/reviewer/run_reviewer_experiments.py"),
             Path("experiments/reviewer/summarize_common_october.py"), ROOT / "data/provenance.json"]
    plan = {
        "role": "common_period_exploratory_comparison",
        "test_start": data["test_start"], "test_end_exclusive": data["test_end_exclusive"],
        "development_end_exclusive": data["development_end_exclusive"],
        "seeds": list(SEEDS), "new_complete_searches": 20,
        "reused_searches": "ten completed October Hydro H5/H10 searches",
        "selection": "ascending final pre-October chronological-validation loss; seed tie-break; numerical availability only",
        "combination": "original fixed weights for Hydro H5/H10; original gate and anchors elsewhere, applied to single networks",
        "baseline_seeds": [11, 23], "gpu": 0,
        "stop_rule": "finish the declared matrix regardless of external error or p-value",
        "paper_tables_changed": False,
        "asset_ranking_note": "each file contains one previously fixed asset; rank 1 indexes that file and does not select a new plant",
        "jobs": [{"name": name, "command": command} for name, command in jobs],
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    plan_path = ROOT / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("existing October plan differs; do not overwrite")
    else:
        write_json(plan_path, plan)
    status_path = ROOT / "status.json"
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    if previous.get("state") == "running":
        try:
            os.kill(int(previous["pid"]), 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError("October batch is already running")
    status = {"state": "running", "pid": os.getpid(),
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "completed_jobs": previous.get("completed_jobs", []), "failed_jobs": [],
              "current_job": None}
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "PYTHONPATH": "src:experiments/reviewer", "PYTHONUNBUFFERED": "1",
                "MPLCONFIGDIR": "/tmp/foreblocks-mpl", "TQDM_DISABLE": "1"})
    try:
        for name, command in jobs:
            if name in status["completed_jobs"]:
                continue
            status["current_job"] = name
            write_json(status_path, status)
            print(f"Starting {name} on GPU 0; log {logs / (name + '.log')}", flush=True)
            with (logs / f"{name}.log").open("a", buffering=1) as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                status["failed_jobs"].append({"job": name, "exit_code": result.returncode})
                if name.startswith("baselines_"):
                    raise RuntimeError(f"required baseline job failed: {name}")
            else:
                status["completed_jobs"].append(name)
            status["updated_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(status_path, status)
        if status["failed_jobs"]:
            raise RuntimeError("one or more search jobs failed; inspect logs")
        status.update({"state": "summarizing", "current_job": None})
        write_json(status_path, status)
        subprocess.run([sys.executable, "experiments/reviewer/summarize_common_october.py"], env=env, check=True)
        status["state"] = "complete"
    except Exception as error:
        status.update({"state": "failed", "error": str(error)})
        raise
    finally:
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(status_path, status)


if __name__ == "__main__":
    main()
