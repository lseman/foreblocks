#!/usr/bin/env python3
"""Complete the declared five-seed panel on GPU 0, then plot all seeds."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("estudo_rebeca/reviewer_five_seed_panel")
CELLS = (("hydro", 15), ("solar", 5), ("solar", 10), ("solar", 15))
SEEDS = (37, 53, 71)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command_for(source, horizon):
    data = Path("estudo_rebeca/ons_confirmation_2025-12_2026-09")
    return [
        sys.executable, "experiments/reviewer/run_reviewer_dtarts.py",
        "--sources", source, "--asset-rank", "5", "--horizons", str(horizon),
        "--conditions", "raw", "--seeds", *map(str, SEEDS),
        "--lookback", "50", "--num-candidates", "10", "--top-k", "5",
        "--phase1-workers", "1", "--search-epochs", "32",
        "--phase3-rung-epochs", "32", "--final-epochs", "50",
        "--final-restarts", "1", "--include-warm-start", "--warm-start-only",
        "--nonfinite-policy", "archive", "--confirmation-start", "2025-12-01T00:00:00",
        "--hydro-path", str(data / "hydro_combined.parquet"),
        "--solar-path", str(data / "solar_combined.parquet"),
        "--panel-dir", "estudo_rebeca/reviewer_new_period_baselines",
        "--output-dir", str(ROOT / "dtarts" / f"{source}_h{horizon}"),
    ]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    sources = [
        Path("experiments/reviewer/run_reviewer_dtarts.py"), Path(__file__),
        Path("experiments/reviewer/summarize_five_seed_panel.py"),
        Path("estudo_rebeca/ons_confirmation_2025-12_2026-09/hydro_combined.parquet"),
        Path("estudo_rebeca/ons_confirmation_2025-12_2026-09/solar_combined.parquet"),
        Path("estudo_rebeca/reviewer_causal_gate_development/frozen_protocol.json"),
    ]
    plan = {
        "role": "retrospective_seed_sensitivity",
        "new_searches": 12,
        "new_seeds": list(SEEDS),
        "complete_seed_set": [11, 23, *SEEDS],
        "gpu": 0,
        "commands": [command_for(*cell) for cell in CELLS],
        "stop_rule": "complete the declared matrix regardless of observed skill or significance",
        "primary_results_replaced": False,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    plan_path = ROOT / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("existing plan differs; preserve the existing experiment")
    else:
        write_json(plan_path, plan)
    status = {
        "state": "running", "pid": os.getpid(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "completed_cells": [], "failed_cells": [], "current_cell": None,
    }
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONPATH": "src:experiments/reviewer", "PYTHONUNBUFFERED": "1",
        "MPLCONFIGDIR": "/tmp/foreblocks-mpl", "TQDM_DISABLE": "1",
    })
    try:
        for source, horizon in CELLS:
            cell = f"{source}_h{horizon}"
            status["current_cell"] = cell
            write_json(ROOT / "status.json", status)
            print(f"Starting {cell}, seeds {SEEDS}, GPU 0", flush=True)
            with (ROOT / "logs" / f"{cell}.log").open("a", buffering=1) as log:
                result = subprocess.run(command_for(source, horizon), env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                status["failed_cells"].append({"cell": cell, "exit_code": result.returncode})
            else:
                status["completed_cells"].append(cell)
            status["updated_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(ROOT / "status.json", status)
        if status["failed_cells"]:
            raise RuntimeError("one or more cells failed; see cell logs; no partial box plot generated")
        status["state"] = "summarizing"
        status["current_cell"] = None
        write_json(ROOT / "status.json", status)
        subprocess.run([sys.executable, "experiments/reviewer/summarize_five_seed_panel.py"],
                       env=env, check=True)
        status["state"] = "complete"
    except Exception as error:
        status.update({"state": "failed", "error": str(error)})
        raise
    finally:
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(ROOT / "status.json", status)
    print(f"Five-seed panel complete: {ROOT}", flush=True)


if __name__ == "__main__":
    main()
