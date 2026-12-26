#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src:experiments/reviewer
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1
export MPLCONFIGDIR=/tmp/foreblocks-mpl

python_bin=estudo_rebeca/.venv/bin/python
root=estudo_rebeca/reviewer_focused_hydro_confirmation
hydro_path="${root}/data/hydro_jirau.parquet"

"${python_bin}" experiments/reviewer/run_reviewer_experiments.py \
  --sources hydro \
  --asset-ranks 1 \
  --horizons 5 10 \
  --conditions raw \
  --seeds 11 23 \
  --skip-filter-sensitivity \
  --confirmation-start 2026-10-01 \
  --hydro-path "${hydro_path}" \
  --output-dir "${root}/baselines"

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro \
  --asset-rank 1 \
  --horizons 5 10 \
  --conditions raw \
  --seeds 11 23 \
  --num-candidates 10 \
  --top-k 5 \
  --phase1-workers 1 \
  --search-epochs 32 \
  --phase3-rung-epochs 32 \
  --final-epochs 50 \
  --final-restarts 1 \
  --include-warm-start \
  --warm-start-only \
  --nonfinite-policy archive \
  --confirmation-start 2026-10-01 \
  --hydro-path "${hydro_path}" \
  --panel-dir "${root}/baselines" \
  --output-dir "${root}/dtarts"
