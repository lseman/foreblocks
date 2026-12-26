#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src:experiments/reviewer
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1
export MPLCONFIGDIR=/tmp/foreblocks-mpl

python_bin="$PWD/estudo_rebeca/.venv/bin/python"

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro solar \
  --asset-rank 5 \
  --horizons 5 \
  --conditions raw \
  --seeds 11 23 \
  --num-candidates 10 \
  --top-k 5 \
  --phase1-workers 1 \
  --final-restarts 1 \
  --include-warm-start \
  --warm-start-only \
  --phase3-rung-epochs 32 \
  --protocol-evaluation \
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v3_gpu \
  --output-dir estudo_rebeca/reviewer_protocol_gate_full10
