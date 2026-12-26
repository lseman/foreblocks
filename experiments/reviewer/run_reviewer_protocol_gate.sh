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
common_args=(
  --sources hydro solar
  --asset-rank 5
  --horizons 5
  --conditions raw
  --seeds 11 23
  --phase1-workers 1
  --final-restarts 1
  --include-warm-start
  --warm-start-only
  --protocol-evaluation
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v3_gpu
)

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  "${common_args[@]}" \
  --phase3-rung-epochs 2 4 8 \
  --output-dir estudo_rebeca/reviewer_protocol_gate_asha

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  "${common_args[@]}" \
  --phase3-rung-epochs 32 \
  --output-dir estudo_rebeca/reviewer_protocol_gate_full_finalists
