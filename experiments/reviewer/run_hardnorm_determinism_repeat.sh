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
reference=estudo_rebeca/reviewer_dtarts_hardnorm_development_gpu0
repeat=estudo_rebeca/reviewer_dtarts_hardnorm_determinism_repeat_gpu0
report=estudo_rebeca/reviewer_dtarts_hardnorm_determinism_report.json
run_id=hydro_r5_h5_raw_s11

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro \
  --asset-rank 5 \
  --horizons 5 \
  --conditions raw \
  --seeds 11 \
  --protocol-evaluation \
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v3_gpu \
  --output-dir "${repeat}" \
  --num-candidates 10 \
  --top-k 5 \
  --search-epochs 32 \
  --phase3-rung-epochs 32 \
  --final-epochs 50 \
  --final-restarts 1 \
  --include-warm-start \
  --warm-start-only \
  --nonfinite-policy error

"${python_bin}" experiments/reviewer/verify_reviewer_determinism.py \
  "${reference}" "${repeat}" \
  --run-id "${run_id}" \
  --output "${report}"
