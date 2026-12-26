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
development_report=estudo_rebeca/reviewer_benchmark_anchored_development/report.json

"${python_bin}" experiments/reviewer/run_reviewer_experiments.py \
  --sources hydro solar \
  --asset-ranks 5 \
  --horizons 5 10 15 \
  --conditions raw \
  --seeds 11 23 \
  --skip-filter-sensitivity \
  --output-dir estudo_rebeca/reviewer_anchor_confirmatory_baselines

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro solar \
  --asset-rank 5 \
  --horizons 5 10 15 \
  --conditions raw \
  --seeds 11 23 \
  --num-candidates 10 \
  --top-k 5 \
  --phase1-workers 1 \
  --final-restarts 1 \
  --include-warm-start \
  --warm-start-only \
  --phase3-rung-epochs 32 \
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v3_gpu \
  --output-dir estudo_rebeca/reviewer_anchor_confirmatory_dtarts

"${python_bin}" experiments/reviewer/evaluate_benchmark_anchored_ensemble.py \
  --panel-dir estudo_rebeca/reviewer_anchor_confirmatory_baselines \
  --h5-dir estudo_rebeca/reviewer_anchor_confirmatory_dtarts \
  --other-horizons-dir estudo_rebeca/reviewer_anchor_confirmatory_dtarts \
  --frozen-plan "${development_report}" \
  --output-dir estudo_rebeca/reviewer_benchmark_anchored_confirmatory
