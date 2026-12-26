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
protocol_summary=estudo_rebeca/reviewer_protocol_gate_summary.json

selected_protocol=$("${python_bin}" -c \
  "import json; print(json.load(open('${protocol_summary}'))['selected_schedule'])")
case "${selected_protocol}" in
  asha)
    dtarts_protocol_args=(--phase3-rung-epochs 2 4 8)
    ;;
  full_finalists)
    dtarts_protocol_args=(--phase3-rung-epochs 32)
    ;;
  full10)
    dtarts_protocol_args=(--num-candidates 10 --top-k 5 --phase3-rung-epochs 32)
    ;;
  *)
    echo "Unknown selected protocol: ${selected_protocol}" >&2
    exit 2
    ;;
esac

"${python_bin}" experiments/reviewer/run_reviewer_experiments.py \
  --output-dir estudo_rebeca/reviewer_experiments_causal_v4_refit

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro --asset-rank 5 --phase1-workers 1 --final-restarts 1 \
  --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_hydro

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources solar --asset-rank 5 --phase1-workers 1 --final-restarts 1 \
  --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_solar

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro --asset-rank 1 --conditions raw --seeds 11 23 37 \
  --phase1-workers 1 --final-restarts 1 --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_hydro_r1

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro --asset-rank 3 --conditions raw --seeds 11 23 37 \
  --phase1-workers 1 --final-restarts 1 --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_hydro_r3

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources solar --asset-rank 1 --conditions raw --seeds 11 23 37 \
  --phase1-workers 1 --final-restarts 1 --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_solar_r1

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources solar --asset-rank 3 --conditions raw --seeds 11 23 37 \
  --phase1-workers 1 --final-restarts 1 --include-warm-start --warm-start-only \
  "${dtarts_protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_solar_r3

"${python_bin}" experiments/reviewer/summarize_reviewer_experiments.py \
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v4_refit
