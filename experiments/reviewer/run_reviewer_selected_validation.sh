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
summary=estudo_rebeca/reviewer_protocol_gate_summary.json
selected_protocol=$("${python_bin}" -c \
  "import json; print(json.load(open('${summary}'))['selected_schedule'])")

case "${selected_protocol}" in
  asha)
    protocol_args=(--phase3-rung-epochs 2 4 8)
    ;;
  full_finalists)
    protocol_args=(--phase3-rung-epochs 32)
    ;;
  full10)
    protocol_args=(--num-candidates 10 --top-k 5 --phase3-rung-epochs 32)
    ;;
  *)
    echo "Unknown selected protocol: ${selected_protocol}" >&2
    exit 2
    ;;
esac

"${python_bin}" experiments/reviewer/run_reviewer_experiments.py \
  --sources hydro solar \
  --asset-ranks 5 \
  --horizons 5 10 15 \
  --conditions raw \
  --seeds 11 23 \
  --skip-filter-sensitivity \
  --protocol-evaluation \
  --output-dir estudo_rebeca/reviewer_protocol_gate_baselines_all

"${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro solar \
  --asset-rank 5 \
  --horizons 10 15 \
  --conditions raw \
  --seeds 11 23 \
  --phase1-workers 1 \
  --final-restarts 1 \
  --include-warm-start \
  --warm-start-only \
  --protocol-evaluation \
  --panel-dir estudo_rebeca/reviewer_experiments_causal_v3_gpu \
  "${protocol_args[@]}" \
  --output-dir estudo_rebeca/reviewer_protocol_gate_selected_horizons

"${python_bin}" experiments/reviewer/validate_reviewer_selected_horizons.py
