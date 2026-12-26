#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export PYTHONPATH=src:experiments/reviewer
export MPLCONFIGDIR=/tmp/foreblocks-mpl

python_bin="$PWD/estudo_rebeca/.venv/bin/python"
summary=estudo_rebeca/reviewer_protocol_gate_summary.json

"${python_bin}" experiments/reviewer/summarize_reviewer_protocol_gate.py
fallback_required=$("${python_bin}" -c \
  "import json; print(str(json.load(open('${summary}'))['fallback_required']).lower())")

if [[ "${fallback_required}" == "true" ]]; then
  experiments/reviewer/run_reviewer_protocol_fallback.sh
  "${python_bin}" experiments/reviewer/summarize_reviewer_protocol_gate.py
fi

selected_skill=$("${python_bin}" -c \
  "import json; d=json.load(open('${summary}')); s=d['selected_schedule']; print(d['fallback']['mean_mae_skill_vs_best_fixed_benchmark'] if s == 'full10' else d['mean_mae_skill_vs_best_fixed_benchmark'][s])")
"${python_bin}" -c \
  "import sys; skill=float('${selected_skill}'); print(f'selected validation skill vs strongest fixed benchmark: {skill:.6f}'); sys.exit(0 if skill > 0.0 else 3)"

experiments/reviewer/run_reviewer_selected_validation.sh
experiments/reviewer/run_reviewer_gpu_matrix.sh
