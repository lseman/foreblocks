#!/usr/bin/env bash
set -euo pipefail

cd /data/dev/foreblocks

export PYTHONPATH=src:scripts
python_bin=/data/dev/foreblocks/estudo_rebeca/.venv/bin/python
matrix_root=estudo_rebeca/reviewer_dtarts_hardnorm_development_gpu0
report_root=estudo_rebeca/reviewer_hardnorm_residual_development

"${python_bin}" scripts/evaluate_benchmark_anchored_ensemble.py \
  --asset-ranks 5 \
  --panel-dir estudo_rebeca/reviewer_protocol_gate_baselines_all \
  --h5-dir "${matrix_root}" \
  --other-horizons-dir "${matrix_root}" \
  --candidate-weights 0.25 0.5 0.75 1.0 \
  --output-dir "${report_root}"

scripts/run_hardnorm_determinism_repeat.sh

"${python_bin}" scripts/freeze_untouched_confirmation_protocol.py \
  --development-report "${report_root}/report.json" \
  --output estudo_rebeca/reviewer_untouched_confirmation/frozen_protocol.json
