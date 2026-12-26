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
development_report=estudo_rebeca/reviewer_hardnorm_residual_development/report.json
confirmation_root=estudo_rebeca/reviewer_untouched_confirmation
frozen_protocol="${confirmation_root}/frozen_protocol.json"
data_root="${confirmation_root}/data"
baseline_root="${confirmation_root}/baselines"
dtarts_root="${confirmation_root}/dtarts"
evaluation_root="${confirmation_root}/evaluation"

"${python_bin}" experiments/reviewer/freeze_untouched_confirmation_protocol.py \
  --development-report "${development_report}" \
  --output "${frozen_protocol}"

# Assembly occurs only after the development report has frozen the anchor
# identities, seeds, and global correction weight.
"${python_bin}" experiments/reviewer/assemble_untouched_confirmation_assets.py \
  --output-dir "${data_root}"

"${python_bin}" experiments/reviewer/run_reviewer_experiments.py \
  --sources hydro solar \
  --asset-ranks 1 3 \
  --horizons 5 10 15 \
  --conditions raw \
  --seeds 11 23 \
  --skip-filter-sensitivity \
  --confirmation-start 2025-12-01 \
  --hydro-path "${data_root}/hydro_combined.parquet" \
  --solar-path "${data_root}/solar_combined.parquet" \
  --output-dir "${baseline_root}"

for asset_rank in 1 3; do
  "${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
    --sources hydro solar \
    --asset-rank "${asset_rank}" \
    --horizons 5 10 15 \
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
    --nonfinite-policy error \
    --confirmation-start 2025-12-01 \
    --hydro-path "${data_root}/hydro_combined.parquet" \
    --solar-path "${data_root}/solar_combined.parquet" \
    --panel-dir "${baseline_root}" \
    --output-dir "${dtarts_root}"
done

"${python_bin}" experiments/reviewer/evaluate_benchmark_anchored_ensemble.py \
  --asset-ranks 1 3 \
  --panel-dir "${baseline_root}" \
  --h5-dir "${dtarts_root}" \
  --other-horizons-dir "${dtarts_root}" \
  --frozen-plan "${frozen_protocol}" \
  --output-dir "${evaluation_root}"
