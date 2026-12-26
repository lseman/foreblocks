#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

venv_python="estudo_rebeca/.venv/bin/python"
completed_manifest="estudo_rebeca/reviewer_anchor_confirmatory_dtarts/manifest.json"
while ! grep -q '"completed": true' "$completed_manifest" 2>/dev/null; do
  sleep 30
done

# This command is the last development-only operation. It writes and hashes the
# frozen protocol before any post-November outcome file is downloaded or read.
if [[ ! -f estudo_rebeca/reviewer_causal_gate_development/frozen_protocol.json ]]; then
  PYTHONPATH=src:experiments/reviewer MPLCONFIGDIR=/tmp/foreblocks-mpl "$venv_python" \
    experiments/reviewer/select_causal_anchor_gate.py
fi

if [[ ! -f estudo_rebeca/ons_confirmation_2025-12_2026-09/provenance.json ]]; then
  PYTHONPATH=src:experiments/reviewer "$venv_python" \
    experiments/reviewer/fetch_ons_confirmation_data.py
fi

panel_root="estudo_rebeca/ons_confirmation_2025-12_2026-09"
hydro_path="$panel_root/hydro_combined.parquet"
solar_path="$panel_root/solar_combined.parquet"

if ! grep -q '"completed": true' \
  estudo_rebeca/reviewer_new_period_baselines/manifest.json 2>/dev/null; then
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:experiments/reviewer MPLCONFIGDIR=/tmp/foreblocks-mpl \
    "$venv_python" experiments/reviewer/run_reviewer_experiments.py \
    --sources hydro solar \
    --asset-ranks 5 \
    --horizons 5 10 15 \
    --lookback 50 \
    --seeds 11 23 \
    --filter-trials 1 \
    --skip-filter-sensitivity \
    --models persistence seasonal_naive ridge mlp tcn \
    --conditions raw \
    --hydro-path "$hydro_path" \
    --solar-path "$solar_path" \
    --confirmation-start 2025-12-01T00:00:00 \
    --output-dir estudo_rebeca/reviewer_new_period_baselines
fi

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:experiments/reviewer MPLCONFIGDIR=/tmp/foreblocks-mpl \
  "$venv_python" experiments/reviewer/run_reviewer_dtarts.py \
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
  --nonfinite-policy archive \
  --hydro-path "$hydro_path" \
  --solar-path "$solar_path" \
  --confirmation-start 2025-12-01T00:00:00 \
  --panel-dir estudo_rebeca/reviewer_new_period_baselines \
  --output-dir estudo_rebeca/reviewer_new_period_dtarts

PYTHONPATH=src:experiments/reviewer "$venv_python" \
  experiments/reviewer/evaluate_new_period_confirmation.py
