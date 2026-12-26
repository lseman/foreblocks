#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=src:experiments/reviewer
export PYTHONUNBUFFERED=1
export TQDM_DISABLE=1
export MPLCONFIGDIR=/tmp/foreblocks-mpl

python_bin="$PWD/estudo_rebeca/.venv/bin/python"
confirmation_root=estudo_rebeca/reviewer_untouched_confirmation
data_root="${confirmation_root}/data"
baseline_root="${confirmation_root}/baselines"
dtarts_root="${confirmation_root}/dtarts"

# The hydro rank-1 H10 seed-23 cell is intentionally excluded here: its
# deterministic failure is archived under diagnostics and must not block the
# independent precommitted cells. Existing successful cells resume in place.
specifications=(
  "hydro 1 5 11 23"
  "hydro 1 10 11"
  "hydro 1 15 11 23"
  "solar 1 5 11 23"
  "solar 1 10 11 23"
  "solar 1 15 11 23"
  "hydro 3 5 11 23"
  "hydro 3 10 11 23"
  "hydro 3 15 11 23"
  "solar 3 5 11 23"
  "solar 3 10 11 23"
  "solar 3 15 11 23"
)

failures=()
for specification in "${specifications[@]}"; do
  read -r source asset_rank horizon seed_a seed_b <<<"${specification}"
  seeds=("${seed_a}")
  if [[ -n "${seed_b:-}" ]]; then
    seeds+=("${seed_b}")
  fi

  if ! "${python_bin}" experiments/reviewer/run_reviewer_dtarts.py \
    --sources "${source}" \
    --asset-rank "${asset_rank}" \
    --horizons "${horizon}" \
    --conditions raw \
    --seeds "${seeds[@]}" \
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
  then
    failures+=("${specification}")
  fi
done

if ((${#failures[@]})); then
  echo "Independent cells with frozen-protocol failures:"
  printf '  %s\n' "${failures[@]}"
  exit 1
fi

