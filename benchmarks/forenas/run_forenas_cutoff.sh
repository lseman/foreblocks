#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
    echo "Usage: $0 DATA_FILE DATASET_NAME TARGET_SECONDS OUTPUT_DIR [benchmark options]" >&2
    exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
data=$1
dataset=$2
target=$3
output_dir=$4
shift 4

export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MPLBACKEND=${MPLBACKEND:-Agg}
mkdir -p "$output_dir"

for arm in control proxy fixed; do
    batches=1
    trial=0
    if [ "$arm" = proxy ]; then batches=3; fi
    if [ "$arm" = fixed ]; then trial=4; fi
    "${PYTHON:-python}" -u "$repo/benchmarks/forenas/benchmark_forenas.py" --method forenas \
        --data "$data" --dataset-name "$dataset" --origins 2 --origin-indices 1 \
        --horizons 12 24 --seeds 17 29 --no-fair-weight-sampling \
        --latency-weight 0 --memory-weight 0 --screening-refinement-batches "$batches" \
        --fixed-trial-batches "$trial" --screening-margin 1 --screening-max-per-side 1 \
        --search-budget-seconds "$target" --search-batches 40 --search-val-batches 4 \
        --final-epochs 3 --reference-genotypes 3 --reference-epochs 4 \
        --reference-cache "$output_dir/cache" --output "$output_dir/$arm.json" \
        "$@" > "$output_dir/$arm.log" 2>&1
    echo "$dataset $arm complete"
done
