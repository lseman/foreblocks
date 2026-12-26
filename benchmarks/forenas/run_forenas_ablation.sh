#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 )); then
    echo "Usage: $0 OUTPUT_DIR [benchmark options]" >&2
    exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
output_dir=$1
shift

export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MPLBACKEND=${MPLBACKEND:-Agg}
mkdir -p "$output_dir"

for arm in control fair screening latency memory; do
    fair=--no-fair-weight-sampling
    screening=1
    latency=0
    memory=0
    case "$arm" in
        fair) fair=--fair-weight-sampling ;;
        screening) screening=3 ;;
        latency) latency=0.02 ;;
        memory) memory=0.02 ;;
    esac
    "${PYTHON:-python}" -u "$repo/benchmarks/forenas/benchmark_forenas.py" --method forenas \
        --search-budget-seconds 2 --search-val-batches 4 --search-batches 16 \
        --reference-genotypes 3 --reference-epochs 8 --reference-cache "$output_dir/.references" \
        "$@" "$fair" --screening-refinement-batches "$screening" \
        --latency-weight "$latency" --memory-weight "$memory" \
        --output "$output_dir/$arm.json" > "$output_dir/$arm.log" 2>&1
    echo "$arm complete"
done
