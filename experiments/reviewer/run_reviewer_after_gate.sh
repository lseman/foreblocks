#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

gate_unit=foreblocks-protocol-gate.service
gate_dir=estudo_rebeca/reviewer_protocol_gate_full_finalists/runs
expected_results=4

while systemctl --user is-active --quiet "${gate_unit}"; do
  sleep 30
done

completed_results=$(find "${gate_dir}" -type f -name result.json | wc -l)
if [[ "${completed_results}" -ne "${expected_results}" ]]; then
  echo "Protocol gate ended with ${completed_results}/${expected_results} complete results; follow-up will not run." >&2
  exit 4
fi

exec experiments/reviewer/run_reviewer_followup.sh
