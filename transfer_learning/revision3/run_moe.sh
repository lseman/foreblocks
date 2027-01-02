#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ../revision2/env.sh
mkdir -p ../outputs/moe
for mode in train expand raw; do
    set --
    if [ "$mode" = expand ]; then set -- --expand; fi
    if [ "$mode" = raw ]; then set -- --expand --raw; fi
    printf '%s\n' 01 04 07 10 | xargs -P4 -n1 "$PY" ridge_moe.py "$@"
done
"$PY" moe_report.py
"$PY" moe_checks.py > ../outputs/moe/checks.log
