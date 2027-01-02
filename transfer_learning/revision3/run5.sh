#!/bin/sh
set -eu
cd "$(dirname "$0")"
. ../revision2/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c FROZEN5.sha256 > ../outputs/temporal5/verification.log
for y in 2011 2012; do for m in 01 04 07 10; do echo "$y-$m-01"; done; done | xargs -P4 -n1 "$PY" temporal5.py
"$PY" temporal5_stats.py >../outputs/temporal5/stats.txt
