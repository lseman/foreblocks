#!/bin/sh
set -eu
cd /data/dev/foreblocks/transfer_learning
exec /tmp/transfer-paper-repro-env/bin/python reviewer_response/single_model_goal/experiment.py "$@"
