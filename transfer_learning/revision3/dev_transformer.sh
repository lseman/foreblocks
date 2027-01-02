for seed in 1 2 3; do for month in 01 04 07 10; do echo "$month $seed"; done; done | xargs -P4 -n2 "$PY" transformer_dev.py "$@"
