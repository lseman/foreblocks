Reduced target-training-history transfer experiment

Protocol: protocol.txt (frozen before training).
Runner: run.py. It creates run1 and refuses to overwrite an existing run.
Analysis: analyze_results.py. It requires a complete manifest and verifies
all 540 target records, source initialization hashes, paired scoring targets,
training counts, optimization budgets, and archived source hashes.

Use the existing local environment from the transfer-learning directory:
  /tmp/transfer-paper-repro-env/bin/python -m pytest -q reviewer_response/data_efficiency/test_protocol.py
  /tmp/transfer-paper-repro-env/bin/python reviewer_response/data_efficiency/run.py
  /tmp/transfer-paper-repro-env/bin/python reviewer_response/data_efficiency/analyze_results.py

Outputs:
  run1/manifest.json: frozen source choices, fractions, environment, code hashes.
  run1/sources/: source snapshots used by the training run.
  run1/runs.jsonl: all curves, checkpoints' hashes, budgets, timings.
  run1/*.pt: source checkpoints only; target best-checkpoint predictions are saved.
  run1/*.npz: scoring predictions, common targets, forecast origins.
  analysis/report.txt: verified result tables and limitations.
  analysis/summary.csv: MSE mean/sample SD by target, arm, fraction, budget.
  analysis/paired_comparisons.csv: paired origin-block intervals, all comparisons.
  analysis/descriptive_matching.csv: minimum tested fractions matching scratch mean.
  analysis/runs.csv: all seed-level metrics, including individual forecast leads.
  analysis/data_efficiency_{epochs,updates}.{png,pdf}: reproducible plots.

Interpret descriptive crossings with their paired intervals. Three seeds and a
previously examined scoring period do not establish general data requirements.
The fixed target selection interval and source pretraining remain additional.
