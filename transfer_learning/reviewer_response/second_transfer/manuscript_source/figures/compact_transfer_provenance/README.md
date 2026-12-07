# Transfer comparison provenance

Table `tab:compact-transfer` uses all 27 target runs (three targets, three strategies, three seeds), plus 12 source fits. All 39 saved checkpoints independently reproduced scoring predictions and selection scores. `summary.csv` gives sample standard deviations. `paired_intervals.csv` retains all dependence-aware interval results, including intervals crossing zero. `runs.csv` includes source and target time; total time amortizes each source within its selection strategy.

Model: full anchored MSConv, identical to the proposed forecaster. Protocol frozen before training in `protocol.md`; data and source hashes are recorded in `manifest.json`. Graph fitting interval, calendar alignment and upstream preprocessing provenance remain unverified. Do not interpret these saved-array scores as errors in metres or an independent validation of causal discovery.

Local executable artifacts: `reviewer_response/compact_transfer/run.py`, `test_run.py`, `analyze.py`, and `run1/` containing immutable source states, target states, predictions and epoch logs. The prediction plots and layer-change assets outside this directory are not evidence for this table and are not included in the transfer section.

`source_snapshots/` preserves the experiment runner, native-model adapter, materialized multiscale head, forecasting module, analysis implementation and behavior checks. These are snapshots for inspection; their imports retain the original workspace layout. `training_runs.jsonl` preserves every epoch curve and source/target state hash. Native checkpoints and per-origin prediction arrays remain in the local `run1/` directory.
