# Leakage-safe reviewer experiments

Run commands from the repository root. The scripts use `estudo_rebeca/` for local datasets, environments and run outputs. Historical protocols record code paths and hashes. Use the original revision to reproduce a frozen run.

Some historical runners import `foreblocks.core.evaluation.causal_forecasting`, which is absent from this checkout. They require that original implementation. The separate ForeNAS benchmarks live in [benchmarks/forenas](../../benchmarks/forenas/).

## Prospective Solar H10 single-network redesign

The inspected Solar H10 ensemble is retained as the original reported
procedure. Its poor second member motivates a prospective redesign; the
previously inspected external period is development evidence for this change.
`experiments/reviewer/prepare_solar_single_run_protocol.py` ranks the existing complete
searches by final chronological-validation loss only. Seed 11 ranks first
(0.0252315684 versus 0.0445093805 for seed 23). The candidate procedure uses
one network, with no seed averaging or anchor mixture.

The prospective protocol was recorded in
`estudo_rebeca/reviewer_solar_h10_single_run_development/prospective_protocol.json`
for the 30-day observation block from 2026-10-27 through 2026-11-25, using the
existing ONS timestamp convention. Its SHA-256 is
`b01b386e71262a084d8a191913bea6e3ef9ff184a9c6e564d3e7daa456f51e12`.
The protocol fixes GPU 0, search settings, seed 11, raw targets, the five
fixed baselines, and the paired test. It is awaiting data and execution;
it is not a completed confirmation result or a saved model checkpoint.
Repeating the full deterministic seed-11 training procedure on the
pre-confirmation development data is required before scoring the new block.
All outcomes must be reported, including numerical failure or negative skill.

The selector never loads prediction arrays or uses external MAE to rank
seeds. Tests verify that arbitrary changes to recorded external MAE leave
selection unchanged. The old paper tables must not be replaced by results
from this redesign on the already inspected period.

```bash
PYTHONPATH=src:experiments/reviewer estudo_rebeca/.venv/bin/python -m pytest -q \
  tests/experiments/reviewer/test_solar_single_run_protocol.py
```

## Existing experiment workflow

The reviewer experiment suite evaluates hourly ONS generation from 2025-01-01
through 2025-11-30. It uses raw MW targets, a 50-hour look-back, forecast
horizons 5/10/15, chronological 70/15/15 observation-time boundaries, and
purged boundary windows. Seeds are `11 23 37 53 71`.

Run the fixed-model, filter-sensitivity, and six-asset panel:

```bash
MPLCONFIGDIR=/tmp/foreblocks-mpl PYTHONPATH=src \
  estudo_rebeca/.venv/bin/python experiments/reviewer/run_reviewer_experiments.py \
  --output-dir estudo_rebeca/reviewer_experiments_causal_v4_refit
```

Run the DTARTS matrix on one CUDA device. Candidate evaluation is serial to
avoid shared-RNG races. Final training fine-tunes the searched weights with a
separate, predeclared shuffle seed. A validation-only protocol experiment
found similar final validation losses for the warm start and three scratch
initializations; warm start was frozen for production to avoid a four-way
selection advantage and reduce initialization variance. The held-out loader
is not passed to search or final training and is evaluated once after the
protocol is frozen. Validation selects the architecture and epoch count; the
fixed architecture is then refit for exactly that count on train plus
validation before the one held-out evaluation, matching the data available to
the refitted Ridge baseline:

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/foreblocks-mpl PYTHONPATH=src \
  estudo_rebeca/.venv/bin/python experiments/reviewer/run_reviewer_dtarts.py \
  --sources hydro --phase1-workers 1 --warm-start-only \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_hydro

CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/foreblocks-mpl PYTHONPATH=src \
  estudo_rebeca/.venv/bin/python experiments/reviewer/run_reviewer_dtarts.py \
  --sources solar --phase1-workers 1 --warm-start-only \
  --output-dir estudo_rebeca/reviewer_dtarts_confirmatory_solar
```

Each DTARTS run checkpoints `result.json` and `predictions.npz`; rerunning the
same command resumes completed runs whose phase-1 worker and final-restart
settings match. Early-stopping patience spans the OneCycle warm-up and five
additional validation epochs, preventing termination before peak learning
rate.
PyTorch 2.12.1 has no deterministic CUDA backward implementation for native
one-dimensional linear interpolation. The search-space resize operation is
therefore expressed as an equivalent interpolation matrix multiplication.
Confirmatory runs enable strict deterministic algorithms and fail on an
unsupported kernel. An identical-seed end-to-end GPU smoke repeat produced
the same discrete architecture and bitwise-identical predictions; independent
seed dispersion is still reported.

Search-protocol changes are selected with a nested chronological gate rather
than on the final test or on the same validation block used for checkpoints.
`experiments/reviewer/run_reviewer_protocol_gate.sh` uses the first 85% of observations:
55% for fitting, 15% for inner selection, and 15% for outer protocol
evaluation. The last 15% remains excluded. The gate compares early-halving
and full-finalist schedules on hydro and solar with seeds 11 and 23. The
predeclared rule adopts full-finalist training only if its mean relative outer
MAE improvement is at least 2% and it wins at least three of the four paired
runs; otherwise the lower-cost ASHA schedule is retained. Apply the rule with
`experiments/reviewer/summarize_reviewer_protocol_gate.py`.

The protocol search is capped in advance. The same nested outer block is also
evaluated by persistence, seasonal naive, Ridge, MLP, and TCN in
`reviewer_protocol_gate_baselines`. If neither 50-candidate schedule has
positive mean skill versus the best fixed benchmark for each source, run
exactly one fallback with `experiments/reviewer/run_reviewer_protocol_fallback.sh`: 10
candidates, five promoted and fully trained. This tests the specific
hypothesis that noisy zero-cost ranking over a larger pool creates a
winner's-curse screening error. Adopt the fallback only if it improves mean
outer MAE by at least 2% over the better 50-candidate schedule and wins at
least three of four paired runs. No further protocol variants are selected on
the outer block.

After the $H=5$ protocol is selected, the chosen schedule is evaluated at
$H=10$ and $H=15$ by `run_reviewer_selected_validation.sh`. The confirmatory
test matrix is fail-closed: it starts only if DTARTS has positive mean-seed MAE
skill against the strongest fixed comparator in every one of the six
source--horizon cells. `run_reviewer_followup.sh` enforces this criterion and
does not access the final test when validation fails.

The cross-asset extension runs raw-input DTARTS with seeds 11, 23, and 37 for
asset ranks 1 and 3. Repeat the DTARTS command with, for example,
`--sources hydro --asset-rank 1 --conditions raw --seeds 11 23 37` and output
directory `estudo_rebeca/reviewer_dtarts_confirmatory_hydro_r1`; use the
analogous confirmatory `hydro_r3`, `solar_r1`, and `solar_r3` directories. Rank 5 is the
primary five-seed raw/causal-input experiment above.

After the two 30-run primary directories and four nine-run cross-asset
directories are complete, consolidate results:

```bash
MPLCONFIGDIR=/tmp/foreblocks-mpl PYTHONPATH=src:experiments/reviewer \
  estudo_rebeca/.venv/bin/python experiments/reviewer/summarize_reviewer_experiments.py
```

The consolidator writes confidence intervals, filter deltas, paired
Diebold--Mariano tests, runtime tables, and the LaTeX fragment used by the
revised manuscript to `estudo_rebeca/reviewer_analysis/`. It reports both the
expected single-search loss and a predeclared operational ensemble obtained by
averaging the five DTARTS predictions. Ensemble comparisons against MLP and
TCN use the corresponding five-model ensembles rather than single models.

Validation:

```bash
MPLCONFIGDIR=/tmp/foreblocks-mpl PYTHONPATH=src \
  estudo_rebeca/.venv/bin/python -m pytest -q \
  tests/experiments/reviewer/test_causal_forecasting.py
```
