# ForeNAS fixed-architecture cutoff trial

## Protocol

This paired experiment compares three rules for the last screening slot
before resumable DARTS. The control ranks four candidate pools by a single
zero-cost batch and promotes three. The proxy rule reevaluates the two
pools immediately around that cutoff on three shared validation batches.
The fixed rule derives one exact genotype per contender, initializes it
afresh, fits four shared training batches, and ranks the two by loss on
four shared validation batches. The candidate supernetwork is used for
later training, so the fixed trial's fitted weights do not carry forward.

All rules use the Phase 1 training configuration and mixed-model
validation scores at the subsequent rungs. Both reevaluation arms use the
same two-candidate window regardless of score gap. ETTh1 and Electricity
use the second chronological origin from the earlier ablation, seeds 17
and 29, and forecast horizons 12 and 24. The per-dataset targets are
2.5 and 3.0 seconds on one RTX 5090. Timing probes adjust the model
training batch cap while holding validation and final-training budgets
fixed. Each comparison includes cases within 15% of target for both arms.

The reference ranks pools by the best validation Smooth L1 loss of three
distinct exact genotypes independently trained per pool. Final recall
compares the two finalists with the reference top two. Winner retention
checks whether either finalist belongs to the top reference pool.
Reference loss regret measures the validation-loss gap between the best
reference pool and the best reference pool retained. Test MSE and MAE are
in training-standardized units. Paired deltas compare each arm with
the control on the same seed, origin, and horizon.

## ETTh1

| Rule | Matched pairs | Final recall | Paired Δ recall | Winner retention | Reference loss regret | Paired Δ test MSE | Paired Δ test MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 4/4 | 0.5 ± 0.408 | 0 ± 0 | 0.25 ± 0.5 | 0.0001145 ± 0.000118 | 0 ± 0 | 0 ± 0 |
| proxy | 4/4 | 0.5 ± 0.408 | 0 ± 0.408 | 0.5 ± 0.577 | 6.808e-05 ± 0.000117 | 0.04318 ± 0.0714 | 0.009569 ± 0.0189 |
| fixed | 4/4 | 0.5 ± 0.408 | 0 ± 0.408 | 0.25 ± 0.5 | 5.772e-05 ± 8.63e-05 | 0.04937 ± 0.0351 | 0.0119 ± 0.009 |

The fixed trial changed one screening slot in two of four cases. Mean final
recall and winner retention matched the control. Reference regret fell,
while held-out test MSE and MAE rose. The proxy also raised test error.

[Raw ETTh1 records](etth1)

## Electricity

| Rule | Matched pairs | Final recall | Paired Δ recall | Winner retention | Reference loss regret | Paired Δ test MSE | Paired Δ test MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 4/4 | 0.625 ± 0.479 | 0 ± 0 | 0.5 ± 0.577 | 0.0001525 ± 0.000293 | 0 ± 0 | 0 ± 0 |
| proxy | 4/4 | 0.625 ± 0.25 | 0 ± 0.408 | 1 ± 0 | 0 ± 0 | -0.03739 ± 0.0103 | -0.009109 ± 0.00225 |
| fixed | 4/4 | 0.75 ± 0.289 | 0.125 ± 0.479 | 1 ± 0 | 0 ± 0 | -0.04709 ± 0.0244 | -0.01112 ± 0.00513 |

The fixed trial increased mean final recall from 0.625 to 0.750.
Both reassessment rules retained the reference winner in all four cases,
versus two cases for the control. The fixed trial lowered test MSE by
0.0471 and MAE by 0.0111 on average. The proxy improved test error too,
with smaller average reductions in this panel.

[Raw Electricity records](electricity)

## Decision

Keep one-batch screening as the general reference. The fixed trial is
promising on Electricity and carried a test-error cost on ETTh1. Use
`screening_fixed_trial_batches=4` to enable it in
`trainer.multi_fidelity_search`. The default is zero. The experiment
tests four paired cases per dataset on one GPU and one rolling origin.
The result supports testing other origins before adopting a
dataset-specific rule.

All 24 completed runs were within the timing tolerance. Each arm used
identical reference fits within each case. An initial CUDA smoke exposed
CPU operators in the rebuilt genotype. The trial now moves the complete
fixed model to the search device. Failed runs from before that fix were
excluded and rerun.

## Reproduce

```sh
PYTHON=.venv/bin/python bash benchmarks/forenas/run_forenas_cutoff.sh /path/to/ETTh1.csv etth1 2.5 /tmp/cutoff-etth1
PYTHON=.venv/bin/python bash benchmarks/forenas/run_forenas_cutoff.sh /path/to/electricity.zip electricity 3 /tmp/cutoff-electricity
.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py --cutoff /tmp/cutoff-etth1
.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py --cutoff /tmp/cutoff-electricity
```

[Dataset inputs and rolling-origin preprocessing](../forenas-ablation/README.md)
