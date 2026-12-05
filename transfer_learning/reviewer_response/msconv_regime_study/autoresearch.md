# Frozen MSConv regime-benefit investigation — 5 December 2026

## Question and scope
Does the frozen five-scale, mixer-enabled, last-level-residual MSConv model add
benefit over a matched RevIN + centered Transformer, particularly in difficult
periods? Acceptance cannot be guaranteed; negative findings must be retained.
The hypothesis arose after observing a gain concentrated in the third quarter of
the existing inspected validation interval. This is not an independent preregistration.
This contract precedes the new regime calculations and new rolling-origin runs.
No model, threshold, seed, checkpoint policy or reporting subset will be selected
for favorable scores. No ensemble or deployment-time regime switch is introduced.

## Fixed analyses
- Primary difficult regime: realized five-lead persistence MSE above the 75th
  percentile of TRAINING-window persistence MSE. This is retrospective and uses
  outcomes only to describe difficulty, never to issue or select a forecast.
- Secondary forecast-origin observables: standard deviation of the 49 lookback
  increments, absolute lookback endpoint change, and absolute last increment.
  Each high regime exceeds its training-window 75th percentile. Complements and
  all origins are reported too. Thresholds are not fitted to scoring performance.
- Report MSE, MAE, all five leads, aggregate leads 2–5, paired seed wins, regime
  counts, contiguous episodes, and each fold. No claim of independent episodes.
- Preserve original ten-seed validation analysis as exploratory context.

## Temporal robustness experiment
Saved Salto do Facão array; 50-observation lookback, five-observation horizon.
Three fixed expanding origins (fractions refer to the 6,960 stride-one windows):
1. training [0,40%), checkpoint selection [40%,50%), scoring [50%,60%).
2. training [0,60%), checkpoint selection [60%,70%), scoring [70%,80%).
3. training [0,80%), checkpoint selection [80%,90%), scoring [90%,100%).
Remove the first four origins from checkpoint-selection and scoring segments so
future-target timestamps do not overlap across adjacent roles. Inputs may use
available historical observations. Outer scoring is not used for checkpoints.
All score segments are disjoint. Saved-array preprocessing/date provenance remains
unverified and data have been available in previous development: these are temporal
robustness checks, NOT untouched raw-data tests or physical-unit results.

Arms: frozen proposed MSConv; centered no-MSConv; same centered pyramid with learned
FFT filters disabled (mechanism control, no change to fusion or mixer).
Seeds 22100–22109 in every fold, paired initial backbones and minibatch seeds.
Twenty epochs, batch512, AdamW(0.001, weight_decay=0), lowest inner-validation MSE.
Materialize parameters before optimizer creation. Standard float32 inference.
Retain all 90 runs, selected weights, curves, split indices, thresholds, predictions,
data/source hashes and failures. No architecture search in this investigation.

## Uncertainty and interpretation
Use paired seed + circular origin-block bootstrap within each fold, preserving
all leads, arm pairing, and regime masks. Primary block length72, sensitivity24/168;
2,000 draws. For pooled effects resample the same seeds across folds and independent
origin blocks within folds; do not present three folds as an independent population.
Report conditional percentile intervals; these do not adjust for earlier adaptive
model development. All-origin and primary high-difficulty effects are the two primary
contrasts (MSConv minus centered no-MSConv). For a benefit claim require an interval
entirely below zero at all three block lengths and the same mean direction in at
least two of three folds. Treat regime/lead/mechanism contrasts as exploratory;
report all rather than choose the most favorable. This is a reporting gate, not a
power guarantee or a formal correction for the entire research history.

## Deliverables
Reproducible code, complete results/figures and a source-backed decision log.
Update local manuscript and reviewer responses with measured findings and limits;
build and visually inspect the PDF. Do not push or send external messages.

Before inspecting the new outer scores, add a conservative reporting check:
report 97.5% intervals for the two primary contrasts as a Bonferroni sensitivity
check, alongside the planned 95% intervals. Any positive primary claim must also
pass this check. Secondary contrasts remain exploratory.
