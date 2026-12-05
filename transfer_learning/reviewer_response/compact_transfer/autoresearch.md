# Compact transfer source comparison

Frozen before model training: current proposed model, existing three targets,
three paired seeds 30100--30102, and exactly three target arms: scratch, transfer
from declared graph mother S.DO FACÃO, and transfer from the highest absolute
training-prefix Pearson-correlation source for each target. No architecture search,
random-source campaign, target expansion or data-efficiency grid.

Data: saved arrays of length7014; candidates are finite, nonconstant equal-length
series excluding all three target reservoirs. Correlation uses only raw array
indices before int(.64*7014)=4488. A deterministic alphabetical tie-break is used.
The graph source is fixed to the manuscript's declared mother; saved graph files
lack fitting-interval metadata. This comparison does not certify training-only
causal graph discovery or calendar alignment. Raw timestamps/preprocessing
provenance remain unavailable. No physical-unit or untouched-data claim.

For this transfer experiment use explicit chronological raw-observation boundaries:
train <4488, selection [4488,5611), score >=5611. A complete five-target window
must fit its role. Lookback50 may use preceding observed values. Training,
selection and scoring TARGET timestamps are disjoint. This is the transfer-specific
protocol; the single-reservoir matched ablation uses its separately stated split.

Architecture: proposed native single_model.build_model; width256, patch16/stride8,
five spectral scales, enabled mixer, RevIN, last-level centering/restoration,
one encoder/decoder layer, standard attention/RMSNorm/SwiGLU. No target tokens.
All parameters are materialized before AdamW(0.001, weight_decay0) construction.
Batch512; source pretraining20 epochs and target training20 epochs per arm.
Select minimum selection-MSE checkpoint, checked every epoch; scoring is not used.
All sources have identical initial model weights per seed. Target minibatch/RNG
seeds match across arms. Reset optimizer and independently reload the immutable
source snapshot for EACH target. No target-to-target carryover and no ensemble.

Pretrain each distinct source once per seed (4 sources ×3 =12), then fit three
arms ×3 targets ×3 seeds =27 target runs. Preserve all39 fits, curves, source and
initial-target hashes, checkpoints and predictions. Collect synchronized training
seconds, selected epoch and convergence toward the scratch selection score.
Record source-pretraining time separately; amortize by the number of targets
using that source within a selector when computing total per-target cost.

Deliverable: one compact per-target MSE mean/sample-SD table, source identities,
paired differences/seed wins and dependency-aware interval sensitivity from saved
predictions. Three seeds do not support a broad significance/generalization claim.
Use all targets and runs, including neutral/negative results. Update local manuscript
and the original reviewer document only after scoring and verification. Keep paper
self-contained and response text in Docs only.
