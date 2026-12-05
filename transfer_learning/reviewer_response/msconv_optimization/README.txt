Later work in ../single_model_goal/ achieved0.006748 matched mean validation
MSE with one model per run; the ensemble recipe below is an older experiment.

MSConv training improvements — current /data/dev/foreblocks API

What changed in the library

MultiScaleConvHead now accepts seq_len=50. This constructs the spectral and
fusion parameters before optimizer creation, instead of creating them on the
first forward pass. Fixed-length heads reject an unexpected input length rather
than silently replacing optimized weights. The default lazy path is retained
for compatibility. An empty nonpersistent buffer also preserves explicit dtype
when lazy submodules are created after model.double().

Use before creating Trainer/AdamW:

  head = MultiScaleConvHead(feature_dim=1, seq_len=50,
                           num_scales=5, use_channel_mixer=True)

The diagnostic found 13 active MSConv parameters with gradients but absent from
the original optimizer. Another 16 unselected refinement parameters were absent
too. The single-feature MLP mixer learns an input-independent correction because
LayerNorm over one scalar eliminates its input variation. This was measured;
however, replacing it with a convolution did not improve confirmation accuracy.
Existing architecture defaults have therefore not been changed.

Measured results

Source: S.DO FACÃO, same saved preprocessed series. L50/H5, batch512,
d_model256, patch16/8, AdamW lr0.001, weight_decay0, original 80/20 windows.
Selection/scoring removes the first four validation origins so that their
targets no longer overlap training labels. These are validation errors, not an
untouched test or verified physical-unit evaluation.

First experiment: optimizer-scope correction and existing head choices.
The matched optimizer pair had identical complete initial weights and training
RNG, with only optimizer coverage changing. Five confirmation seeds showed
0.01265262 vs0.01258608 final-epoch MSE: negligible accuracy benefit from this
correctness fix alone. Keep the fix, but do not claim a large standalone gain.

Second experiment: fixed 20-epoch budget, validation every epoch, restore the
best checkpoint. Fresh confirmation seeds3000..3004, same five-scale MLP head:

  final epoch, mean over seeds:       0.01115176
  best checkpoint, mean over seeds:   0.00863830   (22.5% lower)
  all-five-checkpoint ensemble:       0.00772915   (10.5% below mean single model)

The ensemble uses every confirmation seed with equal weight; no seed selection.
It costs roughly five model evaluations per forecast. Matching the saved
predictions after model/checkpoint reload was verified at float32 inference.

The four-scale convolutional alternative looked best in screening but had
mean confirmation MSE0.00887754 vs0.00863830 for the existing head. Identity-start
fusion and other configurations are retained in the run logs as negative or
unconfirmed experiments. Do not change the default head based on screening alone.

The matched no-MSConv control scored0.00881122 for mean best-checkpoint MSE and
0.00821554 as a five-seed ensemble. The benefit of MSConv itself is modest here;
the larger measured improvement comes from checkpoint selection and ensembling.
No statistical-significance or unseen-data improvement claim is established.

Run the validated training recipe

From /data/dev/foreblocks/transfer_learning:

  /tmp/transfer-paper-repro-env/bin/python reviewer_response/msconv_optimization/train.py --seed 3000 --output /tmp/msconv_training_new_run

This preserves the current reproduction model, initializes all lazy parameters
before the optimizer, checks optimizer coverage, trains20 epochs, scores the
purged validation windows after every epoch and writes the best checkpoint,
predictions, learning curve and result.json. Supply a new output directory.
The main source of the training callback is identity_study.py (Checkpoint).

Saved checkpoint ensemble

  /tmp/transfer-paper-repro-env/bin/python reviewer_response/msconv_optimization/predict.py --verify

predict.py exposes predict(checkpoint_paths, windows) for finite [N,50,1]
preprocessed windows. Default float32 inference matches the scored checkpoints;
mixed precision is an explicit optional setting. The five verified checkpoints
are identity_run1/confirmation_optimizer_ready_3000.pt through3004.pt.

Evidence and reproducibility

- diagnosis.json: optimizer and scalar-mixer checks.
- run2/: all33 screen trials plus10 optimizer-pair confirmation trials;
  manifests, JSONL, metrics, predictions, weights and paired results.
- identity_run1/: all21 second-screen and15 confirmation trials, checkpoint
  curves, per-horizon errors, weights, predictions and summaries.
- identity_run1/optimizer_ready_ensemble.npz: reloaded ensemble predictions.
- autoresearch.md and autoresearch.sh: bounded first experiment contract/runner.
- The initial run1 failed because an attention proxy could not be deep-copied.
  run2 reconstructs identically seeded models instead; paired hashes verify
  identical complete starting weights for the optimizer-scope controls.

Library regression checks:46 tests passed across MSConv, head composition and
trainer modernization. Targeted Ruff checks passed. The original notebook and
paper reproduction results were not overwritten. Pre-existing parent repository
changes were preserved. An untouched, timestamped test evaluation remains the
next step before claiming generalization or updating the paper's results.
