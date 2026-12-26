# Forecasting baseline audit

For the new reference implementations, see [paper architectures and verified results](paper.md). The comparisons below describe the original Foreblocks variants.

See the [Time-Series-Library comparison](tslib.md) for matched-weight checks, upstream runs and differences between architectures.
Foreblocks covers linear decomposition (DLinear), residual MLPs (N-BEATS,
N-HiTS), patch and variable attention (PatchTST, iTransformer), multiscale
mixing (TimeMixer), periodic modeling (TimesNet), and exogenous forecasting
(TimeXer, TFT, NBEATSx). These are local implementations with distinct
defaults. A model name alone cannot establish paper parity or accuracy.

[N-HiTS](https://arxiv.org/abs/2201.12886) uses multirate pooling, coarse-to-fine
interpolation and residual subtraction here. The implementation shares weights
across channels and interpolates both backcasts and forecasts. The benchmark
wraps univariate N-BEATS to share its weights in the same way.

## ETTh1 pilot

Run from the repository root with PyTorch and NumPy installed.

```sh
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -o /tmp/ETTh1.csv
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv
```

The script verifies the [ETDataset](https://github.com/zhouhaoyi/ETDataset)
file checksum. It uses all seven variables, 96 hourly inputs and 96 hourly
targets. Fit scaling on the first 8,640 hours only. Reserve the next 2,880
hours for validation (unused here) and score every overlapping window with
targets fully inside the next 2,880 hours. Past observations are available at
each origin. Scores are in standardized units, averaged across all variables,
origins and horizons. Lower is better.

Each learned configuration gets 300 Adam updates at 0.001, batch size 32,
with identical sampled windows per seed. The table averages seeds 0, 1 and 2
on CPU with PyTorch 2.14.0. See [individual runs](results.csv) and
[exact small model configurations](etth1.py).

| Configuration | MSE | MAE |
| --- | ---: | ---: |
| DLinear | 0.3951 | 0.4058 |
| iTransformer per variable with reversible normalization | 0.4033 | 0.4181 |
| N-HiTS | 0.4080 | 0.4202 |
| N-BEATS | 0.4715 | 0.4649 |
| iTransformer per variable | 0.4722 | 0.4670 |
| Repeat previous day | 0.5122 | 0.4333 |
| PatchTST | 0.6130 | 0.5240 |
| iTransformer pooled | 1.0610 | 0.7831 |
| Repeat last value | 1.2944 | 0.7132 |

The default pooled [iTransformer](https://arxiv.org/abs/2310.06625) head
broadcasts a single forecast across variables before optional channel mixing.
Use `output_mode="per_variable", instance_norm_time=True` to project each
variable token and restore its level and scale. Both per-variable runs were
added after inspecting the pooled result, so these comparisons are exploratory.

## Extended ETTh1 and ETTh2 comparison

Use the same split and 96-hour history on both transformers in the
[ETDataset](https://github.com/zhouhaoyi/ETDataset). This run uses 100 updates
per seed. Compare rows within this run because the pilot used 300 updates.
The [raw results](extended.csv) include MAE, MSE, and elapsed seconds including
model setup, training and scoring. Four single-thread CPU jobs ran concurrently.
Elapsed times include host contention.

```sh
for dataset in ETTh1 ETTh2; do
  curl -fL "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/$dataset.csv" -o "/tmp/$dataset.csv"
  for horizon in 24 96; do
    PYTHONPATH=src python benchmarks/baselines/etth1.py "/tmp/$dataset.csv" --extended --steps 100 --seeds 3 --horizon "$horizon"
  done
done
```

Mean standardized MSE over seeds 0, 1 and 2 follows. Deterministic statistical
forecasts run once. TimeXer receives no exogenous variables here.

| Model | ETTh1 24h | ETTh1 96h | ETTh2 24h | ETTh2 96h |
| --- | ---: | ---: | ---: | ---: |
| Repeat day | 0.4244 | 0.5122 | 0.2659 | 0.3905 |
| ETS(A,N,N) | 0.8564 | 0.9071 | 0.2176 | 0.3624 |
| DLinear | 0.3368 | 0.4070 | 0.2671 | 0.6170 |
| N-HiTS | 0.3620 | 0.4502 | 0.2132 | 0.4385 |
| TSMixer | 0.3395 | 0.4215 | 0.1952 | 0.3197 |
| TiDE | 0.3326 | 0.4117 | 0.1941 | 0.3113 |
| SOFTS | **0.3247** | **0.4022** | 0.1944 | **0.3020** |
| ModernTCN | 0.3363 | 0.4043 | **0.1927** | 0.3072 |
| PatchTST pooled | 0.6781 | 0.7101 | 0.5784 | 0.7564 |
| PatchNorm | 0.5703 | 0.6229 | 0.2383 | 0.3345 |
| PatchFlat | 0.4116 | 0.4770 | 0.2797 | 0.4324 |
| PatchFlatNorm | 0.3649 | 0.4283 | 0.2200 | 0.3191 |

### Implementation choices

Import these classes from `foreblocks.models.baselines`. Each neural model
below accepts `input_len`, `pred_len` and `in_channels` and reverses per-window
normalization on output. Inputs and forecasts use batch, time, channel order.

- [TSMixer](https://research.google/pubs/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/) alternates temporal and feature mixing.
- [TiDE](https://arxiv.org/abs/2304.08424) uses a target-only dense encoder and temporal decoder with a linear skip. No future covariates are required or accepted.
- [SOFTS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/754612bde73a8b65ad8743f1f6d8ddf6-Abstract.html) samples series during training and uses weighted aggregation for inference.
- [ModernTCN](https://proceedings.iclr.cc/paper_files/paper/2024/hash/86b1437c1e4c3b3c4debff98234a67e7-Abstract-Conference.html) uses a single stage with depthwise temporal and grouped feature and variable convolutions.
- `SeasonalNaive(pred_len, period=24)` repeats the last day. `ETS(pred_len, alpha=0.2)` uses a fixed smoothing coefficient and starts from the first observation in each window.

For PatchTST, set `output_mode="flatten", input_len=96` to keep all patch
positions and align the last patch with the newest observation. Enable
`instance_norm_time=True` to restore each channel's level and scale. Both
options together improved on either option alone in these runs. Flattening
also increases the output parameter count. Existing defaults are unchanged.

## Separate pretrained evaluation

The [zero-shot results](zero_shot.csv) use non-overlapping targets, giving
120 origins at 24 hours and 30 at 96 hours. The supervised comparison above
uses every origin. Pretraining overlap is unknown. Evaluate these tracks
separately. The GPU run used an RTX 5090. Timings exclude checkpoint loading
and include first-call warmup.

| Local checkpoint | Package used | Prediction |
| --- | --- | --- |
| [Chronos-2](https://huggingface.co/amazon/chronos-2/tree/915ec4364a8c2ad819c5cbfaf17fb092943969b0) | chronos-forecasting 3.0.0 | Joint multivariate point forecast |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch/tree/1d952420fba87f3c6dee4f240de0f1a0fbc790e3) | timesfm 3.0.2 | Channel-wise point forecast |
| [Moirai 2](https://huggingface.co/Salesforce/moirai-2.0-R-small/tree/30f43ff08c8494f4943ae1521e9d4e94a0fbb389) | uni2ts 2.0.0 | Channel-wise median |

Use a separate environment per backend because their declared Torch and
NumPy versions conflict. The local test used Torch 2.14.0 with optional
packages installed individually, outside uni2ts's declared Torch range.
The adapter imports only the selected backend. Supply a local directory
with the linked revision's config.json and model.safetensors. The command
accepts `chronos-2`, `timesfm-2.5` or `moirai-2`.

```sh
PYTHONPATH=src python benchmarks/baselines/zero_shot.py chronos-2 /path/to/chronos-2 /tmp/ETTh1.csv /tmp/ETTh2.csv
```

For direct inference, call `foreblocks.models.baselines.pretrained.load_pretrained`
with the backend name, local directory, context length, prediction length and
channel count. Pass finite floating tensors to the returned callable.
Moirai runs one series per row because uni2ts 2.0 failed to reshape the
seven-target recursive forecast at 96 hours.

## Remaining evaluation limits

Both datasets come from the same domain and frequency. These fixed-budget
runs are exploratory. Broader claims require fresh domains, multiple
frequencies and validation-only tuning. See [TFB](https://arxiv.org/abs/2403.20150)
and [GIFT-Eval](https://arxiv.org/abs/2410.10393) for evaluation designs.
