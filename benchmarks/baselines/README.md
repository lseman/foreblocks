# Forecasting baselines

See [fixed-window models](paper.md) for the shared configuration and reference
checks and [Time-Series-Library](tslib.md) for running external models.

N-HiTS folds channels into the batch. Following [Nixtla](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nhits.py),
it subtracts full-length backcasts from reversed observations, interpolates
forecast knots, and adds forecasts to the last observation. TSMixer uses
[Google's basic LayerNorm architecture](https://github.com/google-research/google-research/blob/master/tsmixer/tsmixer_basic/models/tsmixer.py).
DLinear defaults to shared projections and replicated endpoints.

[Updated scores](updated.csv) use the first command below with seeds 0–2.
The benchmark takes seven variables from the original [ETDataset](https://github.com/zhouhaoyi/ETDataset),
standardizes them using the first 12 months, reserves four months for validation,
and scores the next four months. Each month counts as 30 days. The context
and default horizon are both 96 hours.

Run from the repository root with a local ETTh1 CSV.

```sh
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --models DLinear NHiTS TSMixer
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --extended
```

The archived pilot, extended, audit and upstream CSVs use the implementations
and flags at `0049c63`. Their scores cannot be attributed to replacement models.
See that revision for the full historical protocols.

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

## Architecture audit

The [shared configuration guide](paper.md) covers 15 models. The [THUML
checks](tslib.md) also cover DLinear and SegRNN. The following checks use
the authors' code. Run each command in a separate process from the repository
root with the trusted checkout in the indicated location.

| Source and revision | Scope of comparison |
| --- | --- |
| [N-BEATS](https://github.com/ServiceNow/N-BEATS/tree/c746a4f13ffc957487e0c3279b182c3030836053) | Generic identity basis, reversed residuals and shared interpretable blocks. Forecasts and input gradients at 7 and 24 steps. |
| [N-BEATSx](https://github.com/cchallu/nbeatsx/tree/fe116d21785fca55670d258756e7c35fcb613eca) | Linear and residual TCN bases with complete histories and temporal covariates. Static features, masks and feature filtering are outside this implementation. |
| [ModernTCN](https://github.com/luodhhh/ModernTCN/tree/56a9a2c018385cd5acef015378cae7f084d1b11c) | Single-stage forecasting, with and without the small convolution branch. Training and evaluation forecasts and gradients at 24 and 96 steps. |
| [SOFTS](https://github.com/Secilia-Cxy/SOFTS/tree/f5d35fd7c3e716b6383ce6d3cc42c131e32c3c44) | Stochastic pooling in training and weighted pooling in evaluation. Forecasts and parameter gradients with and without normalization. Upstream in-place division limits input-gradient comparison to unnormalized inputs. |
| [Google Research](https://github.com/google-research/google-research/tree/b58316bfe718ba898b4a6f332624186b17140061) | TSMixer basic with joint LayerNorm and TiDE with continuous features and scaling on or off. Forecasts and input gradients at 24 and 96 steps. The checker used tensorflow-cpu 2.19.1 and tf-keras 2.19.0. |

```sh
PYTHONPATH=src:/path/to/N-BEATS python benchmarks/baselines/verify_other.py NBEATS
PYTHONPATH=src:/path/to/nbeatsx python benchmarks/baselines/verify_other.py NBEATSx
PYTHONPATH=src:/path/to/ModernTCN/ModernTCN-Long-term-forecasting python benchmarks/baselines/verify_other.py modern
PYTHONPATH=src:/path/to/SOFTS python benchmarks/baselines/verify_other.py softs
TF_USE_LEGACY_KERAS=1 PYTHONPATH=src:/path/to/google-research python benchmarks/baselines/verify_google.py
```

N-HiTS was checked against Nixtla's blocks using three interpolation methods
and horizons 7, 24 and 96. SeasonalNaive and fixed-alpha ETS(A,N,N) have
direct numerical tests. The pretrained models above delegate to their own
libraries and were excluded from the shared-weight checks.

[Oryx](https://arxiv.org/abs/2605.28769) is a sequence backbone. Local tests
check shared projection gradients and cached decoding in attention and GDN
modes. They do not establish full paper parity. NonStationaryWrapper is a
utility for custom heads. Pass the head and ForecastConfig at construction.
The head must consume tau and delta and preserve channel order.

The corrected architectures change checkpoint layouts. Retrain or import
matching reference weights. N-BEATS dropped the old theta size, weight-sharing
and LayerNorm switches. ModernTCN and SOFTS use revised constructor options.

## Updated ETTh1 pilot

[Per-seed scores](audited.csv) use 96 input hours, 96 forecast hours, 100 Adam
updates and seeds 0–2. Model sizes and dropout differ. This is a training
smoke test with a fixed update budget.

```sh
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --models PAttn TimeFilter ModernTCN SOFTS NBEATS TiDE
```

| Model | Mean MSE | Mean MAE |
| --- | ---: | ---: |
| SOFTS | 0.4028 | 0.4173 |
| PAttn | 0.4030 | 0.4079 |
| TimeFilter | 0.4100 | 0.4152 |
| TiDE | 0.4180 | 0.4219 |
| ModernTCN | 0.4192 | 0.4191 |
| NBEATS | 0.5028 | 0.4823 |
