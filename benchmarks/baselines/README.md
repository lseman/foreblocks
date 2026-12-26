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
