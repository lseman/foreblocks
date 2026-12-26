# Forecasting baseline audit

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

## Next evaluation goal

Before making broad performance claims, compare multiple domains, frequencies
and horizons with validation-only tuning and fresh holdouts. Include the
untested TimeMixer and TimeXer, a statistical method such as ETS, a compact
MLP mixer, and a separate zero-shot track for a pretrained model such as
[Chronos-2](https://arxiv.org/abs/2510.15821). Record checkpoint overlap with
evaluation data, runtime, memory and error relative to seasonal forecasts.
Use [TFB](https://arxiv.org/abs/2403.20150) and
[GIFT-Eval](https://arxiv.org/abs/2410.10393) as evaluation references.
