# Choosing an attention layout for Corona waveform forecasts

For this eight-step task, start with ordinary least squares. It achieved the
lowest mean absolute error (MAE) on every split. If parameter count matters
for a transformer, reusing one grouped-query layer twice reduced parameters
by 52% relative to two independent multi-head layers. Both still execute two
layers, and sharing weights did not reduce batch latency.

| Model | Normalized MAE | Normalized MSE | Parameters | Batch ms | Peak temporary MiB |
|---|---:|---:|---:|---:|---:|
| Persistence | 1.11072 | 2.52409 | 0 | 0.001 | 0.000 |
| Linear | 0.62416 | 0.83697 | 520 | 0.009 | 0.002 |
| Multi-head | 0.74745 | 1.14665 | 39,336 | 0.610 | 6.000 |
| Grouped-query | 0.74586 | 1.14343 | 37,288 | 0.622 | 5.625 |
| Looped grouped-query | 0.74497 | 1.13918 | 18,824 | 0.621 | 5.625 |
| Linear + looped grouped-query | 0.62494 | 0.83768 | 19,344 | 0.644 | 5.698 |

## Reproduce

Run from the repository root with CUDA and `datasets/Corona 50KV.csv` available.

```sh
PYTHONPATH=src OMP_NUM_THREADS=2 python benchmarks/attention/bench_forecasting_ablation.py --compare-heads > /tmp/corona_heads.csv
```

[Per-run results](results/corona_heads_rtx5090.json) include the dataset hash and
environment. The table averages runs by model. Timings cover 50 forward passes
after five warmups on an RTX 5090, batch 32, FP32, eager attention. Memory
measures peak extra PyTorch allocations during inference. The persistence
forecast returns an expanded view.

## Protocol and limits

- Train on prefixes ending at 48k, 64k, 80k and 96k samples. Standardize using
  each training prefix alone. Use 64 inputs and eight targets per window.
  Each subsequent 16k block provides 498 test windows spaced 32 samples apart.
- Fit least squares with an intercept on every complete training window.
  Train neural models for 100 AdamW steps at 0.001 with matched batches of
  32 for seeds 42, 43 and 44. Use four query heads, four or two KV heads,
  width 32, no patching, no dropout and no latent KV compression.
- For each of the 36 grouped-query runs, recompute all test predictions with
  explicitly repeated KV and identical trained weights. Maximum absolute
  prediction difference was zero. The grouped and multi-head models train
  separately and need not produce identical predictions.
- The first three splits motivated the residual experiment. The fourth split
  was reserved for that follow-up. Its linear MAE was 0.59572 versus 0.59725
  with a zero-initialized transformer correction. The hybrid includes both
  the fitted linear coefficients and the neural parameters.
- These are short training runs on one waveform. The rolling training sets
  overlap, and small differences between neural models do not establish a
  general accuracy ranking.
