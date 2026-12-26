# ForeNAS equal-time ablation

## Protocol

The Phase 1 control uses resumable rung training, one-batch zero-cost
screening, architecture-weighted GDAS for weight updates, and zero hardware
penalties. Each arm changes one factor. The fair arm cycles through operators
during weight updates. The screening arm allows three-batch cutoff
refinement. Latency and memory arms respectively apply a penalty of 0.02
per millisecond or per MiB.

Each run shares candidate configurations and chronological data with
its paired control. Timing-only probes estimate the training batch cap for
a common single-GPU search target. Search time includes screening, training,
hardware profiling, and selection. Validation caps and final-training
budgets stay fixed across paired arms. The tables include pairs where both
runs finished within 15% of the target. Raw records preserve misses and
pilot time separately. After completing a panel, `--resume --retry-batch-cap`
can retry timing misses with a different cap while retaining every earlier
measurement. The acceptance rule uses only search time.

Each pool's ranking reference is the best validation loss among three
independently trained, distinct edge genotypes. The genotype fixes all
operations and uses the same decoded non-cell configuration within the
pool. Spearman uses the first-pass scores across the full pool. Screening
recall uses the actual promotion list, and last-rung recall compares finalists
with the same number of highest-scoring reference pools. Three genotypes
sample a pool's potential rather than exhaust its search space.

## Synthetic findings

All 15 runs met the two-second search-time tolerance on an RTX 5090.
Values are means ± sample standard deviations across the three seeds.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 3/3 | 0 ± 0 | 0.9481 ± 0.0178 | 0.802 ± 0.00657 | 1.887 ± 0.056 | 0.0005242 ± 1.55e-05 | 0.0006517 ± 4.61e-05 | 132 ± 0.662 | 2.232 ± 0.97 | 0.1333 ± 0.757 | 0.7778 ± 0.192 | 0.5 ± 0.5 |
| fair | 3/3 | 0.005529 ± 0.0315 | 0.9537 ± 0.0303 | 0.803 ± 0.0103 | 1.889 ± 0.193 | 0.0005248 ± 5.36e-05 | 0.0006526 ± 7.85e-05 | 132 ± 0.698 | 2.157 ± 1.06 | 0.1333 ± 0.757 | 0.7778 ± 0.192 | 0.5 ± 0.5 |
| latency | 3/3 | 0.007565 ± 0.0131 | 0.9557 ± 0.00668 | 0.8058 ± 0.00394 | 1.918 ± 0.0352 | 0.0005327 ± 9.78e-06 | 0.0006554 ± 4.3e-05 | 132 ± 0.662 | 2.141 ± 1.03 | 0.1333 ± 0.757 | 0.7778 ± 0.192 | 0.5 ± 0.5 |
| memory | 3/3 | 0 ± 0 | 0.9481 ± 0.0178 | 0.802 ± 0.00657 | 1.926 ± 0.04 | 0.000535 ± 1.11e-05 | 0.0006619 ± 4.72e-05 | 132 ± 0.661 | 2.234 ± 0.973 | 0.1333 ± 0.757 | 0.7778 ± 0.192 | 0.5 ± 0.5 |
| screening | 3/3 | -0.002661 ± 0.0227 | 0.9455 ± 0.0317 | 0.8034 ± 0.0136 | 2.031 ± 0.152 | 0.0005641 ± 4.22e-05 | 0.0006714 ± 3.97e-05 | 131.7 ± 0.228 | 1.617 ± 0.336 | 0.1333 ± 0.757 | 0.6667 ± 0 | 0.3333 ± 0.289 |

Adaptive screening lowered mean batch-one latency in this small run and
changed promotion at seed 29. Its last-rung recall fell from 0.50 to 0.33
and its paired MSE change was −0.0027 ± 0.0227. The fair and latency arms
had higher mean MSE. The memory arm returned the same forecasting errors
as the control. These results support retaining the Phase 1 control as
the reference and leaving both hardware penalties opt-in.

## Hardware calibration

CUDA measurements cover independently trained genotypes from four pools per
seed. Per-edge lookup costs sum over the exact genotype. Whole-model latency
is the median of 15 synchronized inference calls after warmup. The
whole-model peak allocation estimate adds model storage, input storage, and
incremental CUDA allocation during forward. Search peak VRAM is recorded
separately. Within each seed and batch size, an affine fit with a nonnegative
slope uses other pools to calibrate predictions for the held-out pool.

| Batch | Latency MAE raw ms | Latency MAE calibrated ms | VRAM MAE raw MiB | VRAM MAE calibrated MiB | Frontier sizes by seed |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1.666 | 0.566 | 0.2291 | 0.04237 | 5, 6, 4 |
| 8 | 1.699 | 0.5566 | 0.3191 | 0.09383 | 5, 6, 6 |
| 16 | 1.796 | 0.5724 | 0.4239 | 0.154 | 5, 6, 6 |

Calibration reduced held-out absolute error at each batch size. The
validation Pareto frontiers contain models for which no measured alternative
improves one of validation loss, latency, or peak allocation while matching
or improving the others. Each point is traceable to a pool and exact genotype
in the raw records. The fitted corrections cover this operation pool and GPU.

[Raw synthetic runs](synthetic) · [Raw hardware measurements and frontiers](hardware.json)

## Real datasets

The real-data runner uses two chronological rolling origins and horizons
12 and 24, with training-only standardization and split-contained windows.
Results use standardized units. The panel uses short search and training
budgets and retains all numeric channels in the supplied data.

Dataset inputs are ETTh1 from the original ETT repository, hourly averages
of the original UCI Electricity 15-minute kW readings, the Weather CSV from
the Time-Series-Library, and the LSTNet Traffic and Solar matrices at their
source frequencies. Input hashes are included in the run records.
[ETT](https://github.com/zhouhaoyi/ETDataset) ·
[UCI Electricity](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) ·
[Weather](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main/weather) ·
[Traffic and Solar](https://github.com/laiguokun/multivariate-time-series-data)

### ETTh1 results

All 40 runs completed and 38 met the search-time tolerance. The table pools
two seeds, two chronological origins, and two horizons. Its sample standard
deviations include variability across all three factors. The seed-effects
summary holds origin and horizon coverage fixed across seeds.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8/8 | 0 ± 0 | 1.278 ± 0.187 | 0.9037 ± 0.0704 | 2.51 ± 0.0447 | 0.0006973 ± 1.24e-05 | 0.0007933 ± 1.12e-05 | 137.1 ± 1.05 | 1.909 ± 0.416 | -0.125 ± 0.399 | 0.7083 ± 0.118 | 0.5 ± 0.378 |
| fair | 8/8 | -0.03258 ± 0.0448 | 1.245 ± 0.198 | 0.8952 ± 0.0801 | 2.402 ± 0.125 | 0.0006672 ± 3.46e-05 | 0.0007652 ± 4.46e-05 | 137.1 ± 1.15 | 1.977 ± 0.495 | -0.125 ± 0.399 | 0.7083 ± 0.118 | 0.5 ± 0.267 |
| latency | 8/8 | -0.00754 ± 0.0353 | 1.27 ± 0.178 | 0.9012 ± 0.0698 | 2.524 ± 0.0821 | 0.0007011 ± 2.28e-05 | 0.0008 ± 4.07e-05 | 137.1 ± 1.11 | 1.978 ± 0.497 | -0.125 ± 0.399 | 0.7083 ± 0.118 | 0.375 ± 0.443 |
| memory | 7/8 | -0.01379 ± 0.0427 | 1.247 ± 0.192 | 0.8888 ± 0.0765 | 2.535 ± 0.0614 | 0.0007041 ± 1.71e-05 | 0.0008039 ± 3.47e-05 | 137.4 ± 0.707 | 2.01 ± 0.518 | -0.1143 ± 0.43 | 0.7143 ± 0.126 | 0.3571 ± 0.476 |
| screening | 7/8 | -0.004319 ± 0.0292 | 1.305 ± 0.187 | 0.9143 ± 0.0737 | 2.498 ± 0.0905 | 0.0006939 ± 2.51e-05 | 0.0007861 ± 3.3e-05 | 136.9 ± 1 | 1.737 ± 0.325 | -0.1143 ± 0.43 | 0.7143 ± 0.126 | 0.4286 ± 0.345 |

Fair sampling had the largest average paired MSE reduction on ETTh1
(0.0326), with the same mean last-rung recall as the control. The latency
penalty reduced mean MSE by 0.0075 and increased average measured inference
latency. The memory penalty had no measured search-peak savings. Lower
mean MSE on ETTh1 alone provides limited evidence for changing defaults.
[Raw ETTh1 runs](etth1)

### Weather results

All 40 runs completed within the search-time tolerance. Each isolated
change increased mean MSE on its matched pairs. Fair sampling and the
memory penalty matched control last-rung recall. Adaptive screening and the
latency penalty each reduced it from 0.625 to 0.563.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8/8 | 0 ± 0 | 0.7959 ± 0.132 | 0.5449 ± 0.052 | 2.488 ± 0.0746 | 0.0006912 ± 2.07e-05 | 0.0007946 ± 4.6e-05 | 137.9 ± 0.57 | 2.138 ± 0.843 | -0.025 ± 0.406 | 0.7083 ± 0.118 | 0.625 ± 0.354 |
| fair | 8/8 | 0.01433 ± 0.0131 | 0.8102 ± 0.128 | 0.5494 ± 0.0502 | 2.414 ± 0.153 | 0.0006705 ± 4.24e-05 | 0.000774 ± 6.62e-05 | 137.8 ± 0.575 | 2.138 ± 0.858 | -0.025 ± 0.406 | 0.7083 ± 0.118 | 0.625 ± 0.354 |
| latency | 8/8 | 0.004285 ± 0.0118 | 0.8001 ± 0.129 | 0.5486 ± 0.052 | 2.465 ± 0.161 | 0.0006848 ± 4.46e-05 | 0.000792 ± 4.79e-05 | 137.9 ± 0.58 | 2.157 ± 0.861 | -0.025 ± 0.406 | 0.7083 ± 0.118 | 0.5625 ± 0.32 |
| memory | 8/8 | 0.003747 ± 0.0118 | 0.7996 ± 0.129 | 0.5478 ± 0.052 | 2.484 ± 0.05 | 0.00069 ± 1.39e-05 | 0.0007926 ± 3.77e-05 | 137.9 ± 0.581 | 2.126 ± 0.847 | -0.025 ± 0.406 | 0.7083 ± 0.118 | 0.625 ± 0.354 |
| screening | 8/8 | 0.007347 ± 0.0139 | 0.8032 ± 0.128 | 0.5481 ± 0.0521 | 2.486 ± 0.0664 | 0.0006905 ± 1.85e-05 | 0.000793 ± 2.22e-05 | 138.2 ± 0.689 | 2.158 ± 0.826 | -0.025 ± 0.406 | 0.7083 ± 0.118 | 0.5625 ± 0.32 |

[Raw Weather runs](weather)

### Electricity results

All 40 primary comparisons met the three-second tolerance after 11
timing-only retries using a 40-batch calibration cap. The earlier
measurements remain in each file's `timing_retries` records.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8/8 | 0 ± 0 | 1.32 ± 0.073 | 0.9384 ± 0.0194 | 2.942 ± 0.197 | 0.0008171 ± 5.46e-05 | 0.0009209 ± 5.64e-05 | 147.7 ± 1.53 | 2.164 ± 0.468 | 0.175 ± 0.688 | 0.875 ± 0.173 | 0.75 ± 0.463 |
| fair | 8/8 | -0.0144 ± 0.0288 | 1.306 ± 0.0675 | 0.9347 ± 0.018 | 2.918 ± 0.182 | 0.0008107 ± 5.05e-05 | 0.0009311 ± 4.89e-05 | 147.6 ± 1.52 | 2.627 ± 0.599 | 0.175 ± 0.688 | 0.875 ± 0.173 | 0.625 ± 0.443 |
| latency | 8/8 | -0.01292 ± 0.0219 | 1.307 ± 0.0665 | 0.9353 ± 0.0182 | 2.973 ± 0.26 | 0.0008258 ± 7.22e-05 | 0.0009297 ± 6.95e-05 | 147.7 ± 1.51 | 2.17 ± 0.474 | 0.175 ± 0.688 | 0.875 ± 0.173 | 0.6875 ± 0.458 |
| memory | 8/8 | -0.007065 ± 0.0145 | 1.313 ± 0.0638 | 0.9368 ± 0.0173 | 2.955 ± 0.231 | 0.0008207 ± 6.41e-05 | 0.0009242 ± 6.6e-05 | 147.7 ± 1.53 | 2.15 ± 0.454 | 0.175 ± 0.688 | 0.875 ± 0.173 | 0.75 ± 0.463 |
| screening | 8/8 | -0.007441 ± 0.0127 | 1.313 ± 0.0629 | 0.9366 ± 0.0167 | 2.934 ± 0.242 | 0.0008151 ± 6.73e-05 | 0.0009281 ± 6.83e-05 | 148.8 ± 2.21 | 2.417 ± 0.721 | 0.175 ± 0.688 | 0.875 ± 0.173 | 0.625 ± 0.443 |

Fair sampling lowered pooled test MSE at the cost of higher inference
latency and lower last-rung recall. The effect differed across seeds. The
memory penalty matched last-rung recall and had little effect on measured
search peak VRAM. Neither penalty delivered a meaningful reduction in its
corresponding measured hardware cost.

| Arm | Common origin–horizon cases | Seed 17 paired Δ MSE | Seed 29 paired Δ MSE | Test MSE SD across seeds |
| --- | ---: | ---: | ---: | ---: |
| control | 4 | 0 | 0 | 0.02503 |
| fair | 4 | -0.03037 | 0.00158 | 0.002442 |
| latency | 4 | -0.02238 | -0.003471 | 0.01166 |
| memory | 4 | -0.009977 | -0.004153 | 0.02092 |
| screening | 4 | -0.007132 | -0.007749 | 0.02547 |

[Raw Electricity runs](electricity)

### Traffic calibration pilot

All eight control runs with a 24-batch calibration cap finished below the
four-second target tolerance. The main Traffic panel uses the same target
with a 48-batch cap to give the timing calibration enough range.
[Raw initial Traffic control](timing-pilots/traffic-24-batch-cap.json)

### Traffic results

All 40 primary runs completed. The control, screening, latency, and memory
arms each have eight matched cases. Fair sampling has six matched cases,
with both seeds represented at horizon 12. For seed 29 at horizon 24,
the training split limited the effective batch count and the timing retries
also finished below tolerance. The raw files preserve those observations.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8/8 | 0 ± 0 | 1.043 ± 0.233 | 0.7676 ± 0.0667 | 4.061 ± 0.28 | 0.001128 ± 7.78e-05 | 0.001236 ± 7.43e-05 | 163.8 ± 2.31 | 2.1 ± 0.632 | -0.175 ± 0.528 | 0.75 ± 0.154 | 0.6875 ± 0.259 |
| fair | 6/8 | 0.001203 ± 0.0272 | 1.038 ± 0.258 | 0.7704 ± 0.0843 | 3.801 ± 0.27 | 0.001056 ± 7.5e-05 | 0.001154 ± 8.56e-05 | 163.1 ± 2.22 | 1.877 ± 0.462 | -0.2 ± 0.593 | 0.7222 ± 0.136 | 0.6667 ± 0.408 |
| latency | 8/8 | 0.009568 ± 0.0174 | 1.053 ± 0.232 | 0.7715 ± 0.066 | 4.075 ± 0.336 | 0.001132 ± 9.34e-05 | 0.001239 ± 8.56e-05 | 163.8 ± 2.32 | 2.087 ± 0.618 | -0.175 ± 0.528 | 0.75 ± 0.154 | 0.6875 ± 0.259 |
| memory | 8/8 | -0.004078 ± 0.0312 | 1.039 ± 0.217 | 0.7696 ± 0.0638 | 4.064 ± 0.345 | 0.001129 ± 9.59e-05 | 0.001231 ± 8.92e-05 | 163.8 ± 2.32 | 1.937 ± 0.543 | -0.175 ± 0.528 | 0.75 ± 0.154 | 0.6875 ± 0.259 |
| screening | 8/8 | 0.006041 ± 0.0137 | 1.05 ± 0.229 | 0.7704 ± 0.0648 | 4.101 ± 0.282 | 0.001139 ± 7.84e-05 | 0.001246 ± 7.61e-05 | 164.5 ± 3.55 | 2.077 ± 0.62 | -0.175 ± 0.528 | 0.7083 ± 0.118 | 0.625 ± 0.231 |

Fair sampling reduced MSE for both seeds on the common horizon-12 cases.
Across its six matched cases the mean MSE change was effectively zero.
Adaptive screening and the latency penalty increased mean MSE on the full
panel. The memory penalty's mean search peak was effectively unchanged.

| Arm | Common origin–horizon cases | Seed 17 paired Δ MSE | Seed 29 paired Δ MSE | Test MSE SD across seeds |
| --- | ---: | ---: | ---: | ---: |
| control | 4 | 0 | 0 | 0.007604 |
| fair | 2 | -0.01564 | -0.006333 | 0.02996 |
| latency | 4 | 0.009863 | 0.009274 | 0.00802 |
| memory | 4 | -0.008481 | 0.0003261 | 0.001376 |
| screening | 4 | 0.009826 | 0.002256 | 0.01296 |

[Raw Traffic runs](traffic)

### Solar results

All 40 runs met the timing tolerance. Fair sampling lowered mean MSE by
0.0075, raised mean inference latency from 2.09 to 2.94 ms, and lowered
last-rung recall from 0.438 to 0.313. Adaptive screening had little effect
on forecast error or last-rung recall. Neither hardware penalty lowered
its respective measured hardware cost.

| Arm | Matched pairs | Δ MSE vs paired control | Test MSE | Test MAE | Search s | Search GPU-hours | Total GPU-hours | Peak MiB | Latency ms | Spearman | Screening recall | Last-rung recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 8/8 | 0 ± 0 | 1.347 ± 1.22 | 0.7411 ± 0.44 | 3.147 ± 0.184 | 0.0008741 ± 5.11e-05 | 0.0009734 ± 6.99e-05 | 140.4 ± 1.54 | 2.086 ± 0.87 | -0.25 ± 0.382 | 0.7083 ± 0.118 | 0.4375 ± 0.32 |
| fair | 8/8 | -0.007479 ± 0.0163 | 1.34 ± 1.21 | 0.7395 ± 0.437 | 3.14 ± 0.13 | 0.0008723 ± 3.62e-05 | 0.001001 ± 5.61e-05 | 140.4 ± 1.55 | 2.937 ± 0.878 | -0.25 ± 0.382 | 0.7083 ± 0.118 | 0.3125 ± 0.259 |
| latency | 8/8 | -0.006589 ± 0.0196 | 1.341 ± 1.21 | 0.7391 ± 0.437 | 3.136 ± 0.147 | 0.0008711 ± 4.09e-05 | 0.0009789 ± 6.68e-05 | 140.5 ± 1.55 | 2.392 ± 1.02 | -0.25 ± 0.382 | 0.7083 ± 0.118 | 0.4375 ± 0.32 |
| memory | 8/8 | -0.003914 ± 0.0196 | 1.343 ± 1.22 | 0.7393 ± 0.439 | 3.086 ± 0.184 | 0.0008572 ± 5.11e-05 | 0.0009652 ± 7.72e-05 | 140.5 ± 1.56 | 2.419 ± 1.01 | -0.25 ± 0.382 | 0.7083 ± 0.118 | 0.4375 ± 0.32 |
| screening | 8/8 | -0.0001095 ± 0.00595 | 1.347 ± 1.22 | 0.7412 ± 0.44 | 3.131 ± 0.123 | 0.0008698 ± 3.42e-05 | 0.000969 ± 5.32e-05 | 140.5 ± 1.54 | 2.071 ± 0.893 | -0.25 ± 0.382 | 0.75 ± 0.154 | 0.4375 ± 0.32 |

[Raw Solar runs](solar)

## Recommendation

Retain the resumable Phase 1 settings as the reference configuration.
Across the campaign, 211 of 215 primary runs met the timing tolerance.
Neither fair sampling nor adaptive screening improved mean last-rung
recall over the matched control on any panel. Treat the following as
configuration choices that need validation on the intended workload.

- **Fair sampling** is worth testing for accuracy on ETTh1 and Electricity.
  It hurt mean accuracy on Weather and traded accuracy for latency and
  promotion recall on Electricity and Solar. The evidence supports an
  opt-in configuration for accuracy-first workloads.
- **Adaptive screening** should stay opt-in for this search space. Its
  reranking opportunities were infrequent, and it lowered recall on several
  panels. A larger reference pool and a screening threshold calibrated for
  top‑k recall would provide a stronger basis for changing promotion.
- **Latency and memory penalties** should stay opt-in. The tested weights
  produced inconsistent effects on measured latency and negligible
  differences in search peak VRAM. Use the measured validation Pareto
  frontier for selection when hardware constraints matter. The held-out
  calibration gains support validating corrected lookup costs across
  devices before increasing their weight during search.

The experiment uses one RTX 5090, small candidate pools, short search and
retraining budgets, and two origins and two seeds per real dataset. The
one-factor design measures isolated effects. Interaction effects, larger
search spaces, and conventional long-horizon workloads remain unverified.
Search memory and deployment memory are different measurements and are
reported separately. The recommendations do not change library defaults.

<details>
<summary>Paired effect sizes by dataset</summary>

| Dataset | Arm | Pairs | Δ test MSE % | Δ test MAE % | Δ latency % | Δ peak MiB | Δ last-rung recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| electricity | fair | 8/8 | -1.052 ± 2.2 | -0.393 ± 0.771 | 25.41 ± 38.3 | -0.03723 ± 0.0552 | -0.125 ± 0.231 |
| electricity | latency | 8/8 | -0.9471 ± 1.63 | -0.3281 ± 0.589 | 0.22 ± 1.55 | -0.00531 ± 0.0222 | -0.0625 ± 0.177 |
| electricity | memory | 8/8 | -0.5013 ± 1.02 | -0.1728 ± 0.342 | -0.5544 ± 1.41 | 0.003113 ± 0.00214 | 0 ± 0 |
| electricity | screening | 8/8 | -0.5277 ± 0.902 | -0.1904 ± 0.368 | 13.23 ± 35.1 | 1.187 ± 2.22 | -0.125 ± 0.231 |
| etth1 | fair | 8/8 | -2.654 ± 3.46 | -1.01 ± 2.09 | 3.93 ± 17.1 | 0.0293 ± 0.206 | 0 ± 0.378 |
| etth1 | latency | 8/8 | -0.4873 ± 2.79 | -0.2818 ± 0.526 | 4.74 ± 23.5 | 0.05182 ± 0.173 | -0.125 ± 0.231 |
| etth1 | memory | 7/8 | -1.04 ± 3.45 | -0.8218 ± 1.76 | 5.682 ± 25 | 0.05239 ± 0.188 | -0.1429 ± 0.244 |
| etth1 | screening | 7/8 | -0.4154 ± 2.35 | -0.1952 ± 1.14 | -2.582 ± 14.3 | -0.02239 ± 0.0301 | 0 ± 0 |
| solar | fair | 8/8 | -0.2747 ± 1.42 | -0.08327 ± 0.646 | 55.15 ± 68.7 | -0.0451 ± 0.1 | -0.125 ± 0.231 |
| solar | latency | 8/8 | 0.03686 ± 1.41 | -0.08678 ± 0.757 | 21.27 ± 59.7 | 0.02661 ± 0.0426 | 0 ± 0 |
| solar | memory | 8/8 | -0.3695 ± 1.04 | -0.2396 ± 0.524 | 22.85 ± 59 | 0.02478 ± 0.0468 | 0 ± 0 |
| solar | screening | 8/8 | -0.001969 ± 0.242 | 0.008889 ± 0.0352 | -1.049 ± 3.09 | 0.008728 ± 0.0214 | 0 ± 0 |
| synthetic | fair | 3/3 | 0.5982 ± 3.33 | 0.1282 ± 1.54 | -4.175 ± 9.76 | 0.007161 ± 0.0455 | 0 ± 0 |
| synthetic | latency | 3/3 | 0.8147 ± 1.41 | 0.4738 ± 0.821 | -4.639 ± 9.74 | -0.00179 ± 0.00536 | 0 ± 0 |
| synthetic | memory | 3/3 | 0 ± 0 | 0 ± 0 | 0.06396 ± 0.151 | 0.002767 ± 0.00294 | 0 ± 0 |
| synthetic | screening | 3/3 | -0.2868 ± 2.37 | 0.1628 ± 1.02 | -18.12 ± 33.9 | -0.2826 ± 0.844 | -0.1667 ± 0.289 |
| traffic | fair | 6/8 | -0.1876 ± 2.78 | 0.326 ± 1.86 | 5.944 ± 34.7 | -0.03206 ± 0.0551 | 0 ± 0.316 |
| traffic | latency | 8/8 | 0.9861 ± 1.85 | 0.525 ± 0.985 | -0.5079 ± 1.58 | 0.008179 ± 0.0185 | 0 ± 0 |
| traffic | memory | 8/8 | -0.08251 ± 2.79 | 0.2933 ± 0.954 | -5.682 ± 15.1 | 0.008179 ± 0.0185 | 0 ± 0 |
| traffic | screening | 8/8 | 0.6909 ± 1.67 | 0.3952 ± 0.91 | -1.038 ± 1.24 | 0.7338 ± 2.06 | -0.0625 ± 0.177 |
| weather | fair | 8/8 | 1.933 ± 1.66 | 0.8708 ± 0.99 | -0.1063 ± 4.14 | -0.03027 ± 0.079 | 0 ± 0.267 |
| weather | latency | 8/8 | 0.6016 ± 1.49 | 0.6861 ± 0.726 | 0.9117 ± 2.5 | 0.05682 ± 0.099 | -0.0625 ± 0.177 |
| weather | memory | 8/8 | 0.5254 ± 1.5 | 0.539 ± 0.717 | -0.5347 ± 2.08 | 0.02692 ± 0.05 | 0 ± 0 |
| weather | screening | 8/8 | 1.009 ± 1.74 | 0.5864 ± 0.66 | 1.481 ± 4.57 | 0.2999 ± 0.678 | -0.0625 ± 0.177 |

</details>

## Reproduction

Run the five arms serially to avoid contention between GPU timings. Add
`--resume` with the same options and destination to skip completed
seed–origin–horizon runs after an interruption.

Use the following inputs and timing targets to reproduce the real-data panels.
The runner writes the SHA‑256 of the exact input file to each JSON record.

| Dataset | Input | Target seconds | Initial calibration batch cap |
| --- | --- | ---: | ---: |
| ETTh1 | [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) | 2.5 | 24 |
| Electricity | [Original UCI archive](https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip) | 3.0 | 24 |
| Weather | [weather.csv](https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/weather/weather.csv) | 2.5 | 24 |
| Traffic | [traffic.txt.gz](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/traffic/traffic.txt.gz) | 4.0 | 48 |
| Solar | [solar_AL.txt.gz](https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/solar-energy/solar_AL.txt.gz) | 3.0 | 40 |

```sh
PYTHON=.venv/bin/python bash benchmarks/forenas/run_forenas_ablation.sh /tmp/forenas-synthetic
PYTHON=.venv/bin/python bash benchmarks/forenas/run_forenas_ablation.sh /tmp/forenas-etth1 \
    --data /path/to/ETTh1.csv --dataset-name ETTh1 \
    --horizons 12 24 --origins 2 --seeds 17 29 --reference-epochs 4 --final-epochs 3 \
    --search-batches 24 --search-budget-seconds 2.5

PYTHONPATH=src OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python benchmarks/forenas/benchmark_forenas.py \
    --method forenas --no-fair-weight-sampling --screening-refinement-batches 1 \
    --latency-weight 0 --memory-weight 0 --reference-genotypes 3 --reference-epochs 8 \
    --deployment-batches 1 8 16 --output /tmp/forenas-hardware.json

.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py /tmp/forenas-synthetic
.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py --by-horizon /tmp/forenas-etth1
.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py --seed-effects /tmp/forenas-etth1
.venv/bin/python benchmarks/forenas/summarize_forenas_ablation.py --hardware /tmp/forenas-hardware.json
```
