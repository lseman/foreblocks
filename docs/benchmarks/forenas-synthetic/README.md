# ForeNAS synthetic benchmark

## Protocol

The benchmark pairs seeds 17, 29, and 47 on one NVIDIA GeForce RTX 5090 with
PyTorch 2.14.0+cu130. Each seed generates a noisy two-channel seasonal signal.
The raw series is split chronologically into disjoint train, validation, and
test segments before creating 16-step input windows with a 4-step horizon.
Each method receives the same four seed-specific candidate configurations.
The operation pool comprises Identity, TimeConv, and ResidualMLP.

- **ForeNAS** runs adaptive zero-cost screening and resumable multi-fidelity
  training with fair weight sampling and hardware penalties of 0.02 per
  millisecond and 0.02 per MiB.
- **Previous ForeBlocks** runs the original public multi-fidelity pipeline
  from commit `0155f93a5a4b1d8c51f64f961b749463bcc39ba9`.
- **Random search** samples candidate configurations, decodes random
  initialization into fixed models with the ForeBlocks decoder, and selects
  by validation loss after a short fit.
- **Dense first-order DARTS** applies classical DARTS-style dense,
  first-order bilevel updates in the ForeBlocks forecasting search space.
  It retains the ForeBlocks model, optimizer setup, schedule, and decoder.
  [Original DARTS paper](https://arxiv.org/abs/1806.09055)

The multi-fidelity methods start three candidates on rung budgets of two and
four epochs, with a cap of four training batches per epoch. The random and
dense methods use four search epochs per candidate with the same training
batch cap. Each method retrains its winner with a four-epoch budget and a
cap of eight training batches per epoch. Differences in the number of
trained candidates are part of the comparison, so search time and forecast
error should be read together.

Test MSE and MAE aggregate across all forecast values. Latency is the median
of 30 synchronized, batch-one inference calls after 10 warmup calls. GPU-hours
are elapsed single-GPU allocation time and include host-side overhead. Search
GPU-hours end at selection and total GPU-hours include final training. Peak
VRAM measures PyTorch-allocated memory. It excludes allocator reservations
and other CUDA consumers. The first seed of each process includes startup
overhead. Reference fits and inference timing run after measuring search and
final training costs.

Ranking correlation is Spearman correlation against an independent validation
fit for each candidate pool. The reference fits one initially decoded model
per pool for eight epochs. The multi-fidelity predictors are first-pass
zero-cost scores across all four pools. The other predictors are validation
scores from their search fits. The reference measures ranking at the pool
level. It is an imperfect proxy for the quality obtainable after optimizing
and retraining every discrete architecture in a pool.

## Results

Each table entry is the mean ± sample standard deviation over the three
paired seeds. GPU-hours are shown in thousandths of a GPU-hour.

| Method | Test MSE | Test MAE | Search GPU-hours × 10³ | Total GPU-hours × 10³ | Peak VRAM (MiB) | Rank Spearman ρ | Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ForeNAS | 1.0175 ± 0.1013 | 0.8309 ± 0.0433 | 0.578 ± 0.320 | 0.729 ± 0.347 | 121.5 ± 18.8 | −0.200 ± 0.529 | 2.152 ± 1.047 |
| Previous ForeBlocks | 0.9827 ± 0.0157 | 0.8167 ± 0.0035 | 0.505 ± 0.403 | 0.636 ± 0.433 | 121.0 ± 18.4 | 0.067 ± 0.611 | 1.836 ± 0.105 |
| Random search | 1.5251 ± 0.0361 | 1.0227 ± 0.0143 | 0.524 ± 0.275 | 0.617 ± 0.289 | 67.1 ± 0.6 | 0.000 ± 0.200 | 1.606 ± 0.350 |
| Dense first-order DARTS | 1.0368 ± 0.0729 | 0.8337 ± 0.0275 | 1.337 ± 0.371 | 1.777 ± 0.375 | 72.0 ± 0.6 | −0.267 ± 0.231 | 8.509 ± 0.816 |

ForeNAS used 57% fewer search GPU-hours than the dense first-order adaptation
and had lower mean test MSE than dense DARTS and random search. The original
ForeBlocks pipeline had the lowest mean MSE and lowest MSE variability.
ForeNAS improved on its MSE at seed 17 and had higher MSE at seeds 29 and 47.
ForeNAS also had higher mean search time and inference latency than the
original. Rank correlations changed sign across seeds for both
multi-fidelity methods. Four candidates and three seeds provide limited
resolution for estimating ranking quality or forecasting gains.

Raw records include each seed's paired scores and resource measurements.
[ForeNAS](forenas.json) · [Previous ForeBlocks](previous.json) ·
[Random search](random.json) · [Dense first-order DARTS](dense_darts.json)

## Reproduce

Run from the repository root with a CUDA-enabled PyTorch environment and the
repository's plotting dependencies. Leave the GPU available to the benchmark
and run methods serially.

```sh
baseline=$(mktemp -d)
git archive 0155f93a5a4b1d8c51f64f961b749463bcc39ba9 src | tar -x -C "$baseline"
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
for method in forenas previous random dense_darts; do
    module_src="$PWD/src"
    if [ "$method" = previous ]; then
        module_src="$baseline/src"
    fi
    PYTHONPATH="$module_src" python benchmarks/forenas/benchmark_forenas.py \
        --method "$method" --output "/tmp/forenas-${method}.json"
done
```

## Priorities for the next experiments

1. Ablate fair sampling, screening refinement, and both hardware penalties
   individually against the resumable search. Compare equal wall-time budgets
   and log which candidates change rank at each promotion.
2. Build a larger reference set by independently training several exact
   discrete genotypes per pool. Measure the stability of the screening proxy
   on it before using the proxy to train a surrogate.
3. Measure predicted operation costs against end-to-end costs across batch
   sizes and device classes. Calibrate penalty weights on validation splits
   and compare Pareto fronts for MSE, latency, and peak VRAM.
4. Run rolling-origin validation on ETT, Electricity, Weather, Traffic,
   and Solar, with paired seeds and horizons. Report aggregate and
   per-dataset results and evaluate dataset-conditioned or transferred
   predictors with held-out datasets.
5. Compare shared-weight elastic and perturbation-based decoding variants
   once the reference rankings and hardware estimates are reliable.

This experiment covers one synthetic signal family, one device, one
forecasting horizon, and a restricted operation pool. Real datasets, longer
training, multiple hardware targets, independently ranked discrete
genotypes, and the original DARTS paper's training recipe remain outside this
run.
