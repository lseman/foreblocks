---
title: Repository Map
description: Quick path through the repo for contributors and power users.
editLink: true
---

# Repository Map

This page gives a quick path through the repository for contributors and power users.

## Top-level areas

| Path | Purpose |
| --- | --- |
| [`README.md`](https://github.com/lseman/foreblocks/blob/main/README.md) | GitHub landing page |
| [`.github/scripts/compile_docs.py`](https://github.com/lseman/foreblocks/blob/main/.github/scripts/compile_docs.py) | Python compiler and navigation for the `/docs/` site |
| `site/landing/` | Hand-authored source for the published site root (`site/` itself is otherwise CI-generated build output, gitignored) |
| `docs/` | Markdown source for the versioned documentation site |
| `examples/` | Runnable demos and notebooks grouped by `data/`, `forecasting/`, `graph/` and `search/` |
| `tests/` | Package tests under `foreblocks/`, `darts/` and `foretools/`. Research checks live under `experiments/reviewer/` within the test tree. |
| `benchmarks/` | Repeatable performance comparisons, reference implementations and measured results by subsystem |
| `experiments/reviewer/` | Research runners, protocol checks, summaries and manuscript assets. Run commands from the repository root. |
| `scripts/` | Frontend build and version tools, plus DARTS diagnostics in `scripts/darts/` |
| `apps/` | Frontends: `apps/studio/` (docs playground), `apps/webui/` (Studio node editor), `apps/mltracker-dashboard/` (MLTracker dashboard v2) |
| `src/foreblocks/` | Main forecasting library |
| `src/foretools/` | Companion tooling |
| `src/darts/` | Neural architecture search (DARTS) |
| `src/mltracker/` | Experiment tracking backend |
| `projects/` | Standalone sub-projects, not part of the `foreblocks` distribution — see [`projects/README.md`](https://github.com/lseman/foreblocks/blob/main/projects/README.md) |

## `src/foreblocks/`

| Path | Purpose |
| --- | --- |
| [`foreblocks/__init__.py`](https://github.com/lseman/foreblocks/blob/main/src/foreblocks/__init__.py) | Top-level public exports (lazy-loaded) |
| `foreblocks/kernels/` | Triton/CUDA accelerated kernels, grouped by op family: `attention/`, `mamba/`, `linear/`, `normalization/`, `activations/`, `elementwise/`, `graph/`, `experimental/` (vendored `attention_kernels` sub-project) |
| `foreblocks/ops/` | Tensor operations and execution dispatch on top of `kernels/`: `attention/` (fused RoPE, paged/chunked decode), `mamba/` (SSD, conv1d) |
| `foreblocks/integrations/` | Optional external backends: `fla/` (flash-linear-attention adapters — delta rule, gated deltanet, GLA, RAVEN), `softpick.py` |
| `foreblocks/nn/` | Reusable `nn.Module` building blocks: `attention/`, `transformer/`, `blocks/`, `heads/`, `moe/`, `routing/`, `sequence/` (`mamba/`, `raven/`), `normalization/`, `embeddings/`, `residual/`, `graph/` |
| `foreblocks/models/` | Assembled models + composition APIs: `forecasting.py` (`ForecastingModel`), `graph.py` (`GraphForecastingModel`), `config.py` (`ModelConfig`), `sequence.py`, `distillation.py`, `baselines/` (NBEATS, Informer, Autoformer, TimesNet, …), `kan/` (Kolmogorov-Arnold backbone), `anomaly/` (anomaly detection), `discharge/` (discharge classification) |
| `foreblocks/training/` | Training orchestration: `trainer.py` (`Trainer`), `config.py` (`TrainingConfig`), `losses.py`, `sampling.py`, `conformal/`, `optimization/`, `execution/`, `state/`, `telemetry/` |
| `foreblocks/evaluation/` | `model_evaluator.py` (`ModelEvaluator`), `benchmark.py`, `visualization.py` |
| `foreblocks/quantization/` | Quantization configs and modules (`FakeQuantize`, `DynamicQuantizedLinear`) |
| `foreblocks/data/` | Dataset and dataloader helpers, CSV ingestion, and window construction (`windowing.py`) |
| `foreblocks/features/` | Signal descriptors, ROCKET-family transforms and classifiers |
| `foreblocks/tuning/` | Transformer configuration search and signal analysis |
| `foreblocks/processing/` | Preprocessing, filtering, imputation, and sequence construction (`TimeSeriesHandler`): `core/`, `filters/`, `auto_filter/`, `transforms/`, `tools/` |
| `foreblocks/studio/` | Studio node/spec auto-discovery backend consumed by `apps/webui` |
| `foreblocks/studio_server.py` | Local HTTP server for the built Studio frontend (`apps/webui/dist`) |

## Following a transformer change

| Task | Implementation | Tests |
| --- | --- | --- |
| Change options or validation | `nn/transformer/config/` | `tests/foreblocks/nn/transformer/test_transformer_configuration.py` |
| Describe a block or adapt a sequence mixer | `nn/transformer/blocks/` and `nn/transformer/sequence_mixers/` | `tests/foreblocks/nn/transformer/test_transformer_hybrid_mixers.py` |
| Compose encoder or decoder layers | `nn/transformer/layers/` and `nn/transformer/runtime/` | `tests/foreblocks/nn/transformer/` |
| Add an attention implementation | `nn/attention/variants/` and `nn/attention/algorithms/` | `tests/foreblocks/nn/attention/` |
| Trace expert selection and computation | `nn/moe/routers.py`, `dispatchers.py` and `execution.py` | `tests/foreblocks/nn/moe/` |
| Change auxiliary or adaptive routing losses | `nn/moe/losses.py` | `tests/foreblocks/nn/moe/` |
| Trace page allocation and KV cache writes | `nn/attention/cache/writes.py` and `paged.py` | `tests/foreblocks/nn/attention/` |
| Change rotary transforms or gradients | `nn/embeddings/rotary_ops.py` and `rotary_autograd.py` | `tests/foreblocks/nn/embeddings/` |
| Trace serial head execution | `nn/heads/engine/serial.py` and `composer.py` | `tests/foreblocks/nn/heads/` |
| Inspect MoE metrics or charts | `nn/moe/logging.py` and `nn/moe/plots.py` | `tests/foreblocks/nn/moe/test_logging.py` |
| Change a Mamba or Raven block | `nn/sequence/` | `tests/foreblocks/nn/sequence/` |
| Change a tensor operation or kernel | `ops/` and `kernels/` | `tests/foreblocks/ops/` |

Implementation paths start at `src/foreblocks/`. Put reusable model behavior there. Keep timing harnesses in `benchmarks/` and dataset-specific reproduction commands in `experiments/`.

## Following a forecast

- Start with `processing/core/preprocessing.py` for pipeline execution. Automatic configuration uses the diagnostics and method selection in `processing/core/profile.py`.
- Follow `models/forecasting.py` into `models/decoding.py` for decoder strategies and teacher forcing.
- For prediction intervals, start with `training/conformal/engine.py`. The same directory contains score calculations in `scores.py` and sequential and batch updates in `online.py`.

## Package organization (tiered layout)

| Tier | Package | What lives here |
| --- | --- | --- |
| compute | `foreblocks/kernels/` | Triton/CUDA kernels, no `nn.Module` API surface |
| ops | `foreblocks/ops/` | Tensor ops and execution dispatch on top of `kernels/` |
| integrations | `foreblocks/integrations/` | Optional external backends (flash-linear-attention, RAVEN) |
| primitives | `foreblocks/nn/` | Reusable `nn.Module` primitives — attention, transformer, blocks, heads, moe, routing, sequence, normalization, embeddings, graph |
| models | `foreblocks/models/` | Fully assembled models + composition, incl. `baselines/`, `kan/`, `anomaly/` |
| training/evaluation | `foreblocks/training/`, `foreblocks/evaluation/` | Training loop, config, and evaluation/benchmarking |
| applications | `foreblocks/studio/` | Studio backend (node/spec discovery) — no heavy deps |

Conventions:

- `kernels/` is pure compute. If it imports `torch.nn` as an API surface, it belongs in `nn/`.
- `nn/blocks/` holds research blocks; `models/baselines/` holds the named end-to-end models.
- `models/anomaly/` is nested under `models/` because it's an applications layer built on `models/`+`nn/`, not a foundational tier.
- `studio/` avoids the naming collision with the `apps/webui` frontend it serves specs to.
- The local Studio launcher reads built assets from `apps/webui/dist/` in a source checkout.
- `src/mltracker/mltracker_data/`: prefer `.foreblocks/mltracker_data`, `~/.foreblocks/mltracker_data`, or an explicit user-configured run directory rather than the package tree.

## `foretools/`

| Path | Purpose |
| --- | --- |
| `foretools/tsgen/` | Synthetic time-series generation |
| `foretools/bohb/` | BOHB, TPE configuration, pruning, and optimization plots |
| `foretools/foreminer/` | Exploratory analysis and diagnostics |
| `foretools/fengineer/` | Feature engineering: `transformers/`, `selectors/`, `filters/` |
| `foretools/decomposition/` | Signal decomposition: `emd/` (EMD/EEMD/CEEMDAN/VMD), `ewt/` (Empirical Wavelet Transform) |
| `foretools/stats/` | Standalone statistical utilities: mutual information, distance correlation, HSIC, Bayesian Blocks binning |
| `foretools/arima/` | ARIMA model utilities |
| `foretools/benchmarking/` | Benchmarking frameworks |
| `foretools/tsaug/` | AutoDA-Timeseries: automated data augmentation with adaptive policy |

## `projects/`

Standalone sub-projects that live in this repository but are not part of the `foreblocks`
distribution (no entry in `pyproject.toml`, not importable as `foreblocks.*`):

| Path | Purpose |
| --- | --- |
| `projects/tree/` | ForeTree — standalone C++23/CUDA tree-model library (histogram splitting), pybind bindings, own CMake build |
| `projects/scheduling/` | Neural schedulers (RL/GNN) for the Offline Nanosatellite Task Scheduling (ONTS) problem |

## Recommended entry points by task

| Task | Entry point |
| --- | --- |
| Training a baseline model | [`README.md`](https://github.com/lseman/foreblocks/blob/main/README.md), [Getting Started](../getting-started) |
| Understanding architecture composition | [`src/foreblocks/models/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/models) |
| Working with graph forecasting | [`src/foreblocks/models/graph.py`](https://github.com/lseman/foreblocks/blob/main/src/foreblocks/models/graph.py), [`src/foreblocks/nn/graph/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/nn/graph) |
| Writing Triton kernels | [`src/foreblocks/kernels/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/kernels) |
| Configuring runs | [`src/foreblocks/models/config.py`](https://github.com/lseman/foreblocks/blob/main/src/foreblocks/models/config.py) (`ModelConfig`), [`src/foreblocks/training/config.py`](https://github.com/lseman/foreblocks/blob/main/src/foreblocks/training/config.py) (`TrainingConfig`) |
| Building dataloaders | [`src/foreblocks/data/dataset.py`](https://github.com/lseman/foreblocks/blob/main/src/foreblocks/data/dataset.py) |
| Adding preprocessing logic | [`src/foreblocks/processing/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/processing) |
| Exploring transformer internals | [Stack and layer map](../../src/foreblocks/nn/transformer/README.md), [component validation](../../src/foreblocks/nn/transformer/config/validation.py), [attention configuration](../../src/foreblocks/nn/transformer/config/attention.py) |
| Changing multi-head attention | [Attention map](../../src/foreblocks/nn/attention/README.md), [module construction](../../src/foreblocks/nn/attention/construction/modules.py), [QKV pipeline](../../src/foreblocks/nn/attention/preparation/pipeline.py) |
| Adding a linear attention backend | [Aliases and state keys](../../src/foreblocks/nn/attention/_linear_backends.py), [wrapper options](../../src/foreblocks/nn/attention/algorithms/linear/wrapper.py), [transformer registration](../../src/foreblocks/nn/transformer/attention_backends.py) |
| Working on architecture search | [`src/darts/`](https://github.com/lseman/foreblocks/tree/main/src/darts) |
| Using SSM / Mamba-style blocks | [`src/foreblocks/nn/sequence/mamba/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/nn/sequence/mamba) |
| Anomaly detection | [`src/foreblocks/models/anomaly/`](https://github.com/lseman/foreblocks/tree/main/src/foreblocks/models/anomaly) |
| Generating synthetic data | [`src/foretools/tsgen/`](https://github.com/lseman/foreblocks/tree/main/src/foretools/tsgen) |
| Running hyperparameter search | [`src/foretools/bohb/`](https://github.com/lseman/foreblocks/tree/main/src/foretools/bohb) |
| Augmenting training data adaptively | [`src/foretools/tsaug/`](https://github.com/lseman/foreblocks/tree/main/src/foretools/tsaug) |

## Related pages

- [System Overview](../architecture/system-overview)
- [Public API](public-api)
- [Foretools Overview](../foretools/index)
- [Documentation Workflow](../contributing/docs-workflow)
