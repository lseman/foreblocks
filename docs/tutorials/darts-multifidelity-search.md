---
title: Run A DARTS Search
description: Multi-fidelity search workflow — configure trainer, run search, inspect candidates.
editLink: true
---

# Run A DARTS Search

This tutorial shows the intended end-to-end DARTS workflow in ForeBlocks: configure a search trainer, run a small multi-fidelity search, inspect the promoted candidates, and optionally analyze the final run.

## Install

Core DARTS workflow, including the analyzer:

```bash
pip install "foreblocks[darts]"
```

At this point you have a search controller, not just a single model. It knows how to generate candidates, train searched models, derive discrete architectures, and retrain the best one.

## Step 2: run a small multi-fidelity search

```python
results = trainer.multi_fidelity_search(
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    num_candidates=12,
    search_epochs=8,
    final_epochs=40,
    max_samples=32,
    top_k=4,
    use_amp=False,
)
```

The most useful keys are:

- `final_model`: retrained fixed model
- `best_candidate`: the promoted/search-trained winner
- `final_results`: metrics and training information
- `trained_candidates`: per-candidate search artifacts

## Step 4: save the winning discrete model

```python
trainer.save_best_model("best_darts_model.pth")
```

### Bilevel search for one candidate

```python
from darts import DARTSTrainConfig

train_config = DARTSTrainConfig(
    epochs=15,
    arch_learning_rate=3e-3,
    model_learning_rate=1e-3,
)
search_run = trainer.train_darts_model(
    model=candidate_model,
    train_loader=train_loader,
    val_loader=val_loader,
    train_config=train_config,
)
```

### Retrain that fixed model

```python
final_run = trainer.train_final_model(
    model=fixed_model,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    epochs=50,
)
```

Use this when you want:

- architectural feature summaries
- simple statistical inspection of promoted candidates
- plots that help explain why some candidates won

## Reading the result like a practitioner

Focus on these questions:

1. Did zero-cost ranking surface plausible candidates?
2. Did the promoted models improve after short DARTS training?
3. Did the final retrained model preserve that advantage?
4. Did the search collapse onto one family too early?

If the answer to any of those is no, tighten the search space before you increase the budget.

## Related pages

- [DARTS Guide](../darts)
- [DARTS Search Pipeline](../architecture/darts-pipeline)
- [Troubleshooting](../troubleshooting)

## Hardware-aware search

Pass `hardware_latency_weight` and `hardware_memory_weight` to
`trainer.multi_fidelity_search(...)` to add both costs to the architecture
objective. Both weights default to zero. The weights specify the loss penalty
per millisecond and per MiB, respectively. Set
`hardware_profile_batch_size` to your intended inference batch size and
`hardware_profile_repeats` to the number of timed trials per operation.

The search profiles each distinct operation shape on the selected device and
reuses those measurements across candidates. CUDA profiling uses median event
latency and measures peak temporary allocation above the resident model and
input. CPU profiling uses output storage as a proxy for temporary memory.
The differentiable objective sums probability-weighted operation costs across
searchable edges. Whole-model inference latency and peak VRAM should be
measured separately on the resulting model.

With profiling enabled, the search result includes the measured
`hardware_profile["operations"]` table. For CUDA peak telemetry across the
entire run, take the maximum of `torch.cuda.max_memory_allocated(device)` and
`hardware_profile["cuda_peak_bytes_before_last_reset"]`. The profiler resets
the CUDA counter to isolate each operation.
