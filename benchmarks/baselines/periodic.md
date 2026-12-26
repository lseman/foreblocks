# Periodic models and MultiPatchFormer

Use `ForecastConfig` from `foreblocks.models.baselines`. Each forecast returns
a tensor shaped (batch, prediction length, channels).

CycleNet, TQNet and GTR require one integer `cycle_index` per row. Following
the authors' loaders, supply the absolute step of the first forecast point.
The model takes the remainder modulo the period. Use the same origin for all
splits and carry the indices with the windows when shuffling. An hourly daily
cycle has 24 steps. Its phase requires only the timestamp, with no future values.

```python
import torch
from foreblocks.models.baselines import ForecastConfig, GTR

cfg = ForecastConfig(seq_len=96, pred_len=24, enc_in=7)
model = GTR(cfg, period=24)
history = torch.randn(3, 96, 7)
window_starts = torch.tensor([127, 8, 30])
forecast = model(history, cycle_index=window_starts + cfg.seq_len)
assert forecast.shape == (3, 24, 7)
```

- **CycleNet** subtracts a learned cycle and adds the extrapolated cycle back to the forecast. Choose `model_type="linear"` (default) or `"mlp"`.
- **TQNet** uses temporal queries to attend across channels. The history length must be divisible by four.
- **GTR** uses a shared convolution to fuse the retrieved series and observations. Set `individual=True` for independent channel filters. A grouped convolution evaluates them together.
- **SparseTSF** takes only the history. The period must divide the history and forecast lengths. It supports the same two projection types as CycleNet.
- **MultiPatchFormer** takes only the history. Use 96 history steps to align all four patch counts, width divisible by four and at least eight forecast steps. The final prediction chunk takes any remainder. The upstream numerical checks use horizons divisible by eight.

## Reproduce the numerical checks

Use trusted source checkouts in separate Python processes. The links pin the
tested revisions. No upstream checkout is required to run the local models.

| Model | Reference | Checks |
| --- | --- | ---: |
| SparseTSF | [lss-1138](https://github.com/lss-1138/SparseTSF/tree/956823c43739ffd95f89d0c2b3c73897a37a1c07) | 8 |
| CycleNet | [ACAT-SCUT](https://github.com/ACAT-SCUT/CycleNet/tree/d807e51fc2dcd143885ee639d97965a7ab0926f4) | 8 |
| TQNet | [ACAT-SCUT](https://github.com/ACAT-SCUT/TQNet/tree/15e19cb23483ed52398566c4baa959168cfffa57) | 8 |
| GTR | [macovaseas](https://github.com/macovaseas/GTR/tree/d94161906151bdc0c94f4d21c2b0ca356aeb3135) | 8 |
| MultiPatchFormer | [THUML](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e) | 4 |

```sh
for model in SparseTSF CycleNet TQNet GTR; do
  PYTHONPATH=src:/path/to/$model python benchmarks/baselines/verify_periodic.py "$model"
done
PYTHONPATH=src:/path/to/Time-Series-Library python benchmarks/baselines/verify_periodic.py MultiPatchFormer
```

All 36 CPU cases matched forecasts and active parameter gradients with
absolute and relative tolerances of 1e-5. Each model ran in training and
evaluation modes at 24 and 96 forecast steps. For phase-conditioned models
the checks use nonzero learned tables and 92 history steps to expose offsets.
Input gradients were also compared except for MultiPatchFormer, whose THUML
implementation normalizes in place. The local version omits unused upstream
layers and tests finite input gradients separately.

## Fixed-budget comparison

[Per-seed scores](periodic.csv) use the [ETT split](README.md) with 96 input
and 96 output hours, all seven channels, batch size 32, Adam at 0.001, and
1,000 updates per seed. Results average seeds 0, 1 and 2. The periodic models
use a 24-hour period, default projection types and shared GTR filters.

```sh
for dataset in ETTh1 ETTh2; do
  PYTHONPATH=src python benchmarks/baselines/etth1.py /path/to/$dataset.csv --steps 1000 --models SparseTSF CycleNet TQNet GTR DLinear MultiPatchFormer
done
```

| Model | ETTh1 MSE | ETTh1 MAE | ETTh2 MSE | ETTh2 MAE |
| --- | ---: | ---: | ---: | ---: |
| DLinear | 0.3878 | 0.3993 | 0.3558 | 0.4019 |
| SparseTSF | 0.4126 | 0.4144 | 0.3205 | 0.3617 |
| CycleNet | 0.3876 | **0.3956** | 0.2908 | **0.3399** |
| TQNet | 0.3903 | 0.3999 | 0.2953 | 0.3457 |
| GTR | **0.3821** | 0.3966 | **0.2886** | 0.3409 |
| MultiPatchFormer | 0.3878 | 0.4078 | 0.2988 | 0.3490 |

The two hourly datasets share a domain. Model sizes and regularization
differ. The budget was extended after a 100-update pilot, so treat these
results as exploratory. Timings include concurrent CPU runs.
