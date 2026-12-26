# Forecasting with the paper architectures

Use `foreblocks.models.baselines.paper` for the 13 fixed-window architectures
below. Existing imports under `foreblocks.models.baselines` keep the earlier
model variants and checkpoint layouts. Train a new model or use matching
reference weights when switching architectures.

```python
import torch
from foreblocks.models.baselines import paper

cfg = paper.ForecastConfig(seq_len=96, pred_len=24, enc_in=7)
model = paper.TimeXer(cfg)
prediction = model(torch.randn(2, 96, 7))
assert prediction.shape == (2, 24, 7)
```

The inputs are batch, observed steps and variables. The model builds its
own decoder inputs using only observations and zero forecast placeholders.
For TimeXer with `features="MS"`, put the target last. The other channels
form its exogenous history. The result has one output channel.

For calendar inputs pass `past_features=` with shape (batch, seq_len, F).
Models that consume known future inputs also require `future_features=`
with shape (batch, pred_len, F). Only include variables available at the
forecast origin. Hourly continuous time encoding uses four features.
TimeXer and ITransformer can consume arbitrary additional history tokens.

| Class | Core computation | Optional time features |
| --- | --- | --- |
| TimeXer | Per-variable patches, global tokens and exogenous cross-attention | Past |
| Informer | ProbSparse attention, encoder distillation and parallel decoder | Past and future |
| ETSformer | Causal embedding, spectral extrapolation, exponential smoothing and growth damping | Past in THUML mode |
| CrossFormer | Dimension-wise segments, router attention, hierarchical merging and multiscale decoder | None |
| Autoformer | Lag aggregation and progressive seasonal decomposition | Past and future |
| FEDformer | Learned Fourier mixing and frequency-domain cross-attention | Past and future |
| ITransformer | Inverted variable tokens and per-variable horizon projection | Past |
| NonStationaryTransformer | Learned scale and shift for de-stationary attention | Past and future |
| PatchTST | Channel-independent patches, encoder and flattened head | None |
| TemporalFusionTransformer | Variable selection, recurrent history and future encoders, shared-value attention and gating | Past and future |
| TiDE | Dense residual encoder, temporal covariate decoder and linear skip | Past and future |
| TimeMixer | Scale-wise normalization, bottom-up seasonal and top-down trend mixing | Past |
| TimesNet | Frequency selection, periodic folding and 2D inception blocks | Past |

TFT accepts `static_indices` in the configuration and uses the first observation
of those channels for static context. The optional constructor argument
`quantiles=(0.1, 0.5, 0.9)` adds a final quantile axis. Train that head with
a quantile loss. The reference comparison uses point predictions.

## Reference scope

The package adapts the MIT-licensed [THUML forecasting code](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e/models).
The four priority paths were also checked directly against the authors' repositories.

- [TimeXer](https://github.com/thuml/TimeXer/tree/76011909357972bd55a27adba2e1be994d81b327) was checked for both multivariate and last-target prediction. Use a context divisible by patch length to reproduce the reference. For other lengths the local patches align with the latest observation.
- [Informer](https://github.com/zhouhaoyi/Informer2020/tree/29f2a739226a509202a092b464163da81fa74960) uses full decoder cross-attention by default. ProbSparse query sampling also occurs during evaluation. Reset the Torch seed to replay it.
- [Crossformer](https://github.com/Thinklab-SJTU/Crossformer/tree/c10c8eadb153d1dd9798250967747ca3ebb81383) uses a learned segment projection, left replication for incomplete windows and a two-segment merge in this configuration.
- [ETSformer](https://github.com/salesforce/ETSformer/tree/082555c3638d80dcc7655fc5f316b5a18fd93867) uses a causal width-three convolution. Its FFT convolution uses power-of-two padding to avoid a SciPy dependency.

Set `tslib_compat=True` for THUML's Informer attention layout, Crossformer
patch embedding, ETSformer input embedding and TiDE decoder. The default
TiDE path omits scalar output normalization, consistent with the
[Google implementation's default](https://github.com/google-research/google-research/blob/master/tide/models.py).
Normalizing a single scalar removes the decoder signal. The THUML path
retains this behavior for reproducibility.

FEDformer implements the Fourier branch. Foreblocks saves frequency indices
in checkpoints. Importing THUML weights requires the original frequency
selection, which its state dictionary omits. The verification script copies
those indices from the live reference. For TFT it omits frozen per-variable
calendar tables unused by the forecast. Tests check finite inputs and
selected configurations. They do not establish equivalence for every setting,
training recipe or task.

## Reproduce numerical checks

Run each trusted checkout in a fresh Python process at the revisions above.
Install its dependencies separately. From the Foreblocks root run the
following commands with paths to the corresponding repositories.

```sh
PYTHONPATH=src:/path/to/TimeXer python benchmarks/baselines/verify_paper.py TimeXer
PYTHONPATH=src:/path/to/Informer2020 python benchmarks/baselines/verify_paper.py Informer
PYTHONPATH=src:/path/to/Crossformer python benchmarks/baselines/verify_paper.py CrossFormer
PYTHONPATH=src:/path/to/ETSformer python benchmarks/baselines/verify_paper.py ETSformer
PYTHONPATH=src:/path/to/Time-Series-Library python benchmarks/baselines/verify_paper.py tslib
```

[The checker](verify_paper.py) copies weights, replays attention sampling,
compares predictions, then backpropagates a shared random probe through
both models and compares parameter gradients. Absolute and relative tolerances
are 1e-5. All 36 comparisons passed on CPU for horizons 24 and 96. The authors'
cases use two layers, and the THUML cases use one. See the [previous audit](tslib.md)
for DLinear, SegRNN and TSMixer equivalence conditions.

## ETTh1 pilot

[Per-seed scores](paper.csv) use the [extended benchmark split](README.md)
with 96 hours of history, a 96-hour horizon, all seven channels and no
calendar inputs. Each run used 100 Adam updates, batch size 32, width 32,
one encoder and one decoder layer where applicable, no distillation or dropout,
and seeds 0, 1 and 2. Elapsed times include contention from concurrent CPU runs.
These are fixed-budget diagnostics. They do not reproduce published accuracy.

```sh
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --paper TimeXer CrossFormer Informer ETSformer Autoformer FEDformer ITransformer NonStationaryTransformer PatchTST TemporalFusionTransformer TiDE TimeMixer TimesNet
```

| Model | MSE | MAE |
| --- | ---: | ---: |
| Autoformer | 0.5081 | 0.4700 |
| CrossFormer | 0.6198 | 0.5384 |
| ETSformer | 0.5669 | 0.5212 |
| FEDformer | 0.5247 | 0.5002 |
| ITransformer | 0.4371 | 0.4384 |
| Informer | 0.9342 | 0.7231 |
| NonStationaryTransformer | 0.7253 | 0.5805 |
| PatchTST | 0.4017 | 0.4089 |
| TemporalFusionTransformer | 0.7003 | 0.5544 |
| TiDE | 0.4207 | 0.4245 |
| TimeMixer | 0.4126 | 0.4203 |
| TimeXer | 0.4072 | 0.4123 |
| TimesNet | 0.4057 | 0.4224 |
