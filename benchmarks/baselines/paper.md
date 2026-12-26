# Forecasting with the paper architectures

The 20 fixed-window models below use a shared ForecastConfig. Import them
directly from baselines. The earlier simplified constructors and the paper
namespace have been removed. Retrain old variants or load matching weights.

```python
import torch
from foreblocks.models.baselines import ForecastConfig, TimeXer

cfg = ForecastConfig(seq_len=96, pred_len=24, enc_in=7)
model = TimeXer(cfg)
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
| SparseTSF | Local aggregation and cross-period projection | None |
| CycleNet | Learned cycle subtraction, residual forecasting and cycle restoration | Required cycle index |
| TQNet | Learned temporal queries and cross-channel attention | Required cycle index |
| GTR | Global temporal retrieval with convolutional fusion | Required cycle index |
| MultiPatchFormer | Four patch scales, temporal and channel attention, eight successive predictions | None |
| TimeXer | Per-variable patches, global tokens and exogenous cross-attention | Past |
| Informer | ProbSparse attention, encoder distillation and parallel decoder | Past and future |
| ETSformer | Causal embedding, spectral extrapolation, exponential smoothing and growth damping | None |
| CrossFormer | Dimension-wise segments, router attention, hierarchical merging and multiscale decoder | None |
| Autoformer | Lag aggregation and progressive seasonal decomposition | Past and future |
| FEDformer | Learned Fourier mixing and frequency-domain cross-attention | Past and future |
| ITransformer | Inverted variable tokens and per-variable horizon projection | Past |
| NonStationaryTransformer | Learned scale and shift for de-stationary attention | Past and future |
| PAttn | Independent patches, one attention layer without positional embeddings and a flat head | None |
| TimeFilter | Non-overlapping patches, adaptive graph filtering and expert routing | None |
| PatchTST | Channel-independent patches, encoder and flattened head | None |
| TemporalFusionTransformer | Variable selection, recurrent history and future encoders, shared-value attention and gating | Past and future |
| TiDE | Dense residual encoder, temporal covariate decoder and linear skip | Past and future |
| TimeMixer | Scale-wise normalization, bottom-up seasonal and top-down trend mixing | Past |
| TimesNet | Frequency selection, periodic folding and 2D inception blocks | Past |

See the [periodic model guide](periodic.md) for phase indexing, supported
window lengths, reference checks and ETTh1/ETTh2 results.

TFT accepts `static_indices` in the configuration and uses the first observation
of those channels for static context. The optional constructor argument
`quantiles=(0.1, 0.5, 0.9)` adds a final quantile axis. Train that head with
a quantile loss. The reference comparison uses point predictions.

## Reference scope

The package adapts the MIT-licensed [THUML forecasting code](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e/models).
Five architectures were also checked directly against the authors' repositories.

- [TimeXer](https://github.com/thuml/TimeXer/tree/76011909357972bd55a27adba2e1be994d81b327) was checked for both multivariate and last-target prediction. Use a context divisible by patch length to reproduce the reference. For other lengths the local patches align with the latest observation.
- [Informer](https://github.com/zhouhaoyi/Informer2020/tree/29f2a739226a509202a092b464163da81fa74960) uses full decoder cross-attention by default. ProbSparse query sampling also occurs during evaluation. Reset the Torch seed to replay it.
- [Crossformer](https://github.com/Thinklab-SJTU/Crossformer/tree/c10c8eadb153d1dd9798250967747ca3ebb81383) uses a learned segment projection, left replication for incomplete windows and a two-segment merge in this configuration.
- [ETSformer](https://github.com/salesforce/ETSformer/tree/082555c3638d80dcc7655fc5f316b5a18fd93867) uses a causal width-three convolution. Its FFT convolution uses power-of-two padding to avoid a SciPy dependency.

TiDE uses the channel index as series identity, four decoder features per step
and separate feature-major history and future vectors. Keep the series order
fixed. Set `use_norm=False` to disable reversible affine scaling. This path
supports continuous calendar features. It omits scalar output normalization,
consistent with the
[Google implementation's default](https://github.com/google-research/google-research/blob/master/tide/models.py).
Normalizing a single scalar removes the decoder signal.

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
PYTHONPATH=src:/path/to/TimeFilter python benchmarks/baselines/verify_paper.py TimeFilter
PYTHONPATH=src:/path/to/TimeXer python benchmarks/baselines/verify_paper.py TimeXer
PYTHONPATH=src:/path/to/Informer2020 python benchmarks/baselines/verify_paper.py Informer
PYTHONPATH=src:/path/to/Crossformer python benchmarks/baselines/verify_paper.py CrossFormer
PYTHONPATH=src:/path/to/ETSformer python benchmarks/baselines/verify_paper.py ETSformer
PYTHONPATH=src:/path/to/Time-Series-Library python benchmarks/baselines/verify_paper.py tslib
```

[The checker](verify_paper.py) copies weights, replays attention sampling,
compares predictions, then backpropagates a shared random probe through
both models and compares parameter gradients. Absolute and relative tolerances
are 1e-5. All 34 comparisons passed on CPU for horizons 24 and 96. The authors'
cases use two layers, and the THUML cases use one. See the [previous audit](tslib.md)
for DLinear and SegRNN checks.

[TimeFilter](https://github.com/TROUBADOUR000/TimeFilter/tree/dffde87e4fff0fdeeebbacde03dc1e432e15b3a1)
is checked in evaluation mode against THUML and in training mode against
the authors, including their noisy routing and loss. Choose a patch length
that divides the input length. The graph size grows quadratically with the
total number of patches across all channels. Train the router with the
auxiliary loss, as in the ETTh1 runner.

```python
from foreblocks.models.baselines import TimeFilter

model = TimeFilter(cfg)
history = torch.randn(2, 96, 7)
target = torch.randn(2, 24, 7)
prediction, routing_loss = model(history, return_aux=True)
loss = torch.nn.functional.mse_loss(prediction, target) + 0.05 * routing_loss
```

[PAttn](https://arxiv.org/abs/2406.16964) always uses a single encoder layer.
It shares the attention implementation with PatchTST.

## ETTh1 pilot

The original TiDE row predates the series embedding. See [current results](audited.csv)
for TiDE, PAttn and TimeFilter. Use revision `c011c98` to reproduce the earlier pilot.

[Per-seed scores](paper.csv) use the [extended benchmark split](README.md)
with 96 hours of history, a 96-hour horizon, all seven channels and no
calendar inputs. Each run used 100 Adam updates, batch size 32, width 32,
one encoder and one decoder layer where applicable, no distillation or dropout,
and seeds 0, 1 and 2. Elapsed times include contention from concurrent CPU runs.
These are fixed-budget diagnostics. They do not reproduce published accuracy.

```sh
PYTHONPATH=src python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --models TimeXer CrossFormer Informer ETSformer Autoformer FEDformer ITransformer NonStationaryTransformer PatchTST TemporalFusionTransformer TiDE TimeMixer TimesNet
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
