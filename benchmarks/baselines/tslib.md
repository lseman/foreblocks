# Time-Series-Library comparison

For the new reference implementations, see [paper architectures and verified results](paper.md). The comparisons below describe the original Foreblocks variants.

The comparison uses [THUML revision 4e938a1](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e/models).
The benchmark can run the original Python modules directly. The Foreblocks
package has no dependency on that checkout.

## Reproduce

Use a trusted checkout. Python imports and executes its code. Install the
checkout's dependencies in a benchmark environment with Foreblocks. The
verification used PyTorch 2.14, NumPy, SciPy, SymPy, einops and
reformer-pytorch 1.4.4. Run from the Foreblocks root.

```sh
git clone https://github.com/thuml/Time-Series-Library.git /tmp/ts-lib
git -C /tmp/ts-lib checkout 4e938a1767106324dd753b2a44832bf870a0252e
export PYTHONPATH=src:/tmp/ts-lib
python benchmarks/baselines/verify_tslib.py
python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --tslib DLinear TSMixer SegRNN LightTS PatchTST TimeMixer TimeXer
python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --audit
```

The [benchmark guide](README.md) describes the dataset and split.
The [adapter](tslib.py) feeds 96 observations, a decoder prefix of 48 observed
steps and a zero-filled forecast region. No future targets are passed.
TFT gets zero calendar features and its historical placeholder is removed.
The adapter also supports FreTS, PAttn, Transformer and MultiPatchFormer.
Use `--tslib` with the exact names in the adapter.

## What passed

All 16 paired model families and five extra upstream models returned finite
forecasts with shape (2, horizon, 7) and finite gradients for participating
parameters at horizons 24 and 96. The checker also differentiates local
outputs with respect to their inputs. Several upstream models normalize in
place, which breaks input differentiation under this PyTorch version.
The upstream smoke checks therefore use ordinary inputs. These checks
establish basic execution only.

[Matched-weight checks](verify_tslib.py) compare forecasts and input gradients
against a shared random probe with absolute and relative tolerances of 1e-5.
Eight cases passed across the two horizons.

| Model | Conditions for numerical agreement |
| --- | --- |
| DLinear | Match shared or individual weights and set `padding_mode="replicate"` with kernel 25. Foreblocks defaults to reflection and different initialization. |
| TSMixer | Set `variant="tslib"` to use two dense layers on each axis without window or layer normalization. The default normalized model is a separate variant. |
| SegRNN | Use matching segment and hidden sizes. Both implementations share a GRU between history encoding and parallel decoding. |

## Remaining architectural differences

Use the upstream adapter when exact reference behavior is required.

| Family | Foreblocks implementation |
| --- | --- |
| Autoformer | Local autocorrelation blocks and decoder input construction. |
| CrossFormer | Temporal and channel cross-attention with a pooled head rather than THUML's segmented hierarchy. |
| ETSformer | Moving-average trend and seasonal transformer branches. No equivalent to the full upstream growth and damping stack. |
| FEDformer | Local Fourier blocks and trend extrapolation. Frequency selection and parameter mappings are unverified. |
| Informer | Pooled encoder-only head. It does not reproduce the upstream encoder-decoder. |
| iTransformer | Pooled by default. The per-variable head can restore channel statistics, with different embeddings and backbone. |
| NonStationaryTransformer | Local tau and delta projectors and attention layers. Weight correspondence is unverified. |
| PatchTST | Optional flattening and reversible normalization. The upstream patch padding and encoder differ. |
| TemporalFusionTransformer | Variable selectors and transformer backbone. THUML uses recurrent history and future encoders. Foreblocks accepts unshifted teacher targets and shifts them internally. |
| TiDE | Target-only variant. THUML also encodes dynamic features. |
| TimeMixer | Foreblocks mixes embedded scales and optionally normalizes the original window. THUML uses per-scale normalization. |
| TimesNet | Foreblocks pools periodic features for prediction. THUML extends the temporal dimension before its periodic blocks. |
| TimeXer | Pooled patch and global tokens with a channel projection. The upstream readout flattens token features. |

N-HiTS, N-BEATS, ModernTCN and SOFTS have no corresponding model file in
this revision. Their local tests cannot establish upstream parity.

## ETTh1 follow-up

Mean standardized MSE over seeds 0, 1 and 2 at 96 hours after 100 Adam
updates. See [original local runs](extended.csv), [additional local runs](audit.csv)
and [THUML runs](tslib.csv). Models differ in dropout, widths, initialization and
architecture. The same optimizer budget does not make these controlled
architecture ablations.

| Family | Foreblocks default head in extended run | Foreblocks opt-in configuration | THUML |
| --- | ---: | ---: | ---: |
| PatchTST | 0.7101 | 0.4283 | 0.4017 |
| TimeMixer | 0.8232 | 0.4558 | 0.4126 |
| TimeXer | 1.1833 | 0.7030 | 0.4072 |

The opt-in runs use `instance_norm_time=True`. PatchTST also uses
`output_mode="flatten"` and `input_len=96`. TimeMixer and TimeXer require
matching channel counts for reversible normalization. SegRNN produced the same
MSE and MAE as upstream to six decimal places for each seed. The larger
TimeXer gap warrants investigation before using it as a proxy for THUML.
