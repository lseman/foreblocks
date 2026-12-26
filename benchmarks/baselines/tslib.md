# Time-Series-Library comparison

For the new reference implementations, see [paper architectures and verified results](paper.md).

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
python benchmarks/baselines/etth1.py /tmp/ETTh1.csv --steps 100 --models DLinear TSMixer SegRNN
```

The [benchmark guide](README.md) describes the dataset and split.
The [adapter](tslib.py) feeds 96 observations, a decoder prefix of 48 observed
steps and a zero-filled forecast region. No future targets are passed.
TFT gets zero calendar features and its historical placeholder is removed.
The adapter also supports FreTS, TimeFilter, PAttn, Transformer and MultiPatchFormer.
Use `--tslib` with the exact names in the adapter.

The checker compares forecasts and input gradients using shared weights
for both DLinear projection modes and SegRNN at two horizons. Shape and
gradient smoke tests on other architectures establish basic functionality
only. TSMixer follows Google's normalized basic model and differs from THUML.
For historical benchmark data and settings see commit `0049c63`.
