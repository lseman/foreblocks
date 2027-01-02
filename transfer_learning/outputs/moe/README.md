# A residual patch Transformer for reservoir forecasts

**Development recommendation.** Keep the single output head. On the expanded 2026 panel it reduced geometric mean MSE by 13.53% against local ridge when scoring raw measurements. The mixture of experts offered no improvement over this simpler head.

## Model

For each site, fit a local ridge forecast of changes one to five hours ahead using 49 centered levels. Select the penalty on local validation, including persistence as a candidate. Retain the fitted model unchanged throughout the forecast window.

Divide the last 168 clipped hourly changes and the ridge forecast by the recent root mean square change, with a floor of 0.05 in training-scale units. Project seven daily patches and four six-hour patches from the last day into 32 dimensions. A query token combines the latest six changes with the five ridge forecasts. Add learned positions and apply one four-head Transformer encoder layer with a 64-unit feed-forward block. The final query representation feeds a zero-initialized output layer after a hidden GELU layer. Average opposite-sign predictions with sign restored, undo the scale, and add the correction to ridge.

Training uses 20 donor reservoirs per quarter. Each donor episode fits ridge with 720 hours of history, including 180 hours for validation, then supplies errors from the next 720 hours. The network learns these future residuals with smooth L1 loss, sign augmentation and 1,200 AdamW updates. It receives no neural fine-tuning on evaluation targets. The target only fits its own ridge. The mixture variant routes to three learned residual vectors and a zero correction. The local control sees only the query and lacks temporal attention.

## Results on raw measurements

| Correction | MSE ratio vs. ridge | Site bootstrap 95% interval | Pairs improved | Mean RMSE |
|---|---:|---:|---:|---:|
| None | 1.0000 | — | — | 3.3524 |
| Query-only network | 0.9648 | 0.9515–0.9782 | 308/457 | 3.2881 |
| Transformer with mixture | 0.8653 | 0.8475–0.8830 | 398/457 | 3.1435 |
| Transformer with single head | 0.8647 | 0.8470–0.8825 | 399/457 | 3.1432 |

The single-head model improved 125 of 132 reservoirs after averaging within each site. Its MSE ratios by quarter were 0.8524, 0.8556, 0.8616 and 0.8885. The October window ends in November. Mean RMSE in original units fell 6.24%. Large archived levels affect absolute errors. For example, PPPRNP's guarded levels reached 1,857.5 in the final window. No observations were removed from the main comparison based on magnitude.

The original 32-pair pilot used guarded targets. The single-head ratio there was 0.8397. On the expanded panel with guarded targets the ratio was 0.8610 against local ridge, 0.8528 against ridge augmented with 168 changes, and 0.8614 against validation selection between these ridge models. Restricting the panel after inspection to 315 pairs whose cached levels stayed between 0 and 100 gave 0.8548 against local ridge. This range check is exploratory. Raw scoring changes only the held-out labels and reuses the same trained weights and guarded model inputs.

## Interpretation

Each quarter excludes its eight pilot targets and 20 donors from the expanded evaluation. A reservoir can have different roles in other quarters. Each pair averages log MSE ratios across three seeds, then pairs receive equal weight. RMSE averages unscaled site-quarter-seed roots. Intervals resample whole reservoirs 10,000 times conditional on observed dates and fitted models. They do not cover uncertainty from future periods, donor sampling or model selection. The dates were used for development. A fresh evaluation with a frozen model, matched target-only neural control and time-aware inference is needed to isolate transfer and confirm generalization.

## Reproduction

From revision3 run `sh run_moe.sh` with CUDA, the existing A2026 cache, environment and original pilot CSVs. This regenerates checkpoints and scores. Run `../../.venv/bin/python test_ridge_moe.py` from that directory to check ridge agreement and isolation of future labels. The plain checkpoints use `ResidualMoE(mixture=False)`. In the CSV files, plain denotes the single head, attention the mixture, local the query-only network, and half a half-strength correction.

[Architecture](../../revision3/ridge_moe.py) · [Results](summary.csv) · [Controls](checks.log) · [Reporting code](../../revision3/moe_report.py)
