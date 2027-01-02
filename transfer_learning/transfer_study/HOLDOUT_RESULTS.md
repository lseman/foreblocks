# 2026 temporal replication

The prespecified seven-day neural transfer test passed. With identical pooled regression, pretrained weights reduced equal-site mean RMSE by 0.000451 (0.19%) versus random initialization. Five sites improved. Paired 95% intervals for transfer minus random initialization were [-0.000721, -0.000125] at 168 hours, [-0.000698, -0.000165] at 72 and [-0.000670, -0.000214] at 24.

| Model | 7 days | 30 days | 90 days |
|---|---:|---:|---:|
| Target-only ridge | 0.213108 | 0.211959 | 0.202697 |
| Target-only transformer | 0.213128 | 0.211947 | 0.202687 |
| Extended target-only transformer | 0.260507 | 0.220585 | 0.202953 |
| Local ridge + pretrained network | 0.212758 | 0.211485 | 0.202548 |
| Pooled ridge | 0.241655 | 0.219285 | 0.206953 |
| Pooled ridge + random initialization | 0.241664 | 0.219269 | 0.206947 |
| Pooled ridge + pretrained network | 0.241213 | 0.218858 | 0.206781 |
| Previous joint transformer | 0.241547 | 0.219095 | 0.206735 |

The frozen joint candidate lost to target-only training on mean RMSE at every budget. Its differences from the previous joint model were inconclusive. The secondary local ridge + pretrained network arm had the lowest mean RMSE throughout. Against target-only transformer training its weekly-block intervals excluded zero at 7 and 30 days but included zero at 90. The extended control matches updates and batch sizes. Repeated training on a small sample can overfit. These comparisons do not establish superiority over every tuned target-only schedule.

Each of six sites had 5,852 valid April–November origins. PPJURU had 597 and 2,037 training windows at 30 and 90 days, 69 fewer than other sites. All had 114 at seven days. At seven days the joint model beat target-only training at five sites, but PPJURU RMSE rose from 0.717911 to 0.914397. Its observed useful volume on June 14 at 11, 12 and 13 nominal hours was 48.30, 3.29 and 48.06. The cause remains unverified. No readings were removed. Evaluate robustness on fresh data before promoting the local regression variant.

## Reproduction

From transfer_study use the README environment with January–November 2026 ONS CSVs alongside the 2025 files. Run the following commands in order. Training replaces local forecasts. Scoring alone verifies the supplied predictions against raw observations and regenerates tables.

    export PYTHONPATH=../causal_eval OPENBLAS_NUM_THREADS=1
    sha256sum -c holdout.sha256
    python holdout.py
    python holdout_score.py
    python -m unittest

See HOLDOUT.md for the frozen design and results/holdout for raw input hashes, forecast arrays, seed-level scores and all secondary intervals. The hash manifest covers the protocol, core training files and weights. It is a local record, not an external registration. The study used previously excluded dates at the same sites. Confidence intervals condition on those sites.
