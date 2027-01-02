# Transformer development results

The first pilot used eight eligible targets spaced through the alphabetically sorted site list in each 2026 quarter (October through November for the last window). There were 21 distinct sites across 32 target-quarter pairs. The first 20 other sites in each sorted list supplied 300 donor updates. Each target had a 720-hour history, including 180 hours for validation and the full 168-increment lookback. Each model received 50 target updates, plus the same validation-selected ridge correction. The scratch arm received no donor updates. The cache supplies eligibility and cleaned levels. This is a development exercise, with no independent test or population inference.

The multiscale model projects seven-bin patches with strided convolutions at 1, 2, 4, 8 and 24 hours, attends across the resulting 16 tokens, and adds a linear path. The single-scale control uses 24 hourly-resolution tokens. This control differs in parameter count and is not a replication of PatchTST.

The metric is the geometric mean of paired MSE ratios, averaging log ratios across three seeds within each pair. Lower than one favors the candidate.

| Multiscale transfer compared with | First pilot | Validation blend |
|---|---:|---:|
| Same model from scratch | 0.9806 | 0.9939 |
| Local ridge | 1.1837 | 1.0016 |
| Single-scale transfer | 1.0571 | 0.9966 |

After inspecting the first pilot we fitted a convex blend of the corrected neural forecast and ridge by least squares on validation, with identical rules for scratch and transfer. It improved over scratch in 21 of 32 pairs but still trailed ridge on average. Neither model qualifies for a superiority claim. No primary test was conducted on these development results.

Run from revision3 with the existing cache and environment. The commands overwrite pilot CSVs.

```sh
. ../revision2/env.sh
export PY
sh dev_transformer.sh
"$PY" dev_summary.py
sh dev_transformer.sh --blend
"$PY" dev_summary.py --blend
```
