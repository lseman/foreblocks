# Statistical report on transfer learning for reservoir forecasting

**2 January 2027 · Protocols 4 and 5 completed**

The multiscale MLP transfer pipeline reduced geometric mean squared error by **11.65% versus training from scratch** and **7.70% versus local ridge**. All five prespecified superiority comparisons passed Holm correction. The strongest evidence concerns the complete forecasting pipeline. A subsequent residual Transformer beat local ridge on the 2026 development panel. In the [Protocol 5 historical replication](#4-residual-transformer-temporal-replication), the frozen residual Transformer beat local ridge and direct PatchTST. Under identical target adaptation, donor pretraining beat random initialization.

## 1. Historical evaluation

The study covered 143 reservoirs across 24 quarters from 2013 through 2018. Each forecast predicted useful volume one through five hours ahead from the target reservoir’s own readings. The graph helped select sources for pretraining. Forecasting required no simultaneous donor readings.

The candidate, `both20`, alternated graph and absolute correlation rankings until it selected 20 distinct donors. A gated feed-forward network combined five resolutions of hourly changes with a linear forecast path. After 1,500 pretraining updates, the model received a target-specific ridge correction. The scratch network trained for 1,500 target updates and was scored directly. Because adaptation differed, this comparison cannot isolate the causal effect of pretrained initialization.

### Primary analysis

The complete panel contained 9,589 reservoir-quarter-budget observations. The primary analysis used 2,225 reservoir-quarter pairs eligible at all four budgets. For each pair, the scorer averaged log MSE ratios across three seeds and four budgets, then averaged across pairs and exponentiated. A ratio below one favors the candidate. Percentage reduction equals 100 × (1 − ratio).

The two-way bootstrap independently resampled reservoirs and quarters 10,000 times. The intervals below are pointwise 95% intervals for MSE ratios. Holm correction controlled the family of five two-sided tests at 5%. The win rate counts pairs where the candidate had lower error after averaging across seeds and budgets.

| Comparator | MSE ratio | 95% interval | Reduction | Win rate | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Training from scratch | 0.8835 | 0.8636–0.9036 | 11.65% | 79.7% | 0.0002 | 0.0010 |
| Target-only ridge | 0.9230 | 0.9065–0.9379 | 7.70% | 75.1% | 0.0002 | 0.0010 |
| 20 random donors | 0.9930 | 0.9873–0.9984 | 0.70% | 53.9% | 0.0088 | 0.0088 |
| Single-resolution network under transfer | 0.9808 | 0.9741–0.9875 | 1.92% | 65.9% | 0.0002 | 0.0010 |
| Pooled linear transfer using the same donors | 0.9828 | 0.9729–0.9934 | 1.72% | 60.1% | 0.0014 | 0.0028 |

The largest improvements came against target-only methods. The gain from informed donor selection was smaller and less consistent. The candidate beat random selection in 53.9% of pairs. Even against scratch, approximately one pair in five saw no improvement.

### Target history and transfer benefit

These secondary comparisons use every eligible pair at each budget. Intervals are unadjusted. Differences in eligibility limit direct comparisons between rows.

| Nominal target history | Pairs vs. scratch | Reduction vs. scratch | Ratio vs. scratch, 95% interval | Reduction vs. ridge |
|---|---:|---:|---:|---:|
| 336 hours (14 days) | 2,236 | 17.62% | 0.8238 [0.7940, 0.8542] | 9.61% |
| 720 hours (30 days) | 2,408 | 14.78% | 0.8522 [0.8245, 0.8803] | 6.72% |
| 2,160 hours (90 days) | 2,457 | 10.59% | 0.8941 [0.8713, 0.9161] | 7.03% |
| 7,000 hours (about 292 days) | 2,488 | 2.99% | 0.9701 [0.9549, 0.9852] | 8.99% |

The observed advantage over scratch declined as target history increased. The ridge comparison showed no similar monotonic pattern. No formal interaction test was performed.

### Donor selection and non-inferiority

Against pretraining on all available donors, the 20-donor candidate had a ratio of **1.0027** (95% interval 0.9978–1.0076). The upper bound fell below the prespecified 1.01 margin. The candidate therefore met the non-inferiority criterion despite a slightly higher point estimate of error.

Two secondary comparisons help interpret the graph’s contribution. Graph-only selection versus random yielded 1.006 (0.999–1.013). Combined selection versus correlation alone yielded 0.997 (0.992–1.002). Both intervals include one. The evidence supports the combined rule over random selection, while the incremental benefit of the graph remains uncertain.

## 2. Transformer evidence

### Prespecified six-site temporal replication

A separate experiment evaluated April–November 2026 at six familiar sites. With seven days of target fitting data, identical pooled regression and 12 matched target updates, pretrained weights lowered equal-site mean RMSE from 0.241664 to 0.241213 percentage points. The difference was **−0.000451 percentage points (0.19%)**, with a paired 95% interval of −0.000721 to −0.000125. Five sites improved. The bootstrap used 2,000 replicates, resampling three seeds and shared circular blocks of 168 hours. Inference is conditional on these six sites.

Local ridge achieved 0.213108, outperforming the pooled pretrained pipeline. The result supports a small initialization benefit under the matched setup. The earlier 15.3% reduction versus ridge in November–December 2025 combined neural and regression transfer and cannot be attributed to neural pretraining alone.

### Exploratory 2026 patch Transformer pilot

The pilot covered 32 target-quarter pairs across 21 distinct sites and three seeds. It used 20 donors, a 720-hour target history, 300 source updates and 50 matched target updates. Both neural arms received the same ridge correction. After inspecting the first pilot, we tested a convex blend with local ridge, fitting the weight on target validation data.

| Multiscale transfer compared with | Initial MSE ratio | Initial wins | Blended MSE ratio | Blended wins |
|---|---:|---:|---:|---:|
| Matched scratch | 0.9806 | 13/32 | 0.9939 | 21/32 |
| Local ridge | 1.1837 | 10/32 | 1.0016 | 19/32 |
| Single-scale transfer | 1.0571 | 9/32 | 0.9966 | 18/32 |

The blend reduced geometric mean MSE by 0.61% versus scratch but trailed ridge by 0.16%. The single-scale control differs from PatchTST. These exploratory results carry no confirmatory significance claim. In the separate [earlier graph-input study](revision2/final/primary.csv), the proposed model versus PatchTST yielded 0.9689 (0.8968–1.0536, Holm p = 1.0), leaving superiority unresolved.

### Residual Transformer follow-up

The [residual patch Transformer](outputs/moe/README.md) learned to correct local ridge using historical donor forecast errors. On raw observations in the expanded 2026 development panel, the single-head model reduced geometric mean MSE by **13.53%** (ratio 0.8647, reservoir-bootstrap 95% interval 0.8470–0.8825). It improved 399 of 457 reservoir-quarter pairs and 125 of 132 reservoirs. Mean RMSE fell from 3.3524 to 3.1432. The mixture version yielded a ratio of 0.8653. These exploratory intervals condition on observed dates. Model selection and the absence of a matched scratch arm limit inference about pretraining.

## 3. Data checks and limitations

- All 144 neural result files and 24 linear result files passed panel validation. The [amendment log](revision3/AMENDMENTS4.md) documents a constant-series exclusion after a singular-matrix failure.
- Zero linear errors at AMUHTP in April and October 2017 produced 16 non-finite log entries at 7,000 hours. Both pairs lacked shorter histories and were outside the primary set. The frozen scorer retained finite contrasts without adding an error floor. The 7,000-hour ridge comparison therefore used 2,486 pairs.
- Budgets describe training origins and validation. The earliest input can use up to 168 earlier level readings, and graph differencing uses one preceding reading. Strict cold-start performance remains untested.
- Adjacent quarters share fitting data. Resampling quarters independently may understate uncertainty from serial dependence.
- The historical analysis reports geometric MSE ratios. The six-site replication reports equal-site mean RMSE. Their percentage gains measure different quantities.

## 4. Residual Transformer temporal replication

**All three prespecified tests passed.** The single-head Transformer learned corrections to local ridge from earlier donor forecasts. Its frozen weights improved geometric mean MSE over ridge in all eight quarters and over direct PatchTST in seven. With 12 identical target updates, donor initialization improved over random initialization in all eight quarters.

### Design and inference

Protocol 5 used 720,484 forecast origins across 393 eligible reservoir-quarter pairs from 86 reservoirs during 2011–2012. Each origin supplied five hourly leads. We evaluated raw future measurements, with causal guarding for input histories. The local schedule comprised 540 fitting hours and 180 validation hours, including all lookback context. After ridge penalty selection, the two adaptation arms reused the validation segment for their 12 updates. No forecast-period labels entered adaptation.

For each quarter, the first 20 eligible donors in alphabetical order supplied earlier training episodes and were excluded from that quarter's target evaluation. The residual Transformer combined seven daily patches, four recent six-hour patches and a query containing recent changes and the local ridge forecast. Direct PatchTST received 168 relative levels reconstructed from the same clipped changes. Both networks trained for 1,200 donor updates on the same episodes. Only the residual pipeline used local ridge. This tests the two forecasting pipelines and cannot isolate the effect of the attention architecture.

We averaged log MSE ratios over three seeds and weighted eligible reservoir-quarter pairs equally. The 10,000 paired bootstrap draws resampled reservoirs and shared circular blocks of two consecutive quarters. Intervals are pointwise. Two-sided bootstrap sign probabilities reached the prespecified 0.0002 reporting floor in all three primary comparisons. Holm correction controlled the three-test family at 5%.

| Primary comparison | MSE ratio | 95% interval | Reduction | Pairs improved | Sites improved | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Frozen residual Transformer vs. ridge | 0.8664 | 0.8173–0.9102 | 13.36% | 344/393 | 84/86 | 0.0006 |
| Frozen residual Transformer vs. direct PatchTST | 0.9361 | 0.9006–0.9648 | 6.39% | 262/393 | 66/86 | 0.0006 |
| Adapted pretrained vs. matched scratch | 0.8704 | 0.8222–0.9126 | 12.96% | 358/393 | 84/86 | 0.0006 |

### Practical magnitude and limitations

Mean RMSE averaged over reservoir-quarter-seed observations was 1.9293 for ridge, 1.8399 for PatchTST, 1.8165 for frozen transfer, 1.8164 for adapted transfer and 1.9252 for scratch. Frozen transfer reduced mean RMSE by 5.84% versus ridge and 1.27% versus PatchTST. The matched pretraining benefit was 5.65% in mean RMSE. These percentages differ from the geometric MSE reductions because the metrics aggregate errors differently.

The adapted-to-frozen MSE ratio was 0.9997 (95% interval 0.9901–1.0094). There was no clear additional gain from the 12 fine-tuning updates. The frozen residual model is therefore the simpler deployment candidate. It still requires a local ridge fit. The matched test isolates the benefit of donor initialization under a short adaptation schedule. It does not establish superiority over every target-only training budget.

All primary intervals remained below one with one- and four-quarter blocks. The first quarter of 2011 favored PatchTST slightly. The test covered only eight quarters, with varying eligibility and potential site overlap across studies. Earlier projects had loaded these dates as historical context. They were separate forecast periods from Transformer development, not a prospective or externally registered holdout. The protocol, code and input hashes were recorded locally before running the comparison.

### Reproduction

The [protocol](revision3/PROTOCOL5.md), [hash manifest](revision3/FROZEN5.sha256), [evaluation code](revision3/temporal5.py) and [statistical analysis](revision3/temporal5_stats.py) document the design. From revision3, run `sh run5.sh` to check hashes, resume missing quarter-seed files and generate summaries. Existing predictions are represented by aggregated losses. The [synthetic tests](revision3/test_temporal5.py) check alignment, future-input isolation, eligibility and paired adaptation. All four passed.

[Full output](outputs/temporal5/stats.txt) · [Contrasts and block sensitivities](outputs/temporal5/contrasts.csv) · [Quarter ratios](outputs/temporal5/quarters.csv) · [RMSE](outputs/temporal5/rmse.csv)

## Evidence and reproducibility

- [Frozen protocol](revision3/PROTOCOL4.md) · [Training](revision3/tl_confirm.py) · [Network](revision3/tl_net.py) · [Scorer](revision3/tl_cstats.py)
- [Full statistical output](revision3/confirm/stats.txt) · [Primary comparisons](revision3/confirm/primary.csv) · [Secondary comparisons](revision3/confirm/secondary.csv)
- [Temporal replication](transfer_study/HOLDOUT_RESULTS.md) · [Replication intervals](transfer_study/results/holdout/intervals.csv)
- [Transformer pilot design](outputs/pilot.md) · [Initial results](outputs/pilot_summary.csv) · [Blended results](outputs/blend_summary.csv)
