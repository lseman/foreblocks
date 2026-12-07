ADF and KPSS after applied EWT detrending



Primary diagnostics: ADF with constant, AIC-selected lag from 0..48; KPSS with constant and automatic bandwidth. Nominal alpha=0.05. ADF null is unit root; KPSS null is level stationarity. Joint supportive result means ADF p<0.05 and KPSS p>=0.05, not proof of stationarity.


| Scope | Stage | Valid | Jointly supportive | Inconclusive | Excluded/failed |
|---|---|---:|---:|---:|---:|
| forecast_saved_order | post_ewt | 164 | 164 | 0 | 0 |
| forecast_saved_order | post_ewt_sg48 | 164 | 162 | 2 | 0 |
| graph_full | post_ewt | 164 | 164 | 0 | 4 |
| graph_full | post_ewt_sg49 | 164 | 164 | 0 | 4 |
| graph_training | post_ewt | 163 | 163 | 0 | 5 |
| graph_training | post_ewt_sg49 | 163 | 163 | 0 | 5 |


Graph inputs are reconstructed from the notebook analyzer, which sorts by timestamp, resamples to hours, drops hours23/00, and retains the common nonmissing timestamp intersection. Full graph: 6959 aligned samples and 164 nondegenerate series out of 168 candidates. EWT component0 removal uses N=5; residual standardization and SG 49/order3/interp follow. Training-only sensitivity refits EWT and scaling on the first 4488 aligned samples;163 of 168 series are nondegenerate.

Four full-interval series are excluded for constant EWT residuals: FONTES, ITIQUIRA II, NILO PEÇANHA, SANTONIO CM. Training-only reconstruction additionally excludes VIGARIO. Constant residuals are not counted as successful ADF/KPSS tests.

Full graph: 164/164 series show jointly supportive diagnostics both immediately after EWT and after SG 49. Training-only: 163/163 at both stages. These outcomes also hold when replacing ADF p-values by within-stage Benjamini–Hochberg q-values. KPSS reports p>=0.1 for every valid graph series;0.1 is an upper table boundary, not an exact p-value.

Forecast series:164/164 supportive immediately after EWT;162/164 after SG 48. SAO ROQUE (ADF p=0.084508) and SINOP (ADF p=0.094889) are inconclusive: neither null is rejected; KPSS p>=0.1. Forecast tests preserve saved array order and must not be described as establishing chronological stationarity or graph stationarity.

No extra differencing or RevIN is applied. Full-series transforms and the training-only refit are reported separately. Diagnostics do not establish Granger lag-search FDR control, absence of confounding, source-rank stability, or validity of forecast chronology. They also do not prove stationarity; selected lag bounds and short-memory assumptions remain part of the specification.



Focal training-only Granger-input diagnostics:
| Reservoir | ADF p | KPSS p | ADF lag | KPSS bandwidth |
|---|---:|---:|---:|---:|
| S.DO FACÃO | 2.52854e-28 | >=0.1 | 48 | 39 |
| MANSO | 1.46494e-06 | >=0.1 | 48 | 41 |
| A. VERMELHA | 1.40077e-10 | >=0.1 | 48 | 40 |
| B. BONITA | 3.31159e-06 | >=0.1 | 48 | 40 |
| CACONDE | 6.26964e-08 | >=0.1 | 48 | 40 |
| JURUMIRIM | 4.04353e-10 | >=0.1 | 48 | 41 |
| FUNIL | 1.94698e-11 | >=0.1 | 45 | 41 |
| CAPIVARA | 6.06772e-12 | >=0.1 | 48 | 41 |


Review-ready wording:

We added complementary ADF and KPSS diagnostics to assess the series after EWT detrending and at the final Granger-input stage. With an intercept, AIC lag selection up to 48 for ADF, automatic KPSS bandwidth, and a 5% significance level, all 164 nondegenerate reconstructed graph-input series rejected the unit-root null while none rejected level stationarity. Repeating preprocessing using only the 4488-sample training prefix gave the same joint outcome for all 163 nondegenerate series in that interval. Constant residuals were excluded from testing. These diagnostics support the stationarity assumption under the tested specifications; they are distinct from the forecasting model’s RevIN normalization.



Reproduce:

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /tmp/transfer-paper-repro-env/bin/python reviewer_response/stationarity/run.py

run.py requires a fresh output directory; original run1 is immutable. Tests: python -m pytest -q reviewer_response/stationarity/test_run.py; independent notebook-input check: python reviewer_response/stationarity/verify.py.
