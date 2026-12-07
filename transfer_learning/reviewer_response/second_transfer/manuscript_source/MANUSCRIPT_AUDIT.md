# Manuscript audit — 6 October 2026

The manuscript is not yet ready to certify as scientifically complete. This audit checks the local manuscript, bibliography keys, included assets, equations, tables, and internal claims. It does not verify the experiments against code/data or verify every cited publication externally.

## Preprocessing cleanup: passed

The authoritative sequence is Figure 1: causal Savitzky–Golay smoothing followed by polynomial detrending fitted on the smoothed training series and applied forward. RevIN is a separate model operation.

- No EWT, empirical-wavelet, Gaussian, or kernel-smoother descriptions remain in the active manuscript.
- Text extraction from all 17 included PDFs finds no obsolete EWT, Gaussian, Z-score, or reservoir-volume-series preprocessing labels.
- The old flowchart labels were previously covered visually but remained in the PDF text layer. This audit removes those original text objects and inserts the corrected labels; the PDF is still vector-based.
- `methodology_flowchart_v2.pdf` is the included topology diagram. The unused legacy PNG still contains the old diagram; it must not be used for submission.
- Inflow/volume terminology remains appropriately in the dataset schema and related-work discussion; it does not define the forecasting target.

## Corrections made

- Corrected 19 baselines to 20: Table 5 contains 21 model rows including Proposed.
- Corrected the sensitivity comparison: S=3→4 improves MSE with mixer=False but worsens it with mixer=True.
- Removed the assertion that the selected sensitivity result (0.0121 ± 0.0008) is the same result as the full ablation model (0.0130 ± 0.0014). Both numeric results are preserved.
- Distinguished patch count `N_patch` from pyramid depth `S`, and correlation lag bound `L_cc` from forecasting lookback `L`.
- Clarified that the optional mixer has a disabled state and cannot mix distinct hydraulic variables when F=1.
- Corrected the claim that identity spectral masks make the entire pyramid module an identity; fusion/residual addition still operates.
- Removed unsupported assertions about additive component interaction, sample complexity, fewer training steps, an unreported representation-reuse ratio, and measured cost/data savings. The available ablations do not isolate preprocessing effectiveness.
- Corrected the template running header, the “Camparison” typo, and “Kin” to “Kim.” Removed unsupported itemize options that require an unloaded package.
- Aligned the cover-letter title and journal with the manuscript/IEEE Access context, and removed the training-cost claim from the highlights.

## Facts and method details still required

### 1. Evaluation partitions and error scale — blocking

Section III specifies 80% training / 20% validation. Prediction captions describe training/validation followed by a held-out test period, without a test fraction or dates. Supply the actual split boundaries for the ablations, sensitivity search, benchmark, and transfer runs. Specify whether the benchmark is validation or test performance and how seeds/checkpoints are aggregated.

State whether errors are calculated on smoothed/detrended level, normalized level, or reconstructed physical level. RevIN inversion returns predictions to the preprocessed input scale; recovering raw level requires adding the trend and addressing smoothing. “Normalized upstream level” plots need their normalization defined. The plots' generic “Feature 0” does not verify the underlying variable.

The claimed January 2022–February 2026 hourly interval has far more than the approximately 7,000 plotted positions. Explain the plotted subset or subsampling and report retained observation counts per reservoir.

### 2. Preprocessing reproducibility and leakage — blocking

Supply SG window length, polynomial degree, startup/boundary handling, and detrending polynomial degree. Explain how missing gaps of exactly 24 h are handled: the text covers shorter and longer gaps only. Explain how windows spanning removed gaps are rejected rather than treating nonadjacent hours as contiguous.

Document interpolation at partition boundaries and at forecast origins. Linear interpolation can use a future endpoint. A one-sided SG filter alone does not establish leakage-free preprocessing. A global polynomial fit on training timestamps also uses later training observations at earlier training timestamps, although it can be fixed before validation/test. State whether outcomes are filtered observations or raw operational levels.

### 3. Graph construction and statistical testing — blocking

Supply number/list of reservoirs, graph fitting interval, top-K budget, correlation lag bound, Granger maximum order, and missing-data alignment. Report the directed out-strength ranking establishing Salto do Facão as the maximum, with its score and tie handling. The undirected Pearson neighborhood is insufficient evidence of that ranking.

Equation `eq:granger_pmin` selects the minimum p-value across Granger orders before BH correction across pairs. This additional selection is not accounted for in the stated FDR claim. Confirm the actual procedure; either justify/calibrate the pair-level p-values or report the limitation and recompute the graph if necessary. Do not silently change the test definition while retaining results from another procedure.

The full-dataset Pearson network is descriptive; graph discovery used to select a source must have its fitting interval stated separately. Granger predictability does not establish physical causation or eliminate common-driver confounding. Correlation alone does not establish precipitation as the cause of co-movement or monotonic hydrological-distance dependence.

### 4. Architecture description versus execution — blocking

Verify against the actual model implementation:

- Patch embedding is described as a grouped 1×1 convolution that creates length-5 patches. A temporal 1×1 convolution cannot create these patches without an explicit reshape/unfold step; supply that step or the correct kernel/stride.
- The channel-mixer equation uses an arrow instead of a fully specified matrix expression. Define activation placement, biases, residuals, and LayerNorm axes. LayerNorm over a single scalar feature is degenerate, so F=1 makes the normalization axis material.
- RevIN equations omit the learned affine transform/inverse despite claiming learned affine parameters.
- Zero-placeholder nonautoregressive decoding and scheduled sampling/teacher forcing are both described. Define the training decoder inputs, how target values become tokens, and the shift/mask preventing same-position target leakage; state whether scheduled sampling was actually used.
- State whether optional MoE was enabled. If so, supply expert counts, selected indices, routing normalization, and auxiliary-loss weight; otherwise distinguish it from the evaluated architecture.
- Check the architecture PDF against the confirmed implementation. Text extraction cannot verify every graphical connection.

### 5. Training and comparisons — blocking

Report optimizer, learning rates, scheduling, batch size, weight decay, early stopping/checkpoint selection, seeds, hardware, software versions, and fine-tuning budget/frozen layers. Explain equal-budget comparisons and baseline-specific settings, including how exogenous/multivariate baseline interfaces are used in the univariate task.

The author confirmed that the ablation and sensitivity studies used limited epoch budgets. The manuscript now states that these are budget-limited comparisons and distinguishes them from the separate benchmark experiment. The existing ablation budget is 50 epochs; exact sensitivity and benchmark budgets still need reporting. The individual results (0.0130 ± 0.0014, 0.0121 ± 0.0008, and 0.0083) are preserved. A table of run configurations would make the remaining differences reviewable.

### 6. Transfer scope and claims

The theory designates every nonmother node a child, while qualitative panels show three targets and the quantitative target list is not explicit. State the evaluated subset, selection criterion, and number of runs per target. Cross-reservoir variance does not by itself measure seed stability. Parameter-change profiles describe adaptation; they do not prove that parameter reuse caused the accuracy gain. Comparisons with random or alternative source nodes are needed to establish superiority of the out-strength selection rule itself.

### 7. Submission metadata and supporting documents

`access.tex` still includes an accepted date, a 2025 DOI, and publication placeholders in `history`/`doi`; confirm these are legitimate journal metadata or remove them before resubmission. The cover letter and highlights identify Stefano as corresponding author while the manuscript identifies Laio. Resolve that identity before submission.

The previously inspected tracked `access.pdf` was an IEEE template, not a current compiled version of this manuscript. It is now absent from the workspace (a deletion was observed during the audit and was left untouched). Generate the final PDF from the revised source before submission.

## Validation

- All active citation keys exist in `references.bib`; no missing graphics, missing references, duplicate labels, or unmatched LaTeX environments were found.
- Benchmark row count: 20 baselines plus Proposed. Numerical result values were preserved.
- Ghostscript successfully parses/extracts all included PDFs; obsolete preprocessing terms are absent from their text.
- The full body compiles successfully under a temporary `article` class. This checks syntax and asset loading, not IEEE pagination or publication layout; unresolved citations in that temporary build are expected because its bibliography is omitted.
- The actual IEEE build remains blocked by the local missing Times font metric `ptmr7t`. The final IEEE PDF and layout remain unverified.
- `git diff --check` passes.
