# Resubmission alignment review

The revised prose uses hourly upstream water level (`val_nivelmontante`, m) as the sole input and forecast target, with F = 1, L = 50 h, and H = 5 h. Dataset fields for inflow, outflow, and useful storage remain schema descriptions. Benchmark text and transfer captions now use upstream-level terminology. Salto do Facão is consistently described as both benchmark and transfer source under the maximum weighted out-strength rule; the Pearson neighborhood is descriptive. These edits align the intended manuscript contract, but do not verify the underlying runs.

## Evidence needed before resubmission

1. **Preprocessing parameters.** The author clarified that the authoritative pipeline is the original Figure 1 (`data_treatment_pipeline-2.pdf`): causal Savitzky–Golay smoothing → polynomial detrending fitted on training data and applied forward. This supersedes the earlier EWT/Z-score clarification. The body and topology flowchart now use Figure 1's sequence; Gaussian, EWT, and preprocessing Z-score descriptions have been removed. Supply the SG window length, polynomial degree, startup handling, and detrending degree. The equations fit the trend to the smoothed training series. The SG step is causal; a global training-fitted trend is not one-sided at every training timestamp.
2. **Source selection result.** Supply the directed graph ranking that establishes Salto do Facão as the maximum weighted out-strength node. `network_S_DO_FACAO.pdf` calls it the mother node but shows Pearson correlations; this does not establish the maximum of the directed score. If another reservoir is the maximum, the source/benchmark identity and associated runs need correction rather than a prose-only relabeling.
3. **Transfer variable and scale.** Confirm that Feature 0 in all four prediction PDFs is `val_nivelmontante`. Embedded text says only “Feature 0,” not inflow. Specify the transformation used for the normalized plots and the scale on which benchmark and transfer errors were calculated. No preprocessing Z-score normalization is specified under Figure 1. Confirm the plotted normalization and whether errors are reported on the detrended series scale or after conversion to physical units.
4. **Evaluation partitions.** Section III specifies an 80/20 train/validation split, while transfer captions describe an additional held-out test partition. Supply the actual partition boundaries and distinguish the validation errors from test trajectories. Do not invent a third split.
5. **Leakage and missing data.** Document whether graph discovery was restricted to training data. The Pearson neighborhood explicitly uses the full dataset. Specify how linear interpolation was confined to available observations, and how exactly 24-hour gaps were handled. The confirmed preprocessing sequence alone does not establish leakage-free evaluation; document the fitting intervals and filter alignment.

## Figure alignment

- The original Figure 1 asset, `figures/data_treatment_pipeline-2.pdf`, is restored as the authoritative preprocessing diagram.
- The manuscript includes the updated `figures/methodology_flowchart_v2.pdf`. Its input and preprocessing labels now name upstream level and Figure 1's causal SG → training-fitted polynomial detrending sequence. The layout and remaining graph/transfer steps are preserved. The legacy PNG is no longer included.
- Verify the transfer captions against the plotted feature before accepting upstream-level terminology. The draft also corrects “Boa Bonita” to “Barra Bonita,” consistent with the named correlation neighbor; confirm the B_BONITA identifier.

## Validation

A local pdfLaTeX build was attempted with output directed to `/tmp`. It stopped while loading the IEEE class because the installed TeX environment lacks `ptmr7t` (Times font metric). The existing `access.pdf` has not been regenerated. Numerical results and figure data were not changed.

The updated topology PDF was rendered and visually inspected. Full-manuscript compilation remains blocked by the missing Times font metric.

A subsequent whole-manuscript audit, including fixes and remaining scientific/submission requirements, is recorded in `MANUSCRIPT_AUDIT.md`. The flowchart now has its obsolete underlying PDF text objects removed as well as its visible labels corrected.
