MANUSCRIPT REVISION — 5 December 2026

Review manuscript_blue.pdf. Model-description changes and new results are blue.
The current local Overleaf checkout contains access.tex and two added inputs:
revised_base_results.tex and reviewer_model_response.tex.
The end-of-manuscript responses are grouped by reviewer and numbered point.
Set \reviewresponsesfalse in access.tex for a manuscript-only build.

Full answers: R1.5 and R2.4. Related points R1.4/R1.8 refer to R1.5;
R2.2 refers to R2.4 and corrects the unsupported historical64/16/20 claim.
Google reviewer document updated in place, with new responses in blue.
Committed and pushed to Overleaf main: 552983101b92d0dd544891c7f156905d83b3e807.
Original access.tex saved as access_before.tex.

Evidence: single_model_goal/result.json, anchor_run1/per_horizon.csv,
paired_intervals.csv, native_api_reload_verification.json.
The0.008344 to0.006748 comparison is matched development validation,
not an untouched test or replacement for the historical PatchTST table.
Original benchmark/ablation/sensitivity/transfer results remain labeled original.

Remaining: competitive benchmark and transfer reruns for revised model;
source-selection controls; provenance of raw-data dates, preprocessing,
causal tests and physical-unit error. Original50-epoch ablation description
is retained as historical prose and still needs run-provenance verification.

Validation: pdfLaTeX+BibTeX build passes, no unresolved PDF references,
new method/results/response pages visually inspected. IEEE-template header
overfull-box, font-substitution and float/bookmark warnings remain.
