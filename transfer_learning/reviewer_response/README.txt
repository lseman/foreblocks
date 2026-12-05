LATEST RESULT: the single-model goal achieved a matched validation MSE reduction
from0.008344 to0.006748 across10 independent model runs (no ensemble).
See single_model_goal/RESULTS.txt and single_model_goal/single_model.py.
The new native anchor_last=True residual reference is opt-in; original defaults
and historical reproduction files are preserved. This is not an untouched-test
result or a direct replacement for the paper table.

Reviewer experiment workspace

CURRENT USER DIRECTION: reproduce the original transfer.ipynb experiments using
the NEW API in /data/dev/foreblocks/src. Start with
reproduction/CURRENT_API_REPRODUCTION.txt and reproduction/new_api.py.
The earlier d_model64 / 64-16-20 source-choice pilots below are exploratory
and must not be presented as reproductions of the paper.
Historical-code snapshots were diagnostic only; the chosen runtime is the
current parent project's source, asserted and hashed by new_api.py.
The reproduction dependency overlay is /tmp/transfer-paper-repro-env; it
shares the parent's CUDA PyTorch but imports the current project's model API.

  /tmp/transfer-paper-repro-env/bin/python reviewer_response/reproduction/new_api.py --mode source --output reviewer_response/reproduction/new_source_run
  /tmp/transfer-paper-repro-env/bin/python reviewer_response/reproduction/new_api.py --mode transfer --output reviewer_response/reproduction/new_transfer_run
  python3 reviewer_response/reproduction/report_current_api.py

Start with experiment_results.txt (100-update pilot) and
experiment_results_500updates.txt (longer run, once generated).
response_drafts.txt maps completed work and remaining gaps to every comment.
working_assessment.txt is the initial audit and experiment rationale.

Executed stages
1. audit_artifacts.py: replay notebook graph functions; simple persistence diagnostics.
2. run_baselines.py: all 164 series, 64/16/20 disjoint target partitions,
   validation-selected direct ridge AR and persistence, horizon metrics,
   matched block uncertainty intervals, predictions and split records.
3. graph_sensitivity.py: 45 saved-artifact graph ranking configurations.
4. prepare_transfer.py: numerical input export and fixed source candidates.
5. run_transfer.py: current Foreblocks CUDA pilot with independent targets,
   three seeds, source checkpoints and parameter hashes, validation curves,
   predictions and per-horizon metrics. 100 and 500 updates are separate runs.
6. summarize_experiments.py: seed summaries and paired seed/time-block intervals.

Commands (run from /data/dev/foreblocks/transfer_learning)

System Python has NumPy/pandas/SciPy/pytest, but no einops/NeuralForecast/statsmodels.
The parent .venv has torch CUDA, NumPy, einops, scipy, tqdm, but no pandas.
No dependencies were installed or environments modified.

  python3 -m pytest -q reviewer_response/test_experiments.py
  python3 reviewer_response/audit_artifacts.py
  python3 reviewer_response/graph_sensitivity.py

Baseline/input/transfer runners create a new output directory and refuse to
overwrite an existing run. Supply a new --output for another baseline/transfer
experiment. prepare_transfer.py uses a fixed input-export directory; inspect
its existing config rather than blindly rerunning it.

  OPENBLAS_NUM_THREADS=1 python3 reviewer_response/run_baselines.py --output reviewer_response/baseline_new_run
  /data/dev/foreblocks/.venv/bin/python reviewer_response/run_transfer.py --source-updates 500 --target-updates 500 --output reviewer_response/transfer_new_run
  OPENBLAS_NUM_THREADS=1 python3 reviewer_response/summarize_experiments.py
  OPENBLAS_NUM_THREADS=1 python3 reviewer_response/summarize_experiments.py --pilot-dir reviewer_response/transfer_500updates --report-name experiment_results_500updates.txt

Transfer runner imports this workspace's foreblocks copy via an explicit sys.path
entry; do not silently switch to the parent src version. Model Python sources
are hashed in each transfer manifest. The current architecture is explicitly
recorded; historical Table 5 architecture/checkpoints are not verified.

Important limits
- Saved array scale and upstream preprocessing remain unverified. No metre
  errors or raw event reconstruction are available.
- No raw timestamps: index alignment between reservoirs is not calendar proof.
- Saved graph fitting interval is unknown. Its candidates are labeled artifact
  graph choices; these runs do not demonstrate training-only graph discovery.
- Correlation candidates use zero-lag training-index correlation; they do not
  reproduce the lag-search graph screening rule.
- One random reservoir is only one prespecified control, not a random-source
  performance distribution. Three seeds produce exploratory uncertainty.
- NeuralForecast/PatchTST comparison, graph re-estimation/statistical calibration,
  target-history fraction runs and physical-unit event evaluation remain undone.
- Training timings include validation/checkpoint work and startup overhead;
  source pretraining is extra cost. No compute-saving claim has been established.
- Original manuscript and Google Doc have not been changed. No git commit made.

GPU
PyTorch in /data/dev/foreblocks/.venv reports CUDA available and RTX 5090 and
successfully executes the transfer training. nvidia-smi reports an NVML
driver/library mismatch; do not infer CUDA execution failure from that alone.

Repository
Parent /data/dev/foreblocks has pre-existing modified files outside this task:
src/foreblocks/models/baselines/nhits.py,
src/foreblocks/nn/attention/preparation/masking.py,
src/foreblocks/nn/transformer/runtime/decoding.py.
Leave those changes alone. transfer_learning is currently untracked in the parent.
Cloned manuscript is in 6ac570d408c34c2766f0409c/.

Reviewer document
https://docs.google.com/document/d/1SaY4dlJXhi6z4o6HPpMn5iSYjCjpuEAZMooxNFgn5nQ/edit

Next: obtain raw timestamped ONS data and the producer of the three .pkl files;
verify the evaluated model configuration; use validation convergence to define
the final fair-budget proposed/PatchTST/source-selection experiment. Do not
optimize the setup based on the pilot test scores.
