"""Execute the original cell 11 benchmark invocation and retain its outputs.

The original NeuralForecast version is unknown. Record current dependencies;
never label this an exact environment reproduction solely from matching scores.
"""
from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import os
import pickle
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE/"cell11_neuralforecast340")
    parser.add_argument("--model", help="Evaluate one original model in its own process to bound GPU memory")
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(ROOT))
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    source = "".join(notebook["cells"][11]["source"])
    manifest = {"status": "running", "cell": 11, "source": "S.DO FACÃO", "invocation": source, "benchmark_sha256": hashlib.sha256((ROOT/"benchmark.py").read_bytes()).hexdigest(), "dependencies": {name: metadata.version(name) for name in ["neuralforecast", "pytorch-lightning", "torch", "numpy", "pandas", "scikit-learn"]}, "original_environment_verified": False, "note": "Preserves original max_steps=5, 80/20 split, D frequency metadata and no added detrend/normalization. These are historical choices, not corrections."}
    manifest["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        data = pickle.load(f)
    scope = {"time_series_dict": data, "mother": "S.DO FACÃO"}
    if args.model:
        from neuralforecast import models
        scope.update(_selected_model=(getattr(models, args.model), args.model))
        source = source.replace("bench.run()", "bench.run(models=[_selected_model])")
        manifest["evaluation_subset"] = args.model
        manifest["subset_note"] = "Original model defaults, training and scoring settings preserved; isolated model process for memory"
    try:
        with (out/"run.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            import torch
            torch.set_num_threads(2)
            exec(compile(source, "transfer.ipynb:cell11", "exec"), scope)
        bench = scope["bench"]
        for attr in ["metrics_normalized", "metrics_original", "_per_window_rmse_norm", "_per_window_rmse_orig"]:
            value = getattr(bench, attr, None)
            if value is not None:
                value.to_csv(out/f"{attr}.csv")
        missing = bench.metrics_original.index[bench.metrics_original.MSE.isna()].tolist()
        manifest.update(status="partial" if missing else "complete", failed_models=missing)
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        with (out/"run.log").open("a") as log:
            traceback.print_exc(file=log)
        raise
    finally:
        (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(bench.metrics_original.to_string())


if __name__ == "__main__":
    main()
