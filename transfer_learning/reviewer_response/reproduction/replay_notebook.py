"""Replay notebook cell 10 using an isolated historical library candidate.

Run with /tmp/transfer-paper-repro-env/bin/python. The historical revision is
a compatibility candidate, not a proven identity of the notebook runtime.
Original split, epoch budget, seed, lazy initialization and Trainer are retained.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", default="f990a57")
    parser.add_argument("--output", type=Path, default=HERE/"cell10_f990a57_seed1000")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    library = HERE/"historical_code"/args.revision
    sys.path.insert(0, str(library))
    os.environ["MPLBACKEND"] = "Agg"
    # Logging path only; model/Trainer semantics and all numerical settings unchanged.
    os.environ["MLTRACKER_DIR"] = str(args.output/"tracking")
    import numpy as np
    import pandas as pd
    import torch
    import foreblocks
    torch.set_num_threads(2)
    notebook_path = ROOT/"transfer.ipynb"
    notebook = json.loads(notebook_path.read_text())
    source = "".join(notebook["cells"][10]["source"])
    tree = ast.parse(source)
    # Execute original imports/classes/function definitions only, not the
    # exploratory run loop that intentionally stops at undefined print(pato).
    definitions = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))]
    scope = {"__name__": __name__}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "transfer.ipynb:cell10", "exec"), scope)
    # This historical candidate rejects a keyword belonging to disabled mHC.
    # Remove that inert option only; retain every numerical active setting.
    original_encoder = scope["TransformerEncoder"]
    bridge_required = "mhc_temperature" not in inspect.signature(original_encoder.__mro__[1].__init__).parameters
    def encoder_api_bridge(*positional, **kwargs):
        if bridge_required and kwargs.get("use_mhc") is False:
            kwargs.pop("mhc_temperature", None)
        return original_encoder(*positional, **kwargs)
    scope["TransformerEncoder"] = encoder_api_bridge
    import pickle
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        data = pickle.load(f)
    cfg = scope["ModelCfg"](seq_len=50, target_len=5, batch_size=512)
    scope["set_seed"](1000)
    loader, xv, yv = scope["make_loaders_from_1d"](data["S.DO FACÃO"], seq_len=cfg.seq_len, target_len=cfg.target_len, batch_size=cfg.batch_size)
    model = scope["build_model"](cfg).to("cuda")
    trainer = scope["Trainer"](model=model)
    before = set(dict(model.named_parameters()))
    manifest = {"status": "running", "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(), "cell": 10, "historical_library_candidate": args.revision, "proven_runtime_revision": False, "api_bridge": "Drop mhc_temperature only when use_mhc=False; historical candidate does not accept disabled-feature option", "imported_library": foreblocks.__file__, "source": "S.DO FACÃO", "seed": 1000, "epochs": 5, "batch_size": 512, "split": "Original notebook 80/20 split after windows, including original shared boundary targets", "train_windows": len(loader.dataset), "validation_windows": len(xv), "model_cfg": cfg.__dict__, "encoder_d_model": model.encoder.d_model, "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__, "gpu": torch.cuda.get_device_name(), "saved_notebook_metrics": {"mse": .008279931731522083, "rmse": .09099413020366799, "mae": .03164160996675491}, "trainer_config": vars(trainer.config), "note": "Historical library commit selected for original import/API/log compatibility; not an assertion of exact original code provenance. No test-score hyperparameter search."}
    if not bridge_required:
        manifest["api_bridge"] = "None; original notebook constructor keywords accepted"
    manifest["historical_source_sha256"] = {str(p.relative_to(library)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((library/"foreblocks").rglob("*.py"))}
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2, default=str, ensure_ascii=False))
    (args.output/"architecture.txt").write_text(str(model))
    torch.cuda.synchronize()
    started = time.perf_counter()
    trainer.train(loader, epochs=5)
    torch.cuda.synchronize()
    metrics = trainer.metrics(xv, yv)
    manifest.update(status="complete", seconds=time.perf_counter()-started, metrics=metrics, parameters_created_after_optimizer=sorted(set(dict(model.named_parameters()))-before))
    from foreblocks.evaluation.model_evaluator import ModelEvaluator
    predictions = ModelEvaluator(trainer).predict(xv)
    if torch.is_tensor(predictions):
        predictions = predictions.detach().cpu().numpy()
    np.savez_compressed(args.output/"predictions.npz", predictions=predictions, targets=yv.numpy())
    torch.save(model.state_dict(), args.output/"model.pt")
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2, default=str, ensure_ascii=False)+"\n")
    print(json.dumps({"metrics": metrics, "original": manifest["saved_notebook_metrics"], "created_after_optimizer": manifest["parameters_created_after_optimizer"]}, indent=2))


if __name__ == "__main__":
    main()
