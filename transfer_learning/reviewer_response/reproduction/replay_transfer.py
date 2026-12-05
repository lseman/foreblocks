"""Replay original cell 12's sequential transfer with original cell 10 model.

Keeps historical behavior. Does not silently convert cascade into independent
transfer. Three-target ordering is inferred from the graph's top children and
must be distinguished from a fully recovered notebook kernel state.
"""
import ast
import json
import os
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    out = HERE/"cell12_f990a57"
    out.mkdir(exist_ok=False)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MLTRACKER_DIR"] = str(out/"tracking")
    sys.path.insert(0, str(HERE/"historical_code/f990a57"))
    import torch
    torch.set_num_threads(2)
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    scope = {"__name__": __name__}
    for i in [10, 12]:
        tree = ast.parse("".join(notebook["cells"][i]["source"]))
        definitions = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), f"transfer.ipynb:cell{i}", "exec"), scope)
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        data = pickle.load(f)
    cfg = scope["ModelCfg"](seq_len=50, target_len=5, batch_size=512)
    children = ["CACONDE", "B. BONITA", "A. VERMELHA"]
    manifest = {"status": "running", "cell": 12, "historical_library_candidate": "f990a57", "proven_runtime_revision": False, "source": "S.DO FACÃO", "children": children, "child_order_provenance": "Inferred from first three graph children; notebook kernel state not persisted", "model_cfg": cfg.__dict__, "source_epochs": 20, "target_epochs": 20, "runs": 1, "transfer": "Original sequential cascade, same model reused", "split": "Original 80/20 after windowing", "warning": "Faithful function replay with inferred three-target input state; not an independent-transfer protocol or confirmed bitwise historical reproduction"}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    df, states = scope["run_mother_to_child_transfer"](time_series_dict=data, mother="S.DO FACÃO", children=children, cfg=cfg, n_epochs_mother=20, n_epochs_child=20, n_runs=1, device="cuda", freeze_backbone_on_child=False)
    df.to_csv(out/"metrics.csv", index=False)
    torch.save(states, out/"child_states.pt")
    manifest["status"] = "complete"
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
