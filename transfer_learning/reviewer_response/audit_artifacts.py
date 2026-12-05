"""Read existing artifacts without training or changing the notebook.

Run from transfer_learning with: python3 reviewer_response/audit_artifacts.py
Pickle inputs are the user's local research artifacts and must be trusted.
Results are diagnostics on an undocumented preprocessed scale, not paper results.
"""
import hashlib
import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reviewer_response"


def main():
    notebook = json.loads((ROOT / "transfer.ipynb").read_text())
    # Cell 3 contains only imports, the config dataclass, and graph functions.
    namespace = {"__name__": __name__}
    exec(compile("".join(notebook["cells"][3]["source"]), "notebook_cell_3", "exec"), namespace)
    artifacts = {}
    for name in ("xcorr_df", "granger_df", "time_series_dict"):
        with (ROOT / f"{name}.pkl").open("rb") as f:
            artifacts[name] = pickle.load(f)
    config = namespace["MotherNodeConfig"]
    configurations = {
        "notebook_cell4_hybrid_top500": config(top_edges_global=500, min_abs_corr=0.12, score_mode="hybrid", beta_strength=5.0, top_children_per_mother=30),
        "notebook_defaults_out_strength": config(),
        "out_strength_top500_corr012": config(top_edges_global=500, min_abs_corr=0.12),
    }
    summary = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "caveat": "Saved artifacts have no verified training interval, timestamps, physical units, or preprocessing provenance. Rankings do not establish graph validity; baseline scores do not reproduce the manuscript protocol.", "sha256": {}, "rankings": {}}
    for name in artifacts:
        summary["sha256"][name] = hashlib.sha256((ROOT / f"{name}.pkl").read_bytes()).hexdigest()
    for label, cfg in configurations.items():
        edges = namespace["build_causal_edges"](artifacts["granger_df"], artifacts["xcorr_df"], cfg)
        ranked, children = namespace["mother_nodes_from_edges"](edges, cfg)
        ranked.to_csv(OUT / f"ranking_{label}.csv", index=False)
        summary["rankings"][label] = {"edges": len(edges), "top5": ranked.head(5).to_dict("records"), "top_source_children": children.get(ranked.iloc[0]["node"], []) if len(ranked) else []}
    rows = []
    lengths = {}
    for name, values in artifacts["time_series_dict"].items():
        y = np.asarray(values, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"Expected 1D series: {name}: {y.shape}")
        lengths[name] = len(y)
        boundary = int(0.8 * len(y))
        # All forecast targets are in the last 20%; history may precede it.
        origins = np.arange(max(50, boundary), len(y) - 5 + 1)
        for h in range(1, 6):
            truth = y[origins + h - 1]
            pred = y[origins - 1]
            valid = np.isfinite(truth) & np.isfinite(pred)
            errors = truth[valid] - pred[valid]
            rows.append({"series": name, "horizon": h, "count": int(valid.sum()), "mse": float(np.mean(errors**2)), "rmse": float(np.sqrt(np.mean(errors**2))), "mae": float(np.mean(np.abs(errors))), "scale": "saved_array_unverified"})
    pd.DataFrame(rows).to_csv(OUT / "persistence_diagnostic.csv", index=False)
    summary["series_count"] = len(lengths)
    summary["unique_lengths"] = sorted(set(lengths.values()))
    g = artifacts["granger_df"]
    summary["granger"] = {"rows": len(g), "zero_p_values": int((g.p_min == 0).sum()), "significant": int(g.significant.sum()), "max_selected_lag": int(g.best_lag.max())}
    # Notebook splits windows, not the underlying timeline: H-1 target times overlap.
    n = min(lengths.values())
    n_train = int(0.8 * (n - 50 - 5 + 1))
    last_train_targets = set(range(n_train - 1 + 50, n_train - 1 + 50 + 5))
    first_val_targets = set(range(n_train + 50, n_train + 50 + 5))
    summary["window_split"] = {"example_length": n, "train_windows": n_train, "shared_target_indices_at_boundary": sorted(last_train_targets & first_val_targets)}
    (OUT / "artifact_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
