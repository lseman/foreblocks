"""Export numerical arrays for the CUDA environment, which has no pandas."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "time_series_dict.pkl"
    data = pickle.loads(path.read_bytes())
    targets = ["A. VERMELHA", "B. BONITA", "CACONDE"]
    # Original arrays lack dates: only equally long arrays are eligible here.
    eligible = sorted(k for k, v in data.items() if len(v) == 7014 and k not in targets)
    end = int(7014 * .64)
    a = np.stack([data[k][:end] for k in eligible])
    corr = np.abs(np.corrcoef(a))
    np.fill_diagonal(corr, 0.)
    global_corr = eligible[int(np.argmax(corr.sum(1)))]
    random_source = str(np.random.default_rng(20261205).choice(eligible))
    choices = {}
    for target in targets:
        scores = [abs(np.corrcoef(data[target][:end], data[k][:end])[0, 1]) for k in eligible]
        choices[target] = {"artifact_capped_graph": "S.DO FACÃO", "artifact_uncapped_graph": "SANTA CLARA-PR", "train_zero_lag_global_correlation": global_corr, "train_zero_lag_target_correlation": eligible[int(np.argmax(scores))], "prespecified_random": random_source}
    names = sorted(set(targets) | {v for c in choices.values() for v in c.values()})
    out = ROOT / "reviewer_response/transfer_inputs"
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / "arrays.npz", **{str(i): data[name] for i, name in enumerate(names)})
    config = {"names": names, "targets": targets, "choices": choices, "data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "warning": "Pilot on saved preprocessed arrays. Calendar alignment and preprocessing provenance unverified. Graph candidates replay historical artifacts of unknown fitting interval. Correlation candidates use first 64% by array index, zero lag. Not a validated training-only causal selection experiment."}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
