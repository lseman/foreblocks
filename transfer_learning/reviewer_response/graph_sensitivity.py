"""Sensitivity of saved-artifact rankings; does not rerun graph discovery."""
import json
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    scope = {"__name__": __name__}
    exec(compile("".join(notebook["cells"][3]["source"]), "notebook_cell3", "exec"), scope)
    with (ROOT/"granger_df.pkl").open("rb") as f:
        granger = pickle.load(f)
    with (ROOT/"xcorr_df.pkl").open("rb") as f:
        xcorr = pickle.load(f)
    rows = []
    for cap in (100, 250, 500, 1000, None):
        for threshold in (None, .12, .3):
            for mode in ("out_strength", "out_degree", "hybrid"):
                cfg = scope["MotherNodeConfig"](top_edges_global=cap, min_abs_corr=threshold, score_mode=mode, beta_strength=5.)
                edges = scope["build_causal_edges"](granger, xcorr, cfg)
                ranked, _ = scope["mother_nodes_from_edges"](edges, cfg)
                match = ranked.index[ranked.node=="S.DO FACÃO"].tolist()
                rows.append(dict(cap="none" if cap is None else cap, min_abs_corr="none" if threshold is None else threshold, score_mode=mode, edges=len(edges), winner=ranked.iloc[0].node, winner_score=ranked.iloc[0].score, salto_rank=match[0]+1 if match else None))
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT/"reviewer_response/graph_sensitivity.csv", index=False)
    print(frame.groupby(["score_mode", "winner"]).size().to_string())
    print("Caveat: saved graph fitting interval unverified; this assesses ranking sensitivity only.")


if __name__ == "__main__":
    main()
