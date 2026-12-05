"""Summarize notebook reproduction through the current project API."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    original = .008279931731522083
    source = json.loads((HERE/"new_api_source_replay/manifest.json").read_text())
    runs = [dict(seed=source["seed"], **source["metrics"])]
    for seed in [1001, 1002, 1003, 1004]:
        path = HERE/f"new_api_source_seed{seed}/manifest.json"
        if path.exists():
            d = json.loads(path.read_text())
            if d["status"]=="complete":
                runs.append(dict(seed=seed, **d["metrics"]))
    seeds = pd.DataFrame(runs)
    seeds.to_csv(HERE/"new_api_source_seeds.csv", index=False)
    transfer = pd.read_csv(HERE/"new_api_transfer/metrics.csv").pivot(index="child", columns="setting", values="mse")
    transfer["scratch_minus_transfer"] = transfer.scratch-transfer.transfer
    lines = ["Original notebook reproduction using the current Foreblocks API", "5 December 2026", "", "Authoritative experiment source: transfer.ipynb. Runtime API: /data/dev/foreblocks/src.", "The original notebook has not been edited. Historical library snapshots were", "diagnostic only and are not the chosen runtime. The earlier 64/16/20 d_model64", "source-selection pilot is not evidence about reproducing the paper.", "", "IMPLEMENTATION", "new_api.py imports /data/dev/foreblocks/src explicitly and asserts that path.", "It reuses the notebook's windowing, seed formulas, epoch budgets and original", "cascade functions, and ports the model factory to current public modules.", "Model source hashes and data hashes are stored in manifests.", "", "Recovered source-run settings: L50/H5; batch512; seed1000; five epochs;", "80/20 split AFTER constructing windows; encoder/decoder one layer each;", "d_model256, four attention heads, ff256, dropout0.1, RMSNorm, standard attention;", "encoder patches16/stride8; decoder unpatched, informer mode, label length2;", "RevIN plus five-scale spectral head with channel mixer. These head settings", "are the notebook constructor defaults, not the manuscript's selected4/mixerFalse.", "The old stack used sinusoidal input encoding plus attention RoPE and Xavier", "linear initialization. The port sets both explicitly instead of inheriting", "new RoPE-only/Gaussian/depth-scaled defaults. Different module implementations", "and RNG consumption remain, so identical seeds do not imply identical weights.", "", "SOURCE RESULT", f"Saved notebook: MSE {original:.12f} (paper rounds to0.0083).", f"New-API seed1000: MSE {source['metrics']['mse']:.12f}.", f"Difference: {(source['metrics']['mse']/original-1)*100:.2f}% higher. Exact numerical reproduction is NOT established.", "", "Prespecified seed1000..1004 checks (all retained; no winner selected):", seeds.to_string(index=False), "", f"Mean MSE {seeds.mse.mean():.8f}; sample std {seeds.mse.std():.8f}.", "These additional seeds measure new-API variability; they are not five historical", "paper runs. They do not prove that the original and current implementations", "have identical performance distributions.", "", "TRANSFER RESULT", "Original cell12 sequential cascade, source20 epochs, each target20 epochs,", "one run; same source model is updated from target to target. Target order is", "inferred from the first three ranked children: Caconde, Barra Bonita, Água Vermelha.", "That variable's historical kernel state is not persisted in the notebook.", transfer.to_string(), "", "The current API replay lowers validation MSE for all three targets. This is", "a qualitative reproduction of the notebook's transfer finding, not identical", "historical point estimates or evidence for independent source-to-target transfer.", "", "BASELINE TABLE", "The original cell11 invocation has been rerun with NeuralForecast3.4.0.", "All20 models have finite outputs;14 ran on CUDA and6 on CPU after GPU OOM.", "A local llama-server leaves about1.1GB GPU memory free; it was not stopped.", "All retain original max_steps5 and scoring settings; isolated process execution", "was used for memory control. The original dependency version is not recovered.", "See baseline_reproduction_comparison.csv for each paper/replay delta.", "PatchTST replay MSE0.008652 rounds to the reported0.0087. Twelve of20 baseline", "MSE values match the manuscript at four decimals; others differ, including", "Autoformer0.107604 versus0.1447. Do not call the entire table exactly reproduced.", "", "ORIGINAL NOTEBOOK PROTOCOL DETAILS RETAINED", "The source loader has5568 training and1392 validation windows for7014 samples.", "Its target sets share four boundary timestamps. This is preserved here to", "reproduce the old experiment; any corrected partition is a separate rerun.", "The source's five epochs correspond to55 optimizer updates at batch512, while", "NeuralForecast receives max_steps5. These are distinct training budgets.", "Baseline scoring retains1400 predictions, rather than the source loader's", "1392 overlapping five-step forecast origins. Final paired comparisons must", "align targets/origins explicitly instead of comparing aggregate table cells.", "The baseline's synthetic start date2018-01-01/frequencyD metadata is preserved.", "Saved-array preprocessing and physical units remain unverified.", "Some spectral/pyramid parameters are created during the first forward after", "optimizer construction. The replay retains this original initialization timing.", "Any repair to optimizer coverage should be evaluated separately and documented.", "", "ABLATION AND SENSITIVITY"]
    for mode in ["ablation", "sensitivity"]:
        path = HERE/f"new_api_{mode}_replay/manifest.json"
        if not path.exists():
            lines.append(f"{mode}: not started")
            continue
        d = json.loads(path.read_text())
        lines += [f"{mode}: {d['status']}; literal notebook source={d.get('source')}, cfg={d['cfg']}"]
        if (path.parent/"summary.csv").exists():
            lines += [(path.parent/"summary.csv").read_text()]
    lines += ["", "Notebook dependency replay: cell8 resets mothers_df with default graph settings;", "cell17 chooses its top node, Santa Clara-PR. Cell17 specifies two layers per", "stack,10 epochs,5 runs; cell19 specifies one layer per stack,10 epochs,10 runs", "per setting. This differs from manuscript prose describing Salto do Facão,", "50 ablation epochs and five sensitivity seeds. Saved outputs for cells17/19", "end in KeyboardInterrupt. Following literal code cannot certify that the", "manuscript's aggregate ablation/sensitivity numbers came from that exact state.", "", "NEXT", "Keep this notebook-derived configuration as the baseline for reviewer additions.", "First resolve manuscript-versus-notebook setting differences, then explicitly", "label corrected splits, matched budgets and independent-transfer experiments.", "Do not silently substitute new protocols or claim exact recovery of missing", "historical state. No manuscript or Google Doc edits have been made."]
    (HERE/"CURRENT_API_REPRODUCTION.txt").write_text("\n".join(lines)+"\n")
    print("Updated CURRENT_API_REPRODUCTION.txt")


if __name__ == "__main__":
    main()
