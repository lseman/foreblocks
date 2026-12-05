"""Bounded MSConv optimization using the current Foreblocks API.

Selection uses boundary-purged validation only, on existing preprocessed arrays.
No test-set claims or paper-reproduction claims are made by this experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"reviewer_response/reproduction"))
import new_api as api
import numpy as np
import pandas as pd
import torch


VARIANTS = {
    "legacy_optimizer_scope": {},
    "optimizer_ready": {},
    "no_mixer": {"use_channel_mixer": False},
    "conv_mixer": {"channel_mixer_type": "conv1x1"},
    "scales4_mlp": {"num_scales": 4},
    "scales4_no_mixer": {"num_scales": 4, "use_channel_mixer": False},
    "scales3_no_mixer": {"num_scales": 3, "use_channel_mixer": False},
    "scales4_conv": {"num_scales": 4, "channel_mixer_type": "conv1x1"},
    "refine4_no_mixer": {"num_scales": 4, "use_channel_mixer": False, "use_nhits_style_refinement": True},
    "single_residual4": {"num_scales": 4, "use_channel_mixer": False, "keep_input_residual": False},
    "fft_off4": {"num_scales": 4, "use_channel_mixer": False, "use_fft_filter": False},
}


def weight_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize_model(cfg, variant, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = api.build_model(cfg)
    original_names = set(dict(model.named_parameters()))
    options = VARIANTS[variant]
    if options:
        head = next(m for m in model.modules() if isinstance(m, api.MultiScaleConvHead))
        torch.manual_seed(seed+100_000)
        replacement = api.MultiScaleConvHead(1, seq_len=50, **options)
        # Retain identical initial MLP values when that branch is unchanged.
        if options.get("use_channel_mixer", True) and options.get("channel_mixer_type", "mlp")=="mlp":
            replacement.module._chan_mixer.load_state_dict(head.module._chan_mixer.state_dict())
        head.module = replacement.module
    model = model.cuda().eval()
    torch.manual_seed(seed+100_000)
    with torch.no_grad():
        model(torch.zeros(2, 50, 1, device="cuda"))
    # Both optimizer-scope controls use exactly the same complete initial model.
    selected = [p for n,p in model.named_parameters() if variant!="legacy_optimizer_scope" or n in original_names]
    return model, selected


def run_trial(cfg, variant, seed, epochs, loader, xv, yv, out, phase):
    model, parameters = initialize_model(cfg, variant, seed)
    initial_hash = weight_hash(model)
    optimizer = torch.optim.AdamW(parameters, lr=.001, weight_decay=0.)
    ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    excluded = [n for n,p in model.named_parameters() if p.requires_grad and id(p) not in ids]
    if variant!="legacy_optimizer_scope":
        assert not excluded, excluded
    trainer = api.Trainer(model=model, optimizer=optimizer, auto_track=False)
    torch.manual_seed(seed+200_000)
    np.random.seed(seed+200_000)
    torch.cuda.synchronize()
    started = time.perf_counter()
    trainer.train(loader, epochs=epochs)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    predictions = api.ModelEvaluator(trainer).predict(xv).detach().cpu().numpy()
    target = yv.numpy()
    error = predictions-target
    # First 4 validation origins share target timestamps with training in the
    # original notebook loader. Exclude them from the selection metric.
    mse = float(np.mean(error[4:]**2))
    changed_hash = weight_hash(model)
    name = f"{phase}_{variant}_{seed}"
    np.savez_compressed(out/f"{name}.npz", predictions=predictions, targets=target)
    torch.save(model.state_dict(), out/f"{name}.pt")
    row = dict(phase=phase, variant=variant, seed=seed, epochs=epochs, purged_validation_mse=mse,
               notebook_validation_mse=float(np.mean(error**2)), mae=float(np.mean(abs(error[4:]))),
               per_horizon_mse=np.mean(error[4:]**2,axis=(0,2)).tolist(), seconds=seconds,
               optimizer_excluded=excluded, initial_sha256=initial_hash, final_sha256=changed_hash,
               training_loss=trainer.history.train_losses)
    with (out/"autoresearch.jsonl").open("a") as f:
        f.write(json.dumps(row)+"\n")
    print(f"{phase}: {variant} seed={seed} val MSE={mse:.8f}", flush=True)
    del trainer, model, optimizer
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE/"run1")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    os.environ["MPLBACKEND"] = "Agg"
    torch.set_num_threads(2)
    assert str(api.foreblocks.__file__).startswith("/data/dev/foreblocks/src/")
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    functions = api.load_notebook_functions(notebook)
    cfg = functions["ModelCfg"](batch_size=512)
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        values = pickle.load(f)["S.DO FACÃO"]
    loader, xv, yv = functions["make_loaders_from_1d"](values,50,5,512)
    manifest = dict(status="running", source="S.DO FACÃO", library=api.foreblocks.__file__,
        cfg=asdict(cfg), variants=VARIANTS, screen_seeds=[1000,1001,1002], screen_epochs=5,
        confirmation_seeds=[2000,2001,2002,2003,2004], confirmation_epochs=20,
        metric="MSE on original validation windows after purging first 4 overlapping target origins",
        train_windows=len(loader.dataset), scored_validation_windows=len(xv)-4,
        limitations="Previously inspected saved-array validation; unknown upstream preprocessing; no untouched test evaluation or physical-unit claim",
        control="Canonical backbone per seed, identical full initial state/RNG for optimizer-scope pair; legacy scope excludes lazy-built parameters intentionally",
        data_sha256=hashlib.sha256((ROOT/"time_series_dict.pkl").read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        head_sha256=hashlib.sha256((ROOT.parent/"src/foreblocks/nn/heads/blocks/multiscale_conv_head.py").read_bytes()).hexdigest(),
        torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows = []
    for seed in manifest["screen_seeds"]:
        functions["set_seed"](seed)
        paired_hash = None
        for variant in VARIANTS:
            row = run_trial(cfg,variant,seed,5,loader,xv,yv,args.output,"screen")
            rows.append(row)
            if variant=="legacy_optimizer_scope":
                paired_hash = row["initial_sha256"]
            if variant=="optimizer_ready":
                assert row["initial_sha256"]==paired_hash
    frame = pd.DataFrame(rows)
    summary = frame.groupby("variant").purged_validation_mse.agg(["mean","std","count"]).sort_values("mean")
    summary.to_csv(args.output/"screen_summary.csv")
    eligible = summary.drop(index="legacy_optimizer_scope")
    selected = str(eligible.index[0])
    manifest["selected_from_screen"] = selected
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("Selected for confirmation:", selected, flush=True)
    for seed in manifest["confirmation_seeds"]:
        functions["set_seed"](seed)
        for variant in dict.fromkeys(["legacy_optimizer_scope","optimizer_ready",selected]):
            rows.append(run_trial(cfg,variant,seed,20,loader,xv,yv,args.output,"confirmation"))
    frame = pd.DataFrame(rows)
    # Lists are preserved in JSONL; CSV is for parallel scalar comparisons.
    frame.drop(columns=["optimizer_excluded","per_horizon_mse","training_loss"]).to_csv(args.output/"metrics.csv",index=False)
    confirm = frame[frame.phase=="confirmation"]
    confirm.groupby("variant").purged_validation_mse.agg(["mean","std","count"]).sort_values("mean").to_csv(args.output/"confirmation_summary.csv")
    paired = confirm.pivot(index="seed",columns="variant",values="purged_validation_mse")
    paired.to_csv(args.output/"confirmation_paired.csv")
    manifest["status"] = "complete"
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(paired.to_string(), flush=True)


if __name__=="__main__":
    main()
