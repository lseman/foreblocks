"""Matched single-model test of normalized scale fusion and bounded residuals."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import pickle
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reviewer_response/msconv_optimization"))
import identity_study as previous

api, torch, np, pd = previous.api, previous.torch, previous.np, previous.pd

# Rejected gates remain reproducible from their captured implementation. They
# are not promoted to the production API alongside the winning anchor option.
_spec = importlib.util.spec_from_file_location("experimental_gated_msconv", HERE/"gated_run1/head_source.py")
_gated_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gated_module)
ExperimentalGatedHead = _gated_module.MultiScaleConvHead

CONFIGS = {
    "baseline": {},
    "residual10_mlp": {"residual_scale_init": .1},
    "residual10_no_mixer": {"residual_scale_init": .1, "use_channel_mixer": False},
    "weighted_only": {"fusion_mode": "weighted", "use_channel_mixer": False, "keep_input_residual": False},
    "weighted10_5": {"fusion_mode": "weighted", "residual_scale_init": .1, "use_channel_mixer": False},
    "weighted10_4": {"fusion_mode": "weighted", "residual_scale_init": .1, "use_channel_mixer": False, "num_scales": 4},
    "weighted10_mlp": {"fusion_mode": "weighted", "residual_scale_init": .1},
    "weighted10_fine": {"fusion_mode": "weighted", "residual_scale_init": .1, "fine_weight_init": .9, "use_channel_mixer": False},
    "weighted50_5": {"fusion_mode": "weighted", "residual_scale_init": .5, "use_channel_mixer": False},
    "weighted_identity": {"fusion_mode": "weighted", "residual_scale_init": 0., "use_channel_mixer": False},
    "weighted10_headlr": {"fusion_mode": "weighted", "residual_scale_init": .1, "use_channel_mixer": False, "head_lr": .01},
}


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize(cfg, key, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = api.build_model(cfg)
    options = {k:v for k,v in CONFIGS[key].items() if k != "head_lr"}
    if options:
        old = next(m for m in model.modules() if isinstance(m, api.MultiScaleConvHead))
        replacement = ExperimentalGatedHead(1, **options)
        if options.get("use_channel_mixer", True):
            replacement.module._chan_mixer.load_state_dict(old.module._chan_mixer.state_dict())
        old.module = replacement.module
    model.cuda().eval()
    # Reset before lazy initialization: same fusion projection values at a given
    # depth, and identical backbone across all configurations for each seed.
    torch.manual_seed(seed+100_000)
    with torch.no_grad():
        model(torch.zeros(2,50,1,device="cuda"))
    initial = {k:v for k,v in model.state_dict().items() if not k.startswith("head_composer.")}
    return model, state_hash(initial)


def trial(cfg, key, seed, loader, x, y, out, phase, epochs):
    gc.collect()
    torch.cuda.empty_cache()
    model, backbone_hash = initialize(cfg,key,seed)
    settings = CONFIGS[key]
    if "head_lr" in settings:
        named = list(model.named_parameters())
        parameters = [dict(params=[p for n,p in named if ".serial_heads.1." not in n],lr=.001),
                      dict(params=[p for n,p in named if ".serial_heads.1." in n],lr=settings["head_lr"])]
    else:
        parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters,lr=.001,weight_decay=0.)
    ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert all(id(p) in ids for p in model.parameters())
    trainer = api.Trainer(model=model,optimizer=optimizer,auto_track=False)
    torch.manual_seed(seed+200_000)
    np.random.seed(seed+200_000)
    checkpoint = previous.Checkpoint(x,y)
    torch.cuda.synchronize()
    started = time.perf_counter()
    trainer.train(loader,epochs=epochs,callbacks=[checkpoint])
    torch.cuda.synchronize()
    assert checkpoint.state is not None
    model.load_state_dict(checkpoint.state)
    head = next(m for m in model.modules() if isinstance(m,api.MultiScaleConvHead)).module
    fusion_logits = getattr(head,"fusion_logits",None)
    residual_logit = getattr(head,"residual_logit",None)
    weights = fusion_logits.detach().sigmoid().cpu().tolist() if fusion_logits is not None else None
    residual = float(residual_logit.detach().tanh()) if residual_logit is not None else None
    best_epoch = min(checkpoint.rows,key=lambda r:r["validation_mse"])["epoch"]
    prefix = f"{phase}_{key}_{seed}"
    torch.save(checkpoint.state,out/f"{prefix}.pt")
    np.savez_compressed(out/f"{prefix}.npz",predictions=checkpoint.pred,targets=y.numpy())
    error = checkpoint.pred[4:]-y.numpy()[4:]
    row = dict(phase=phase,configuration=key,seed=seed,epochs=epochs,best_epoch=best_epoch,
        best_validation_mse=checkpoint.best,last_validation_mse=checkpoint.rows[-1]["validation_mse"],
        mae=float(np.mean(abs(error))),horizon_mse=np.mean(error**2,axis=(0,2)).tolist(),
        notebook_validation_mse=float(np.mean((checkpoint.pred-y.numpy())**2)),
        seconds=time.perf_counter()-started,backbone_initial_sha256=backbone_hash,
        fine_weights=weights,residual_scale=residual,curve=checkpoint.rows)
    with (out/"autoresearch.jsonl").open("a") as f:
        f.write(json.dumps(row)+"\n")
    print(f"{phase} {key} seed={seed}: MSE={checkpoint.best:.8f}, epoch={best_epoch}, residual={residual}",flush=True)
    del model, trainer, optimizer, parameters, checkpoint, head
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"gated_run1")
    parser.add_argument("--epochs",type=int,default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    assert str(api.foreblocks.__file__).startswith("/data/dev/foreblocks/src/")
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    functions = api.load_notebook_functions(notebook)
    cfg = functions["ModelCfg"](batch_size=512)
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        values = pickle.load(f)["S.DO FACÃO"]
    loader,x,y = functions["make_loaders_from_1d"](values,50,5,512)
    manifest = dict(status="running",configs=CONFIGS,cfg=asdict(cfg),epochs=args.epochs,
        screen_seeds=[1100,1101,1102],confirmation_seeds=[4100,4101,4102,4103,4104],
        audit_seeds=[5100,5101,5102,5103,5104],source="S.DO FACÃO",library=api.foreblocks.__file__,
        metric="Single-model minimum purged validation MSE across 20 equally budgeted checkpoints",
        purge_origins=4,limitations="Repeatedly inspected saved-array validation; no untouched test or metre-scale claim",
        selection="Lowest screen mean among non-baseline configurations; freeze before fresh-seed confirmation and audit",
        success_criterion="At least 3% mean reduction and 4/5 seed wins in confirmation; improvement must not reverse in audit",
        backbone_control="Identical backbone initial SHA256 per seed; identical epoch, batch, optimizer, data and training RNG",
        data_sha256=hashlib.sha256((ROOT/"time_series_dict.pkl").read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        head_sha256=hashlib.sha256((ROOT.parent/"src/foreblocks/nn/heads/blocks/multiscale_conv_head.py").read_bytes()).hexdigest(),
        python=sys.version,torch=torch.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name())
    (args.output/"runner_source.py").write_text(Path(__file__).read_text())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows = []
    for seed in manifest["screen_seeds"]:
        base_hash = None
        for key in CONFIGS:
            row = trial(cfg,key,seed,loader,x,y,args.output,"screen",args.epochs)
            if base_hash is None:
                base_hash = row["backbone_initial_sha256"]
            assert base_hash==row["backbone_initial_sha256"]
            rows.append(row)
    screen = pd.DataFrame(rows).groupby("configuration").best_validation_mse.agg(["mean","std","count"]).sort_values("mean")
    screen.to_csv(args.output/"screen_summary.csv")
    selected = str(screen.drop(index="baseline").index[0])
    manifest["selected"] = selected
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for phase in ["confirmation","audit"]:
        for seed in manifest[f"{phase}_seeds"]:
            hashes = []
            for key in ["baseline",selected]:
                row = trial(cfg,key,seed,loader,x,y,args.output,phase,args.epochs)
                hashes.append(row["backbone_initial_sha256"])
                rows.append(row)
            assert hashes[0]==hashes[1]
        frame = pd.DataFrame(rows)
        subset = frame[frame.phase==phase]
        subset.groupby("configuration").best_validation_mse.agg(["mean","std","count"]).to_csv(args.output/f"{phase}_summary.csv")
        paired = subset.pivot(index="seed",columns="configuration",values="best_validation_mse")
        paired.to_csv(args.output/f"{phase}_paired.csv")
        delta = paired[selected]-paired.baseline
        manifest[f"{phase}_result"] = dict(baseline_mean=float(paired.baseline.mean()),candidate_mean=float(paired[selected].mean()),
            relative_improvement=float(1-paired[selected].mean()/paired.baseline.mean()),wins=int((delta<0).sum()),seeds=len(delta))
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    frame.drop(columns=["curve","horizon_mse","fine_weights"]).to_csv(args.output/"metrics.csv",index=False)
    confirmation, audit = manifest["confirmation_result"],manifest["audit_result"]
    manifest["criterion_met"] = confirmation["relative_improvement"]>=.03 and confirmation["wins"]>=4 and audit["relative_improvement"]>0
    manifest["status"] = "complete"
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"selected":selected,"confirmation":confirmation,"audit":audit,"criterion_met":manifest["criterion_met"]},indent=2),flush=True)


if __name__=="__main__":
    main()
