"""Prespecified identity-initialized MSConv and validation-checkpoint study."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as experiment

api, torch, np, pd = experiment.api, experiment.torch, experiment.np, experiment.pd

CONFIGS = {
    "optimizer_ready": dict(variant="optimizer_ready", lr=.001),
    "identity4": dict(variant="single_residual4", lr=.001, identity=True),
    "identity5": dict(variant="identity5", lr=.001, identity=True),
    "identity4_headlr10": dict(variant="single_residual4", lr=.001, identity=True, head_lr=.01),
    "identity4_lr3e4": dict(variant="single_residual4", lr=.0003, identity=True),
    "scales4_conv": dict(variant="scales4_conv", lr=.001),
    "no_msconv": dict(variant="optimizer_ready", lr=.001, remove=True),
}
experiment.VARIANTS["identity5"] = dict(num_scales=5, use_channel_mixer=False, keep_input_residual=False)


class Checkpoint:
    def __init__(self, x, y):
        self.x, self.y = x, y.numpy()
        self.rows = []
        self.best = float("inf")
        self.state = None
        self.pred = None

    def on_epoch_end(self, trainer, epoch, logs):
        pred = api.ModelEvaluator(trainer).predict(self.x).detach().cpu().numpy()
        loss = float(np.mean((pred[4:]-self.y[4:])**2))
        self.rows.append(dict(epoch=epoch+1, validation_mse=loss, train_mse=logs["train_loss"]))
        if loss < self.best:
            self.best = loss
            self.pred = pred
            self.state = {k:v.detach().cpu().clone() for k,v in trainer.model.state_dict().items()}


def trial(cfg, key, seed, epochs, loader, x, y, out, phase):
    gc.collect()
    torch.cuda.empty_cache()
    settings = CONFIGS[key]
    model, _ = experiment.initialize_model(cfg, settings["variant"], seed)
    head = next(m for m in model.modules() if isinstance(m,api.MultiScaleConvHead))
    if settings.get("identity"):
        for projection in head.module._fuse_proj:
            torch.nn.init.zeros_(projection.dw1x1.weight)
            torch.nn.init.zeros_(projection.dw1x1.bias)
        with torch.no_grad():
            probe = torch.randn(2,50,1,device="cuda")
            torch.testing.assert_close(head(probe), probe, rtol=1e-5, atol=1e-6)
    if settings.get("remove"):
        model.head_composer = api.HeadComposer([api.HeadSpec(head=api.RevINHead(1),name="revin",combine="invert")],output_dim=1).cuda()
    params = list(model.named_parameters())
    if settings.get("head_lr"):
        groups = [dict(params=[p for n,p in params if ".serial_heads.1." not in n],lr=settings["lr"]),
                  dict(params=[p for n,p in params if ".serial_heads.1." in n],lr=settings["head_lr"])]
    else:
        groups = [p for _,p in params]
    optimizer = torch.optim.AdamW(groups,lr=settings["lr"],weight_decay=0.)
    ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert all(id(p) in ids for p in model.parameters())
    trainer = api.Trainer(model=model, optimizer=optimizer, auto_track=False)
    torch.manual_seed(seed+200_000)
    np.random.seed(seed+200_000)
    checkpoint = Checkpoint(x,y)
    torch.cuda.synchronize()
    started = time.perf_counter()
    trainer.train(loader,epochs=epochs,callbacks=[checkpoint])
    torch.cuda.synchronize()
    assert checkpoint.state is not None
    best_epoch = min(checkpoint.rows,key=lambda r:r["validation_mse"])["epoch"]
    model.load_state_dict(checkpoint.state)
    name = f"{phase}_{key}_{seed}"
    torch.save(checkpoint.state, out/f"{name}.pt")
    np.savez_compressed(out/f"{name}.npz",predictions=checkpoint.pred,targets=y.numpy())
    error = checkpoint.pred[4:]-y.numpy()[4:]
    row = dict(phase=phase,configuration=key,seed=seed,best_epoch=best_epoch,
               best_validation_mse=checkpoint.best,last_validation_mse=checkpoint.rows[-1]["validation_mse"],
               per_horizon_mse=np.mean(error**2,axis=(0,2)).tolist(),seconds=time.perf_counter()-started,
               notebook_validation_mse=float(np.mean((checkpoint.pred-y.numpy())**2)),curve=checkpoint.rows)
    with (out/"autoresearch.jsonl").open("a") as f:
        f.write(json.dumps(row)+"\n")
    print(f"{phase} {key} seed={seed}: best={checkpoint.best:.8f} epoch={best_epoch} last={row['last_validation_mse']:.8f}",flush=True)
    del trainer, model, optimizer, checkpoint, head, params, groups
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"identity_run1")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    notebook = json.loads((experiment.ROOT/"transfer.ipynb").read_text())
    functions = api.load_notebook_functions(notebook)
    cfg = functions["ModelCfg"](batch_size=512)
    with (experiment.ROOT/"time_series_dict.pkl").open("rb") as f:
        values = pickle.load(f)["S.DO FACÃO"]
    loader,x,y = functions["make_loaders_from_1d"](values,50,5,512)
    manifest = dict(status="running",configs=CONFIGS,screen_seeds=[1000,1001,1002],
        confirmation_seeds=[3000,3001,3002,3003,3004],epochs=20,
        metric="Minimum boundary-purged validation MSE across all 20 equal-budget checkpoints",
        limitations="Validation-driven model and epoch selection, no untouched test-set claim",
        source="S.DO FACÃO",library=api.foreblocks.__file__,
        rationale="Initial optimizer coverage fix gives negligible accuracy improvement; test identity-start fusion and checkpoint selection",
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    rows = []
    for seed in manifest["screen_seeds"]:
        for key in CONFIGS:
            rows.append(trial(cfg,key,seed,20,loader,x,y,args.output,"screen"))
    screen = pd.DataFrame(rows).groupby("configuration").best_validation_mse.agg(["mean","std","count"]).sort_values("mean")
    screen.to_csv(args.output/"screen_summary.csv")
    # Select only among genuine MSConv alternatives; retain no-MSConv as control.
    selected = str(screen.drop(index=["no_msconv","optimizer_ready"]).index[0])
    manifest["selected"] = selected
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for seed in manifest["confirmation_seeds"]:
        for key in dict.fromkeys(["optimizer_ready","no_msconv",selected]):
            rows.append(trial(cfg,key,seed,20,loader,x,y,args.output,"confirmation"))
    frame = pd.DataFrame(rows)
    frame.drop(columns=["curve","per_horizon_mse"]).to_csv(args.output/"metrics.csv",index=False)
    confirmation = frame[frame.phase=="confirmation"]
    confirmation.groupby("configuration").best_validation_mse.agg(["mean","std","count"]).sort_values("mean").to_csv(args.output/"confirmation_summary.csv")
    pivot = confirmation.pivot(index="seed",columns="configuration",values="best_validation_mse")
    pivot.to_csv(args.output/"confirmation_paired.csv")
    manifest["status"] = "complete"
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(pivot.to_string(),flush=True)


if __name__=="__main__":
    main()
