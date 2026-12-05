"""Generation4: known-level residual prediction with/without MSConv."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import experiment as exp
from anchored import AnchoredMSConv,LastLevel

torch,np,pd,api=exp.torch,exp.np,exp.pd,exp.api
HERE=Path(__file__).resolve().parent


def initialize(cfg,key,seed):
    torch.manual_seed(seed);np.random.seed(seed)
    model=api.build_model(cfg)
    if key!="baseline":
        norm,head=model.head_composer.serial_heads[:2]
        if key=="anchor_msconv":
            replacement=AnchoredMSConv(1)
            replacement._chan_mixer.load_state_dict(head.module._chan_mixer.state_dict())
        else:
            replacement=LastLevel()
        head.module=replacement
        model.head_composer=api.HeadComposer([
            api.HeadSpec(head=norm,name="revin",combine="invert"),
            api.HeadSpec(head=head,name="msconv" if key=="anchor_msconv" else "last_level",combine="invert")],output_dim=1)
    model.cuda().eval();torch.manual_seed(seed+100_000)
    with torch.no_grad():model(torch.zeros(2,50,1,device="cuda"))
    backbone={k:v for k,v in model.state_dict().items() if not k.startswith("head_composer.")}
    return model,exp.state_hash(backbone)


def trial(cfg,key,seed,loader,x,y,out,phase):
    gc.collect();torch.cuda.empty_cache()
    model,backbone_hash=initialize(cfg,key,seed)
    trainer=api.Trainer(model=model,auto_track=False)
    ids={id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in ids for p in model.parameters())
    torch.manual_seed(seed+200_000);np.random.seed(seed+200_000)
    checkpoint=exp.previous.Checkpoint(x,y);started=time.perf_counter()
    trainer.train(loader,epochs=20,callbacks=[checkpoint])
    prefix=f"{phase}_{key}_{seed}"
    torch.save(checkpoint.state,out/f"{prefix}.pt")
    np.savez_compressed(out/f"{prefix}.npz",predictions=checkpoint.pred,targets=y.numpy())
    row=dict(phase=phase,configuration=key,seed=seed,best_validation_mse=checkpoint.best,
        last_validation_mse=checkpoint.rows[-1]["validation_mse"],
        best_epoch=min(checkpoint.rows,key=lambda r:r["validation_mse"])["epoch"],
        seconds=time.perf_counter()-started,backbone_initial_sha256=backbone_hash,curve=checkpoint.rows)
    with (out/"autoresearch.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
    print(f"{phase} {key} seed={seed}: MSE={checkpoint.best:.8f}",flush=True)
    del trainer,model,checkpoint;gc.collect();torch.cuda.empty_cache()
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=HERE/"anchor_run1");args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    functions=api.load_notebook_functions(json.loads((exp.ROOT/"transfer.ipynb").read_text()))
    cfg=functions["ModelCfg"](batch_size=512)
    with (exp.ROOT/"time_series_dict.pkl").open("rb") as f:values=pickle.load(f)["S.DO FACÃO"]
    loader,x,y=functions["make_loaders_from_1d"](values,50,5,512)
    manifest=dict(status="running",configs=["baseline","anchor_msconv","anchor_no_msconv"],
        screen_seeds=[12100,12101,12102],confirmation_seeds=list(range(13100,13105)),audit_seeds=list(range(14100,14105)),
        epochs=20,metric="Best boundary-purged validation MSE; same optimizer,budget,checkpoint policy and backbone per seed",
        hypothesis="Forecast changes about the last observed level, with a no-MSConv centering ablation",
        criterion="Anchored MSConv >=3% lower confirmation mean and>=4/5 wins; positive audit mean gain",
        limitation="Validation is previously inspected; no new-data or physical-unit claims",
        library=api.foreblocks.__file__,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        head_sha256=hashlib.sha256((HERE/"anchored.py").read_bytes()).hexdigest())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2));(args.output/"head_source.py").write_text((HERE/"anchored.py").read_text())
    rows=[]
    for phase in ["screen","confirmation","audit"]:
        for seed in manifest[f"{phase}_seeds"]:
            hashes=[]
            for key in manifest["configs"]:
                row=trial(cfg,key,seed,loader,x,y,args.output,phase);rows.append(row);hashes.append(row["backbone_initial_sha256"])
            assert len(set(hashes))==1
        frame=pd.DataFrame(rows);subset=frame[frame.phase==phase]
        subset.groupby("configuration").best_validation_mse.agg(["mean","std","count"]).to_csv(args.output/f"{phase}_summary.csv")
        paired=subset.pivot(index="seed",columns="configuration",values="best_validation_mse");paired.to_csv(args.output/f"{phase}_paired.csv")
        delta=paired.anchor_msconv-paired.baseline
        manifest[f"{phase}_result"]=dict(baseline_mean=float(paired.baseline.mean()),candidate_mean=float(paired.anchor_msconv.mean()),
            no_msconv_mean=float(paired.anchor_no_msconv.mean()),relative_improvement=float(1-paired.anchor_msconv.mean()/paired.baseline.mean()),
            wins=int((delta<0).sum()),seeds=len(delta))
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    frame.drop(columns="curve").to_csv(args.output/"metrics.csv",index=False)
    c,a=manifest["confirmation_result"],manifest["audit_result"]
    manifest.update(status="complete",criterion_met=c["relative_improvement"]>=.03 and c["wins"]>=4 and a["relative_improvement"]>0)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__":main()
