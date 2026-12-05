"""Generation3: preserve baseline function/initial weights, learn bounded gates."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import time
from pathlib import Path

import experiment as exp
from balanced import BalancedMSConv

torch,np,pd,api = exp.torch,exp.np,exp.pd,exp.api
HERE = Path(__file__).resolve().parent
CONFIGS = {
    "baseline": {},
    "balanced_static": dict(learn_scale=True),
    "residual_one": dict(learn_scale=False,learn_residual=True),
    "balanced_both": dict(learn_scale=True,learn_residual=True),
    "adaptive": dict(learn_scale=True,adaptive=True),
    "adaptive_both": dict(learn_scale=True,learn_residual=True,adaptive=True),
    "adaptive_fast": dict(learn_scale=True,learn_residual=True,adaptive=True,gate_lr=.01),
    "adaptive_temporal": dict(learn_scale=True,learn_residual=True,adaptive=True,temporal_kernel=5),
}


def initialize(cfg,key,seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = api.build_model(cfg)
    if key!="baseline":
        head = next(m for m in model.modules() if isinstance(m,api.MultiScaleConvHead))
        replacement = BalancedMSConv(1,**{k:v for k,v in CONFIGS[key].items() if k!="gate_lr"})
        replacement._chan_mixer.load_state_dict(head.module._chan_mixer.state_dict())
        head.module = replacement
    model.cuda().eval()
    torch.manual_seed(seed+100_000)
    with torch.no_grad():
        model(torch.zeros(2,50,1,device="cuda"))
    core = {k:v for k,v in model.state_dict().items() if not any(t in k for t in ["relative_logits","output_logit","context_net",".temporal."])}
    with torch.no_grad():
        # Deterministic probe independent of RNG or training/validation labels.
        x = torch.linspace(-1,1,100,device="cuda").reshape(2,50,1)
        prediction = model(x).detach().cpu().numpy()
    return model,exp.state_hash(core),prediction


def trial(cfg,key,seed,loader,x,y,out,phase):
    gc.collect();torch.cuda.empty_cache()
    model,core_hash,probe = initialize(cfg,key,seed)
    named = list(model.named_parameters())
    gate_tokens = ["relative_logits","output_logit","context_net",".temporal."]
    gate_lr = CONFIGS[key].get("gate_lr",.001)
    groups = [dict(params=[p for n,p in named if not any(t in n for t in gate_tokens)],lr=.001),
              dict(params=[p for n,p in named if any(t in n for t in gate_tokens)],lr=gate_lr)]
    optimizer = torch.optim.AdamW(groups,lr=.001,weight_decay=0.)
    trainer = api.Trainer(model=model,optimizer=optimizer,auto_track=False)
    torch.manual_seed(seed+200_000);np.random.seed(seed+200_000)
    checkpoint = exp.previous.Checkpoint(x,y)
    started = time.perf_counter()
    trainer.train(loader,epochs=20,callbacks=[checkpoint])
    model.load_state_dict(checkpoint.state)
    prefix = f"{phase}_{key}_{seed}"
    torch.save(checkpoint.state,out/f"{prefix}.pt")
    np.savez_compressed(out/f"{prefix}.npz",predictions=checkpoint.pred,targets=y.numpy())
    row = dict(phase=phase,configuration=key,seed=seed,best_validation_mse=checkpoint.best,
        last_validation_mse=checkpoint.rows[-1]["validation_mse"],
        best_epoch=min(checkpoint.rows,key=lambda r:r["validation_mse"])["epoch"],
        seconds=time.perf_counter()-started,initial_core_sha256=core_hash,
        probe=probe.tolist(),curve=checkpoint.rows)
    with (out/"autoresearch.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
    print(f"{phase} {key} seed={seed}: MSE={checkpoint.best:.8f}",flush=True)
    del model,trainer,optimizer,checkpoint,named,groups
    gc.collect();torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=HERE/"balanced_run1");args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    functions = api.load_notebook_functions(json.loads((exp.ROOT/"transfer.ipynb").read_text()))
    cfg = functions["ModelCfg"](batch_size=512)
    with (exp.ROOT/"time_series_dict.pkl").open("rb") as f:values=pickle.load(f)["S.DO FACÃO"]
    loader,x,y = functions["make_loaders_from_1d"](values,50,5,512)
    manifest = dict(status="running",configs=CONFIGS,screen_seeds=[9100,9101,9102],
        confirmation_seeds=list(range(10100,10105)),audit_seeds=list(range(11100,11105)),
        epochs=20,source="S.DO FACÃO",library=api.foreblocks.__file__,
        hypothesis="Changing initial signal amplification confounded earlier gates. All candidates now exactly preserve the baseline initial function and core weights.",
        metric="Best boundary-purged validation MSE; single model, equal budget/checkpoints",
        criterion="Confirmation >=3% lower mean and>=4/5 wins; positive audit mean gain",
        limitation="Previously inspected validation; seed checks are not new-data tests",
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        module_sha256=hashlib.sha256((HERE/"balanced.py").read_bytes()).hexdigest())
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2));(args.output/"module_source.py").write_text((HERE/"balanced.py").read_text())
    rows=[];selected=None
    for phase in ["screen","confirmation","audit"]:
        keys=list(CONFIGS) if phase=="screen" else ["baseline",selected]
        for seed in manifest[f"{phase}_seeds"]:
            core=None;probe=None
            for key in keys:
                row=trial(cfg,key,seed,loader,x,y,args.output,phase)
                if core is None:core=row["initial_core_sha256"];probe=np.array(row["probe"])
                assert row["initial_core_sha256"]==core
                np.testing.assert_allclose(np.array(row["probe"]),probe,rtol=1e-5,atol=1e-6)
                rows.append(row)
        frame=pd.DataFrame(rows);subset=frame[frame.phase==phase]
        summary=subset.groupby("configuration").best_validation_mse.agg(["mean","std","count"]).sort_values("mean");summary.to_csv(args.output/f"{phase}_summary.csv")
        paired=subset.pivot(index="seed",columns="configuration",values="best_validation_mse");paired.to_csv(args.output/f"{phase}_paired.csv")
        if phase=="screen":selected=str(summary.drop(index="baseline").index[0]);manifest["selected"]=selected
        delta=paired[selected]-paired.baseline
        manifest[f"{phase}_result"]=dict(baseline_mean=float(paired.baseline.mean()),candidate_mean=float(paired[selected].mean()),relative_improvement=float(1-paired[selected].mean()/paired.baseline.mean()),wins=int((delta<0).sum()),seeds=len(delta))
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    frame.drop(columns=["probe","curve"]).to_csv(args.output/"metrics.csv",index=False)
    c,a=manifest["confirmation_result"],manifest["audit_result"]
    manifest.update(status="complete",criterion_met=c["relative_improvement"]>=.03 and c["wins"]>=4 and a["relative_improvement"]>0)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n");print(json.dumps(manifest,indent=2),flush=True)


if __name__=="__main__":main()
