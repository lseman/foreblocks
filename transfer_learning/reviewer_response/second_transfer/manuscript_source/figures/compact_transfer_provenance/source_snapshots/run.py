"""Small source-selection comparison using the exact proposed model."""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'reviewer_response/single_model_goal'))
import single_model as native

torch, api = native.torch, native.api
OUT = HERE/'run1'
TARGETS = ['A. VERMELHA', 'B. BONITA', 'CACONDE']
GRAPH = 'S.DO FACÃO'
SEEDS = [30100, 30101, 30102]


def state_hash(state):
    result=hashlib.sha256()
    for name,value in sorted(state.items()):
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def split(values):
    values=np.asarray(values,dtype=np.float32)
    windows=np.lib.stride_tricks.sliding_window_view(values,55)
    origins=np.arange(50,len(values)-4)
    train_end,selection_end=int(.64*len(values)),int(.8*len(values))
    masks=dict(train=origins+5<=train_end,
               selection=(origins>=train_end)&(origins+5<=selection_end),
               scoring=origins>=selection_end)
    result={key:(torch.tensor(windows[mask,:50,None].copy()),
                 torch.tensor(windows[mask,50:,None].copy()),origins[mask])
            for key,mask in masks.items()}
    assert result['train'][2][-1]+4 < result['selection'][2][0]
    assert result['selection'][2][-1]+4 < result['scoring'][2][0]
    return result


def select_correlation(data,targets=TARGETS):
    end=int(.64*7014)
    eligible=sorted(k for k,v in data.items() if k not in targets and len(v)==7014
                    and np.isfinite(v).all() and np.std(v[:end])>0)
    ranking={}
    for target in targets:
        rows=[dict(source=k,absolute_correlation=abs(float(np.corrcoef(
            np.asarray(data[target])[:end],np.asarray(data[k])[:end])[0,1]))) for k in eligible]
        ranking[target]=sorted(rows,key=lambda r:(-r['absolute_correlation'],r['source']))
    return {target:ranking[target][0]['source'] for target in targets},ranking


class Best:
    def __init__(self,x,y):
        self.x,self.y=x,y.numpy()
        self.best=float('inf');self.state=None;self.rows=[]
        self.started=time.perf_counter()

    def on_epoch_end(self,trainer,epoch,logs):
        prediction=native.predict(trainer.model,self.x)
        score=float(np.mean((prediction-self.y)**2))
        torch.cuda.synchronize()
        self.rows.append(dict(epoch=epoch+1,seconds=time.perf_counter()-self.started,
                             train_mse=logs['train_loss'],selection_mse=score))
        if score<self.best:
            self.best=score;self.state=snapshot(trainer.model)


def train(model,parts,seed,prefix,metadata):
    before=state_hash(snapshot(model))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0.)
    registered={id(p) for group in optimizer.param_groups for p in group['params']}
    assert all(id(p) in registered for p in model.parameters())
    loader=api.DataLoader(api.TensorDataset(parts['train'][0],parts['train'][1]),
                          batch_size=512,shuffle=True)
    trainer=api.Trainer(model=model,optimizer=optimizer,auto_track=False)
    torch.manual_seed(seed);np.random.seed(seed)
    torch.cuda.synchronize()
    callback=Best(*parts['selection'][:2])
    trainer.train(loader,epochs=20,callbacks=[callback])
    torch.cuda.synchronize()
    seconds=time.perf_counter()-callback.started
    assert callback.state is not None
    model.load_state_dict(callback.state,strict=True)
    predictions=native.predict(model,parts['scoring'][0])
    assert np.isfinite(predictions).all()
    torch.save(callback.state,OUT/f'{prefix}.pt')
    np.savez_compressed(OUT/f'{prefix}.npz',predictions=predictions,
                        targets=parts['scoring'][1].numpy(),origins=parts['scoring'][2])
    row=dict(**metadata,prefix=prefix,initial_hash=before,
             final_hash=state_hash(callback.state),seconds=seconds,
             selected_epoch=min(callback.rows,key=lambda r:r['selection_mse'])['epoch'],
             selection_mse=callback.best,curve=callback.rows)
    with (OUT/'runs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(prefix,'selected epoch',row['selected_epoch'],'selection MSE',row['selection_mse'],flush=True)
    state=callback.state
    del trainer,optimizer,loader,callback
    return state,row


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    with (ROOT/'time_series_dict.pkl').open('rb') as f:data=pickle.load(f)
    choices,rankings=select_correlation(data)
    sources=sorted(set([GRAPH]+list(choices.values())))
    names=sorted(set(TARGETS+sources))
    parts={name:split(data[name]) for name in names}
    manifest=dict(status='running',created=datetime.now(timezone.utc).isoformat(),
        targets=TARGETS,graph_source=GRAPH,correlation_sources=choices,
        seeds=SEEDS,sources=sources,epochs_source=20,epochs_target=20,batch_size=512,
        raw_boundaries=[4488,5611,7014],model='Exact proposed native anchored MSConv',
        source_selection_prefix_end=4488,graph_fitting_interval_verified=False,
        calendar_alignment_verified=False,preprocessing_provenance_verified=False,
        scale='saved-array scale',teacher_forcing=False,ensemble=False,
        inference_history=50,horizon=5,library=api.foreblocks.__file__,
        torch_version=torch.__version__,device=torch.cuda.get_device_name(),
        data_sha256=hashlib.sha256((ROOT/'time_series_dict.pkl').read_bytes()).hexdigest(),
        split_counts={k:len(v[2]) for k,v in parts[TARGETS[0]].items()})
    (OUT/'sources').mkdir()
    hashes={}
    for p in [Path(__file__),HERE/'autoresearch.md',ROOT/'reviewer_response/single_model_goal/single_model.py',
              ROOT/'reviewer_response/reproduction/new_api.py',
              ROOT.parent/'src/foreblocks/nn/heads/blocks/multiscale_conv_head.py',
              ROOT.parent/'src/foreblocks/models/forecasting.py']:
        (OUT/'sources'/p.name).write_bytes(p.read_bytes())
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest['source_sha256']=hashes
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (OUT/'correlation_rankings.json').write_text(json.dumps(rankings,indent=2,ensure_ascii=False)+'\n')
    for seed in SEEDS:
        checkpoints={};source_rows={};initial_hash=None
        for i,source in enumerate(sources):
            model=native.build_model(seed)
            current=state_hash(snapshot(model))
            if initial_hash is None:initial_hash=current
            assert current==initial_hash
            checkpoints[source],source_rows[source]=train(model,parts[source],seed+200_000,
                f'source{i}_{seed}',dict(phase='source',source=source,target='',arm='pretrain',seed=seed))
            del model;gc.collect();torch.cuda.empty_cache()
        for i,target in enumerate(TARGETS):
            for arm,source in [('scratch',None),('graph',GRAPH),('correlation',choices[target])]:
                model=native.build_model(seed)
                assert state_hash(snapshot(model))==initial_hash
                if source is not None:
                    frozen_hash=state_hash(checkpoints[source])
                    model.load_state_dict(checkpoints[source],strict=True)
                    assert state_hash(snapshot(model))==frozen_hash
                _,row=train(model,parts[target],seed+300_000,f'target{i}_{arm}_{seed}',
                    dict(phase='target',source=source,target=target,arm=arm,seed=seed,
                         source_training_seconds=0. if source is None else source_rows[source]['seconds'],
                         source_checkpoint_hash=None if source is None else frozen_hash))
                if source is not None:assert state_hash(checkpoints[source])==frozen_hash
                del model;gc.collect();torch.cuda.empty_cache()
    manifest.update(status='complete',completed=datetime.now(timezone.utc).isoformat())
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('COMPLETE: all source/target runs saved; no scoring-driven selection.',flush=True)


if __name__=='__main__':
    main()
