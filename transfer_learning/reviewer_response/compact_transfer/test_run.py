"""Target separation, training-only source choice and immutable checkpoints."""
import numpy as np
import torch

from run import select_correlation, snapshot, split, state_hash


def test_transfer_split_has_disjoint_target_timestamps():
    parts=split(np.arange(7014,dtype=np.float32))
    timestamps={key:set((v[2][:,None]+np.arange(5)).ravel()) for key,v in parts.items()}
    assert len(parts['train'][2])==4434
    assert len(parts['selection'][2])==1119
    assert len(parts['scoring'][2])==1399
    assert not timestamps['train'] & timestamps['selection']
    assert not timestamps['selection'] & timestamps['scoring']
    assert not timestamps['train'] & timestamps['scoring']
    x,y,origins=parts['scoring']
    assert origins[0]==5611
    assert x[0,-1,0].item()==5610
    assert y[0,0,0].item()==5611


def test_correlation_source_choice_ignores_selection_and_scoring_values():
    rng=np.random.default_rng(4)
    target=rng.normal(size=7014)
    data={'target':target,'source_a':target.copy(),'source_b':rng.normal(size=7014)}
    before,_=select_correlation(data,targets=['target'])
    data['source_a'][4488:]=rng.normal(100,100,size=7014-4488)
    data['source_b'][4488:]=target[4488:]
    after,_=select_correlation(data,targets=['target'])
    assert before==after=={'target':'source_a'}


def test_correlation_ties_are_deterministic_and_targets_are_excluded():
    values=np.arange(7014,dtype=float)
    data={'target':values,'source_b':values.copy(),'source_a':values.copy()}
    chosen,ranking=select_correlation(data,targets=['target'])
    assert chosen['target']=='source_a'
    assert all(r['source']!='target' for r in ranking['target'])


def test_snapshot_is_immutable_when_training_model_changes():
    model=torch.nn.Linear(3,2)
    saved=snapshot(model)
    before=state_hash(saved)
    with torch.no_grad():
        model.weight.add_(10)
    assert state_hash(saved)==before
    assert state_hash(snapshot(model))!=before
