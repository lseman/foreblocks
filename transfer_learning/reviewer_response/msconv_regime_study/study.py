"""Frozen temporal robustness experiment for incremental MSConv benefit."""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reviewer_response/single_model_goal"))
import single_model as native
from anchored import LastLevel

api, torch = native.api, native.torch
OUT = HERE / "run1"
SEEDS = list(range(22100, 22110))
ARMS = ("msconv", "no_msconv", "no_fft")
FRACTIONS = ((.4, .5, .6), (.6, .7, .8), (.8, .9, 1.))


def source_values():
    with (ROOT / "time_series_dict.pkl").open("rb") as f:
        return np.asarray(pickle.load(f)["S.DO FACÃO"], dtype=np.float32)


def make_windows(values):
    windows = np.lib.stride_tricks.sliding_window_view(values, 55).copy()
    return windows[:, :50], windows[:, 50:]


def fold_indices(count, fractions):
    train_end, dev_end, score_end = [int(count * f) for f in fractions]
    train = np.arange(train_end)
    dev = np.arange(train_end + 4, dev_end)
    score = np.arange(dev_end + 4, score_end)
    # Target time indices for an origin i are i+50,...,i+54.
    assert train[-1] + 54 < dev[0] + 50
    assert dev[-1] + 54 < score[0] + 50
    return train, dev, score


def descriptors(x, y):
    increments = np.diff(x.astype(np.float64), axis=1)
    return dict(
        persistence_error=((y.astype(np.float64) - x[:, -1:, ...])**2).mean(axis=1),
        volatility=increments.std(axis=1),
        trend=np.abs(x[:, -1].astype(np.float64) - x[:, 0]),
        last_jump=np.abs(increments[:, -1]),
    )


def regimes(x, y, train_indices):
    scores = descriptors(x, y)
    thresholds = {key: float(np.quantile(v[train_indices], .75)) for key, v in scores.items()}
    masks = {"all": np.ones(len(x), dtype=bool)}
    for key, value in scores.items():
        masks[f"high_{key}"] = value > thresholds[key]
        masks[f"other_{key}"] = ~masks[f"high_{key}"]
    return masks, thresholds, scores


def state_hash(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def initialize(seed, arm):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SimpleNamespace(input_size=1, output_size=1, nhead=4,
                          dim_feedforward=256, dropout=.1,
                          num_encoder_layers=1, num_decoder_layers=1, target_len=5)
    model = api.build_model(cfg)
    norm, old = model.head_composer.serial_heads[:2]
    if arm == "no_msconv":
        old.module = LastLevel()
        head = old
    else:
        head = api.MultiScaleConvHead(1, anchor_last=True, num_scales=5,
                                      use_channel_mixer=True,
                                      use_fft_filter=arm != "no_fft")
        head.module._chan_mixer.load_state_dict(old.module._chan_mixer.state_dict())
    model.head_composer = api.HeadComposer([
        api.HeadSpec(norm, name="revin", combine="invert"),
        api.HeadSpec(head, name="residual_head", combine="invert"),
    ], output_dim=1)
    model.cuda().eval()
    torch.manual_seed(seed + 100_000)
    with torch.no_grad():
        model(torch.zeros(2, 50, 1, device="cuda"))
    backbone = {k: v for k, v in model.state_dict().items() if not k.startswith("head_composer.")}
    return model, state_hash(backbone)


class Checkpoint:
    def __init__(self, x, y):
        self.x, self.y = x, y.numpy()
        self.best = float("inf")
        self.state = None
        self.prediction = None
        self.rows = []

    def on_epoch_end(self, trainer, epoch, logs):
        prediction = native.predict(trainer.model, self.x)
        loss = float(np.mean((prediction-self.y)**2))
        self.rows.append(dict(epoch=epoch+1, inner_validation_mse=loss,
                              train_mse=logs["train_loss"]))
        if loss < self.best:
            self.best = loss
            self.prediction = prediction
            self.state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}


def trial(fold, seed, arm, x, y, indices):
    train, dev, score = indices
    model, initial_hash = initialize(seed, arm)
    loader = api.DataLoader(api.TensorDataset(x[train], y[train]), batch_size=512, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in ids for p in model.parameters())
    trainer = api.Trainer(model=model, optimizer=optimizer, auto_track=False)
    checkpoint = Checkpoint(x[dev], y[dev])
    torch.manual_seed(seed+200_000)
    np.random.seed(seed+200_000)
    started = time.perf_counter()
    trainer.train(loader, epochs=20, callbacks=[checkpoint])
    assert checkpoint.state is not None and np.isfinite(checkpoint.best)
    model.load_state_dict(checkpoint.state, strict=True)
    prediction = native.predict(model, x[score])
    assert np.isfinite(prediction).all()
    prefix = f"fold{fold}_{arm}_{seed}"
    torch.save(checkpoint.state, OUT/f"{prefix}.pt")
    np.savez_compressed(OUT/f"{prefix}.npz", predictions=prediction,
                        targets=y[score].numpy(), inner_predictions=checkpoint.prediction,
                        inner_targets=y[dev].numpy(), scoring_origins=score, inner_origins=dev)
    row = dict(fold=fold, seed=seed, arm=arm, inner_mse=checkpoint.best,
               selected_epoch=min(checkpoint.rows, key=lambda r: r['inner_validation_mse'])['epoch'],
               backbone_initial_sha256=initial_hash, curve=checkpoint.rows,
               seconds=time.perf_counter()-started)
    with (OUT/'runs.jsonl').open('a') as f:
        f.write(json.dumps(row)+'\n')
    # Do not inspect or log outer scoring errors until the full run is complete.
    print(f"fold={fold} seed={seed} arm={arm} inner MSE={checkpoint.best:.8f}", flush=True)
    del model, trainer, checkpoint, optimizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    x, y = make_windows(source_values())
    assert len(x) == 6960
    xt, yt = torch.from_numpy(x.copy()).unsqueeze(-1), torch.from_numpy(y.copy()).unsqueeze(-1)
    source_files = [Path(__file__), HERE/'autoresearch.md',
                    ROOT/'reviewer_response/single_model_goal/single_model.py',
                    ROOT/'reviewer_response/single_model_goal/anchored.py',
                    ROOT/'reviewer_response/reproduction/new_api.py',
                    ROOT.parent/'src/foreblocks/nn/heads/blocks/multiscale_conv_head.py',
                    ROOT.parent/'src/foreblocks/models/forecasting.py']
    hashes = {}
    (OUT/'sources').mkdir()
    for path in source_files:
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        (OUT/'sources'/path.name).write_bytes(path.read_bytes())
    manifest = dict(status="running", created=datetime.now(timezone.utc).isoformat(),
                    seeds=SEEDS, arms=ARMS, fractions=FRACTIONS, epochs=20,
                    data_sha256=hashlib.sha256((ROOT/'time_series_dict.pkl').read_bytes()).hexdigest(),
                    source_sha256=hashes, torch_version=torch.__version__,
                    device=torch.cuda.get_device_name(), num_windows=len(x),
                    scoring_used_for_checkpoint_selection=False,
                    untouched_raw_data_test=False, folds=[])
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    for fold, fractions in enumerate(FRACTIONS, 1):
        indices = fold_indices(len(x), fractions)
        masks, thresholds, scores = regimes(x, y, indices[0])
        np.savez_compressed(OUT/f'fold{fold}_indices_regimes.npz',
                            train=indices[0], dev=indices[1], score=indices[2],
                            **{f'mask_{k}': v for k, v in masks.items()},
                            **{f'descriptor_{k}': v for k, v in scores.items()})
        manifest['folds'].append(dict(fold=fold, thresholds=thresholds,
            train_origins=len(indices[0]), inner_origins=len(indices[1]),
            scoring_origins=len(indices[2]),
            ranges={k: [int(v[0]), int(v[-1])] for k, v in zip(('train','dev','score'),indices)}))
        (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        for seed in SEEDS:
            rows = [trial(fold, seed, arm, xt, yt, indices) for arm in ARMS]
            assert len({r['backbone_initial_sha256'] for r in rows}) == 1
    manifest.update(status="complete", completed=datetime.now(timezone.utc).isoformat())
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('COMPLETE: 90 fixed runs. Outer scoring has not been inspected.',flush=True)


if __name__ == '__main__':
    main()
