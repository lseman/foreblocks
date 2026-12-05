"""Matched ablations and structural sensitivity for the frozen anchored model.

Run with /tmp/transfer-paper-repro-env/bin/python. No tuning or model promotion.
Existing ten-seed controls are reused only after replaying the reference seed.
"""
from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import single_model as native
from anchored import LastLevel

api, torch, np = native.api, native.torch, native.np
HERE = Path(__file__).resolve().parent
OUT = HERE / "revised_ablation_run1"
SEEDS = list(range(13100, 13105)) + list(range(14100, 14105))
CONFIGS = {"no_revin": {"revin": False}}
CONFIGS.update({f"scales{s}_mixer{int(m)}": {"scales": s, "mixer": m}
                for s in (3, 4, 5) for m in (False, True)})


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize(seed, *, scales=5, mixer=True, revin=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SimpleNamespace(input_size=1, output_size=1, nhead=4,
                          dim_feedforward=256, dropout=.1,
                          num_encoder_layers=1, num_decoder_layers=1, target_len=5)
    model = api.build_model(cfg)
    norm, old = model.head_composer.serial_heads[:2]
    head = api.MultiScaleConvHead(1, anchor_last=True, num_scales=scales,
                                  use_channel_mixer=mixer)
    if mixer:
        head.module._chan_mixer.load_state_dict(old.module._chan_mixer.state_dict())
    specs = [api.HeadSpec(norm, name="revin", combine="invert")] if revin else []
    specs.append(api.HeadSpec(head, name="msconv", combine="invert"))
    model.head_composer = api.HeadComposer(specs, output_dim=1)
    model.cuda().eval()
    torch.manual_seed(seed + 100_000)
    with torch.no_grad():
        model(torch.zeros(2, 50, 1, device="cuda"))
    backbone = {k: v for k, v in model.state_dict().items()
                if not k.startswith("head_composer.")}
    return model, state_hash(backbone)


def trial(key, seed, options, loader, x, y):
    gc.collect()
    torch.cuda.empty_cache()
    model, backbone = initialize(seed, **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    trainer = api.Trainer(model=model, optimizer=optimizer, auto_track=False)
    ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in ids for p in model.parameters())
    torch.manual_seed(seed + 200_000)
    np.random.seed(seed + 200_000)
    checkpoint = native.BestCheckpoint(x, y)
    started = time.perf_counter()
    trainer.train(loader, epochs=20, callbacks=[checkpoint])
    assert checkpoint.state is not None and np.isfinite(checkpoint.best)
    prefix = f"{key}_{seed}"
    torch.save(checkpoint.state, OUT / f"{prefix}.pt")
    np.savez_compressed(OUT / f"{prefix}.npz", predictions=checkpoint.prediction,
                        targets=y.numpy())
    row = dict(configuration=key, seed=seed, settings=options,
               best_validation_mse=checkpoint.best,
               best_epoch=min(checkpoint.rows, key=lambda r: r["validation_mse"])["epoch"],
               seconds=time.perf_counter()-started,
               backbone_initial_sha256=backbone, curve=checkpoint.rows)
    with (OUT / "runs.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{key} seed={seed} MSE={checkpoint.best:.9f}", flush=True)
    return row


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    loader, x, y = native.data()
    assert len(x) - 4 == 1388
    manifest = dict(status="running", seeds=SEEDS, configs=CONFIGS, epochs=20,
                    optimizer="AdamW", lr=.001, weight_decay=0, batch_size=512,
                    scoring_origins=1388, excluded_initial_origins=4,
                    checkpoint="minimum boundary-purged validation MSE",
                    frozen_proposed_configuration="scales5_mixer1",
                    no_revin="Remove normalization and inverse; retain raw last-level centering/restoration",
                    purpose="Descriptive ablation and sensitivity; no reselection of proposed model",
                    limitation="Repeatedly inspected saved-array validation; not an untouched test",
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    data_sha256=hashlib.sha256((native.ROOT/'time_series_dict.pkl').read_bytes()).hexdigest(),
                    library=api.foreblocks.__file__, torch_version=torch.__version__,
                    device=torch.cuda.get_device_name())
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "runner_source.py").write_text(Path(__file__).read_text())
    replay = trial("reference_replay", 13100, {}, loader, x, y)
    recorded = json.loads((HERE / "anchor_run1/native_api_reload_verification.json").read_text())
    expected = next(r['mse'] for r in recorded if r['seed'] == 13100)
    np.testing.assert_allclose(replay['best_validation_mse'], expected, rtol=1e-5, atol=1e-8)
    manifest['reference_replay_mse'] = replay['best_validation_mse']
    rows = []
    for seed in SEEDS:
        for key, options in CONFIGS.items():
            if key == "scales5_mixer1":
                continue  # Exactly the frozen model; reuse its existing scored runs.
            rows.append(trial(key, seed, options, loader, x, y))
        assert len({r['backbone_initial_sha256'] for r in rows if r['seed']==seed}) == 1
    manifest.update(status="complete", new_trials=len(rows), reused_reference_trials=10)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
