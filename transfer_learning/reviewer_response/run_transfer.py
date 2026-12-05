"""Bounded independent-transfer pilot using current Foreblocks on CUDA.

Prepare inputs with system Python, then run with the parent project's .venv:
 /data/dev/foreblocks/.venv/bin/python reviewer_response/run_transfer.py
This is a new explicit architecture configuration, not a historical replication.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foreblocks import ForecastingModel, TransformerDecoder, TransformerEncoder
from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScaleConvHead
from foreblocks.nn.heads.blocks.revin_head import RevINHead
from foreblocks.nn.heads.core.types import HeadSpec
from foreblocks.nn.heads.engine.composer import HeadComposer


def windows(values, device):
    w = np.lib.stride_tricks.sliding_window_view(values, 55)
    origins = np.arange(50, len(values) - 4)
    t, v = int(len(values) * .64), int(len(values) * .8)
    masks = {"train": origins+5 <= t, "validation": (origins >= t) & (origins+5 <= v), "test": origins >= v}
    return {k: (torch.tensor(w[m, :50, None].copy(), dtype=torch.float32, device=device), torch.tensor(w[m, 50:, None].copy(), dtype=torch.float32, device=device), origins[m]) for k, m in masks.items()}


def build_model(device):
    common = dict(input_size=1, d_model=64, n_heads=4, num_layers=1, ff_dim=256, dropout=.1, norm="rms", patch_len=5, patch_stride=5)
    with contextlib.redirect_stdout(io.StringIO()):
        model = ForecastingModel(encoder=TransformerEncoder(**common), decoder=TransformerDecoder(**common, output_size=1, informer=True, label_len=2), target_len=5, output_size=1, model_type="informer-like", label_len=2, head_composer=HeadComposer([HeadSpec(head=RevINHead(1), name="revin", combine="invert"), HeadSpec(head=MultiScaleConvHead(1, num_scales=4, use_channel_mixer=False), name="msconv", combine="none")], output_dim=1)).to(device)
    # Materialize sequence-length-dependent spectral weights BEFORE optimizer/copy.
    model.eval()
    with torch.no_grad():
        model(torch.zeros(2, 50, 1, device=device))
    return model


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def predict(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in x.split(256)])


def fit(model, parts, updates, seed, batch_size=128):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
    x, y, _ = parts["train"]
    vx, vy, _ = parts["validation"]
    history, best, best_state = [], float("inf"), None
    torch.cuda.synchronize()
    started = time.perf_counter()
    for step in range(1, updates+1):
        model.train()
        idx = torch.randint(len(x), (batch_size,), device=x.device)
        pred = model(x[idx])  # No target tokens passed to decoder.
        loss = (pred-y[idx]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 25 == 0 or step == updates:
            score = float((predict(model, vx)-vy).square().mean())
            torch.cuda.synchronize()
            history.append(dict(update=step, seconds=time.perf_counter()-started, training_mse=float(loss.detach()), validation_mse=score))
            if score < best:
                best, best_state = score, snapshot(model)
    model.load_state_dict(best_state)
    return history, best


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-updates", type=int, default=100)
    parser.add_argument("--target-updates", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=ROOT/"reviewer_response/transfer_pilot")
    args = parser.parse_args()
    if min(args.source_updates, args.target_updates) < 1:
        parser.error("Update budgets must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this bounded pilot")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    config_path = ROOT/"reviewer_response/transfer_inputs/config.json"
    config = json.loads(config_path.read_text())
    with np.load(config_path.parent/"arrays.npz") as arrays:
        parts = {name: windows(arrays[str(i)], device) for i, name in enumerate(config["names"])}
    args.output.mkdir(exist_ok=False)
    config.update(status="running", seeds=args.seeds, source_updates=args.source_updates, target_updates=args.target_updates, torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(0), architecture="current Foreblocks encoder-decoder, d_model64, heads4, layers1 each, ff256, patch5/stride5, RevIN, spectral pyramid4, no channel mixer, no MoE", checkpoint="best validation MSE checked every 25 updates and final update", optimizer="AdamW lr0.001 weight_decay0, batch128 sampled with replacement, gradient norm clip1", fractions=[.64,.16,.20], lookback=50, horizon=5, teacher_forcing="none", runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), precision="float32, TF32 matmul disabled", source_selection="fixed artifact graph candidates plus train-index zero-lag correlation and one prespecified random source; pilot only")
    code_root = ROOT/"foreblocks"
    config["model_code_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code_root.rglob("*.py"))}
    (args.output/"manifest.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    metrics, histories = [], []
    for seed in args.seeds:
        sources = sorted({source for choices in config["choices"].values() for source in choices.values()})
        checkpoints = {}
        for si, source in enumerate(sources):
            torch.manual_seed(seed)
            model = build_model(device)
            history, val = fit(model, parts[source], args.source_updates, seed+1000)
            checkpoints[source] = snapshot(model)
            torch.save(checkpoints[source], args.output/f"source_seed{seed}_{si}.pt")
            for row in history:
                histories.append(dict(seed=seed, phase="pretrain", source=source, target="", **row))
            print(f"seed={seed} pretrained {source}: val={val:.6g}", flush=True)
            del model
        for target in config["targets"]:
            choices = config["choices"][target]
            # Duplicate selectors share a single source run, preserving attribution.
            candidate_sources = [None]+sorted(set(choices.values()))
            for source in candidate_sources:
                torch.manual_seed(seed)
                model = build_model(device)
                initial_hash = "scratch"
                if source is not None:
                    initial_hash = state_hash(checkpoints[source])
                    model.load_state_dict(checkpoints[source])
                    assert state_hash(snapshot(model)) == initial_hash
                history, val = fit(model, parts[target], args.target_updates, seed+2000)
                if source is not None:
                    assert state_hash(checkpoints[source]) == initial_hash
                x, y, origins = parts[target]["test"]
                pred = predict(model, x).cpu().numpy()[..., 0]
                truth = y.cpu().numpy()[..., 0]
                selectors = "scratch" if source is None else ";".join(k for k,v in choices.items() if v==source)
                run_id = len(metrics)//6
                np.savez_compressed(args.output/f"predictions_{run_id:03d}.npz", origins=origins, targets=truth, predictions=pred, target=target, source="scratch" if source is None else source, seed=seed)
                for h in list(range(5))+[None]:
                    error = pred-truth if h is None else pred[:, h]-truth[:, h]
                    metrics.append(dict(seed=seed, target=target, source="scratch" if source is None else source, selectors=selectors, horizon="all" if h is None else h+1, mse=float(np.mean(error**2)), mae=float(np.mean(abs(error))), validation_mse=val, training_seconds=history[-1]["seconds"], source_checkpoint_sha256=initial_hash))
                for row in history:
                    histories.append(dict(seed=seed, phase="target", source="scratch" if source is None else source, target=target, **row))
                print(f"seed={seed} target={target} source={source}: test MSE={np.mean((pred-truth)**2):.6g}", flush=True)
                save_csv(args.output/"metrics.csv", metrics)
                save_csv(args.output/"learning_curves.csv", histories)
                del model
    config["status"] = "complete"
    (args.output/"manifest.json").write_text(json.dumps(config, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
