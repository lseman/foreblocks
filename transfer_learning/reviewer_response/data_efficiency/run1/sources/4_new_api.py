"""Original transfer.ipynb experiments ported to /data/dev/foreblocks/src.

This module imports NO historical library. Notebook windowing, seeds, epoch
budgets and cascade functions are reused, with the model factory ported to the
current API and its recovered numerical settings made explicit.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT/"src"))
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import foreblocks
from foreblocks import ForecastingModel, Trainer, TransformerDecoder, TransformerEncoder
from foreblocks.evaluation.model_evaluator import ModelEvaluator
from foreblocks.nn.embeddings.positional_encoding import PositionalEncoding
from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScaleConvHead
from foreblocks.nn.heads.blocks.revin_head import RevINHead
from foreblocks.nn.heads.core.types import HeadSpec
from foreblocks.nn.heads.engine.composer import HeadComposer
from foreblocks.nn.normalization.rms_norm import RMSNorm


def notebook_initializer(module):
    """Original transformer initialization, replacing new Gaussian defaults."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, RMSNorm)):
        if getattr(module, "weight", None) is not None:
            nn.init.ones_(module.weight)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0., std=.02)


def build_model(cfg, head_specs=None, scheduled_sampling=False):
    common = dict(input_size=cfg.input_size, d_model=256, n_heads=cfg.nhead,
                  ff_dim=cfg.dim_feedforward, dropout=cfg.dropout,
                  attention="standard", norm="rms", norm_placement="pre",
                  final_norm=True, moe_experts=0, residual="standard",
                  position="rope", patch_len=16, patch_stride=8,
                  swiglu=True, depth_scaled_init=False)
    # Old stacks added sinusoidal input encoding as well as attention RoPE.
    encoder = TransformerEncoder(**common, num_layers=cfg.num_encoder_layers,
                                 patching="shared", pos_encoder=PositionalEncoding(256, max_len=5000, scale=1.))
    encoder.apply(notebook_initializer)
    decoder = TransformerDecoder(**common, output_size=cfg.output_size,
                                 num_layers=cfg.num_decoder_layers, patching="none",
                                 informer=True, label_len=max(1, cfg.target_len//2),
                                 pos_encoder=PositionalEncoding(256, max_len=5000, scale=1.))
    decoder.apply(notebook_initializer)
    # The old decoder created its final output projection after stack init.
    if isinstance(decoder.output_projection, nn.Linear):
        decoder.output_projection.reset_parameters()
    if head_specs is None:
        specs = [HeadSpec(head=RevINHead(cfg.input_size), name="revin", combine="invert"),
                 HeadSpec(head=MultiScaleConvHead(cfg.input_size, num_scales=5,
                           use_channel_mixer=True, use_nhits_style_refinement=False), name="msconv", combine="none")]
    else:
        specs = list(head_specs)
    schedule = (lambda epoch: max(0., .95-epoch/max(1, cfg.num_decoder_layers*50))) if scheduled_sampling else None
    return ForecastingModel(encoder=encoder, decoder=decoder, target_len=cfg.target_len,
                            forecasting_strategy="seq2seq", model_type="informer-like",
                            output_size=cfg.output_size, head_composer=HeadComposer(specs, output_dim=cfg.output_size),
                            scheduled_sampling_fn=schedule,
                            input_preprocessor=None, output_postprocessor=None, output_block=None)


def load_notebook_functions(notebook, transfer=False):
    scope = dict(__name__=__name__, np=np, pd=pd, torch=torch, nn=nn,
                 dataclass=dataclass,
                 DataLoader=DataLoader, TensorDataset=TensorDataset,
                 ForecastingModel=ForecastingModel, Trainer=Trainer)
    # Future annotations need typing names for dataclass introspection.
    from typing import Dict, List, Optional, Tuple
    scope.update(Dict=Dict, List=List, Optional=Optional, Tuple=Tuple)
    wanted = {"set_seed", "get_device", "create_sliding_windows", "make_loaders_from_1d", "ModelCfg", "extract_mse"}
    tree = ast.parse("".join(notebook["cells"][10]["source"]))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in wanted]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future]+nodes, type_ignores=[]))
    exec(compile(module, "transfer.ipynb:cell10-functions", "exec"), scope)
    scope["build_model"] = build_model
    if transfer:
        tree = ast.parse("".join(notebook["cells"][12]["source"]))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        module = ast.fix_missing_locations(ast.Module(body=[future]+nodes, type_ignores=[]))
        exec(compile(module, "transfer.ipynb:cell12-functions", "exec"), scope)
    return scope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["source", "transfer", "ablation", "sensitivity"], default="source")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=1000, help="Source replay seed; notebook default is 1000")
    args = parser.parse_args()
    out = (args.output or HERE/f"new_api_{args.mode}").resolve()
    out.mkdir(exist_ok=False)
    os.environ["MLTRACKER_DIR"] = str(out/"tracking")
    torch.set_num_threads(2)
    assert Path(foreblocks.__file__).resolve().is_relative_to(PROJECT/"src"), foreblocks.__file__
    notebook = json.loads((ROOT/"transfer.ipynb").read_text())
    scope = load_notebook_functions(notebook, transfer=args.mode=="transfer")
    if args.mode in {"ablation", "sensitivity"}:
        from itertools import product
        from typing import Sequence
        scope.update(HeadSpec=HeadSpec, HeadComposer=HeadComposer, RevINHead=RevINHead,
                     MultiScaleConvHead=MultiScaleConvHead, product=product, Sequence=Sequence)
        cell = 17 if args.mode=="ablation" else 19
        tree = ast.parse("".join(notebook["cells"][cell]["source"]))
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name!="build_model"]
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future]+nodes, type_ignores=[]))
        exec(compile(module, f"transfer.ipynb:cell{cell}-functions", "exec"), scope)
        scope["build_model"] = lambda cfg, head_specs: build_model(cfg, head_specs, scheduled_sampling=cell==17)
    with (ROOT/"time_series_dict.pkl").open("rb") as f:
        data = pickle.load(f)
    cfg = scope["ModelCfg"](seq_len=50, target_len=5, batch_size=256 if args.mode in {"ablation", "sensitivity"} else 512)
    manifest = dict(status="running", mode=args.mode, library=foreblocks.__file__,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_notebook_sha256=hashlib.sha256((ROOT/"transfer.ipynb").read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256((ROOT/"time_series_dict.pkl").read_bytes()).hexdigest(),
        cfg=vars(cfg), d_model=256, patch_length=16, patch_stride=8,
        spectral_scales=5, channel_mixer=True, initialization="notebook Xavier linear weights; no new depth-scaled initialization",
        position="sinusoidal input plus attention RoPE", split="original notebook 80/20 after windowing",
        caveat="Current API port; different implementations and RNG consumption prevent a bitwise historical-runtime claim",
        model_code_sha256={str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((PROJECT/"src/foreblocks").rglob("*.py"))})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.mode == "source":
        scope["set_seed"](args.seed)
        loader, xv, yv = scope["make_loaders_from_1d"](data["S.DO FACÃO"], seq_len=50, target_len=5, batch_size=512)
        model = build_model(cfg).to("cuda")
        # Preserve notebook Trainer construction/lazy parameter timing.
        trainer = Trainer(model=model)
        before = set(dict(model.named_parameters()))
        trainer.train(loader, epochs=5)
        metrics = trainer.metrics(xv, yv)
        pred = ModelEvaluator(trainer).predict(xv)
        np.savez_compressed(out/"predictions.npz", targets=yv.numpy(), predictions=pred.detach().cpu().numpy())
        torch.save(model.state_dict(), out/"model.pt")
        manifest.update(seed=args.seed, epochs=5, metrics=metrics, saved_notebook_mse=.008279931731522083,
                        train_windows=len(loader.dataset), validation_windows=len(xv),
                        parameters_created_after_optimizer=sorted(set(dict(model.named_parameters()))-before))
        (out/"architecture.txt").write_text(str(model))
        print(json.dumps(metrics, indent=2))
    elif args.mode == "transfer":
        children = ["CACONDE", "B. BONITA", "A. VERMELHA"]
        df, states = scope["run_mother_to_child_transfer"](time_series_dict=data,
            mother="S.DO FACÃO", children=children, cfg=cfg, n_epochs_mother=20,
            n_epochs_child=20, n_runs=1, device="cuda", freeze_backbone_on_child=False)
        df.to_csv(out/"metrics.csv", index=False)
        torch.save(states, out/"child_states.pt")
        manifest.update(epochs_source=20, epochs_target=20, runs=1, children=children,
                        child_order="inferred first three graph children", behavior="notebook sequential cascade preserved")
        print(df.to_string(index=False))
    else:
        # Replay the notebook dependency: cell 8 overwrites mothers_df using
        # default graph configuration; cells 17/19 select its first node.
        graph = {"__name__": __name__}
        exec(compile("".join(notebook["cells"][3]["source"]), "transfer.ipynb:cell3", "exec"), graph)
        with (ROOT/"granger_df.pkl").open("rb") as f:
            granger = pickle.load(f)
        with (ROOT/"xcorr_df.pkl").open("rb") as f:
            xcorr = pickle.load(f)
        edges = graph["build_causal_edges"](granger, xcorr, graph["MotherNodeConfig"]())
        ranked, _ = graph["mother_nodes_from_edges"](edges)
        source_name = str(ranked.iloc[0]["node"])
        manifest.update(source=source_name, source_provenance="Literal cell8 default graph -> cell17 top_mother -> cell19 time_series_dict[top_mother]", epochs=10, runs=5 if args.mode=="ablation" else 10)
        (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
        if args.mode=="ablation":
            df = scope["run_head_ablation"](data[source_name], cfg, n_epochs=10, n_runs=5, device="cuda")
        else:
            df = scope["run_msconv_ablation"](data[source_name], cfg, n_epochs=10, n_runs=10, device="cuda")
        df.to_csv(out/"metrics.csv", index=False)
        summary = df.groupby("variant").mse.agg(["mean", "std", "count"])
        summary.to_csv(out/"summary.csv")
        print(summary.to_string())
    manifest["status"] = "complete"
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
