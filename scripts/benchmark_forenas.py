#!/usr/bin/env python3
"""Run a paired-seed synthetic ForeNAS comparison and write JSON measurements."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import statistics
import tempfile
import time
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from darts.architecture.darts.finalization import select_architecture
from darts.architecture.darts.genotype import build_model_from_genotype
from darts.config import DARTSEngineConfig, DARTSTrainConfig, DARTSVariant
from darts.trainer import DARTSTrainer
from darts.utils.training_helpers import reset_model_parameters

from forenas_benchmark_data import (
    read_headerless_matrix,
    read_numeric_csv,
    read_uci_electricity,
    rolling_origin_loaders,
)

from forenas_benchmark_hardware import (
    genotype_costs,
    make_tables,
    measure_deployment,
    summarize_calibration,
)

METHODS = ("forenas", "previous", "random", "dense_darts")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomically(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as temporary:
        temporary.write(text)
    Path(temporary.name).replace(path)


def run_key(seed, horizon, boundaries):
    return seed, horizon or 4, tuple(boundaries or ())


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(seed):
    generator = torch.Generator().manual_seed(seed)
    t = torch.arange(480, dtype=torch.float32)
    slow = torch.sin(t * 0.23) + 0.25 * torch.cos(t * 0.071)
    fast = 0.75 * torch.sin(t * 0.63) * (1 + 0.25 * torch.sin(t * 0.031))
    signal = torch.stack((slow + fast, slow.roll(3) - fast), dim=-1)
    signal += 0.05 * torch.randn(signal.shape, generator=generator)

    def windows(segment):
        x = torch.stack([segment[i:i + 16] for i in range(len(segment) - 19)])
        y = torch.stack([segment[i + 16:i + 20] for i in range(len(segment) - 19)])
        return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    return tuple(windows(segment) for segment in signal.split((256, 112, 112)))


def trainer_for(device, loaders):
    features, targets = loaders[0].dataset[0]
    return _make_trainer(device, features.shape[-1], features.shape[0], targets.shape[0])


def _make_trainer(device, input_dim, lookback, horizon):
    return DARTSTrainer(
        input_dim=input_dim, hidden_dims=[8, 12], forecast_horizon=horizon, seq_length=lookback,
        device=device, all_ops=["Identity", "TimeConv", "ResidualMLP"],
        arch_modes=["encoder_only"], attention_variants=["sdp"], ffn_variants=["swiglu"],
    )


def final_training(trainer, model, loaders, epochs, batches):
    return trainer.train_final_model(
        model, *loaders, epochs=epochs, learning_rate=5e-4, weight_decay=1e-5,
        patience=epochs + 1, use_amp=False, verbose=False,
        max_train_batches=batches,
    )


def candidate_pool(trainer, seed, count):
    rng = random.Random(seed)
    return [trainer._make_default_search_candidate_config(rng) for _ in range(count)]


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def local_search(trainer, loaders, args, configs):
    ranked = []
    started = time.perf_counter()
    for candidate_id, config in enumerate(configs):
        model = trainer._build_candidate_model(config)
        if args.method == "dense_darts":
            for module in model.modules():
                for flag in ("use_gumbel", "use_drnas", "adaptive_sampling"):
                    if hasattr(module, flag):
                        setattr(module, flag, False)
            result = trainer.train_darts_model(
                model, *loaders[:2], compute_metrics=False,
                train_config=DARTSTrainConfig(
                    epochs=args.search_epochs, warmup_epochs=0,
                    architecture_update_freq=1, use_amp=False, verbose=False,
                    progressive_shrinking=False, op_gdas=False, variant_gdas=False,
                    engine=DARTSEngineConfig(variant=DARTSVariant.DARTS),
                    regularization_types=["efficiency"], regularization_weights=[0.0],
                    state_mix_ortho_reg_weight=0.0, moe_balance_weight=0.0,
                    transformer_exploration_weight=0.0, edge_diversity_weight=0.0,
                    edge_usage_balance_weight=0.0, edge_identity_cap_weight=0.0,
                    edge_sharpening_max_weight=0.0,
                    max_train_batches=args.search_batches, max_val_batches=args.search_batches,
                ),
            )
            fixed = trainer.derive_final_architecture(result["model"])
            score = -trainer._evaluate_model(fixed, loaders[1])
        else:
            fixed = trainer.derive_final_architecture(model)
            trial = final_training(
                trainer, fixed, (loaders[0], loaders[1], loaders[1]),
                args.search_epochs, args.search_batches,
            )
            score = -trial["training_info"]["best_val_loss"]
            fixed = trial["model"]
        ranked.append((candidate_id, score, fixed))
    _, _, winner = max(ranked, key=lambda row: row[1])
    sync(args.device)
    search_seconds = time.perf_counter() - started
    reset_model_parameters(winner)
    final = final_training(trainer, winner, loaders, args.final_epochs, args.final_batches)
    scores = [(candidate_id, score) for candidate_id, score, _ in ranked]
    return final, scores, 0, search_seconds, None


def multifidelity_search(trainer, loaders, args, directory, configs):
    options = {}
    if args.method == "forenas":
        options = dict(
            hardware_latency_weight=args.latency_weight,
            hardware_memory_weight=args.memory_weight,
            screening_refinement_batches=args.screening_refinement_batches,
            fair_weight_sampling=args.fair_weight_sampling,
            screening_fixed_trial_batches=args.fixed_trial_batches,
            screening_fixed_trial_val_batches=args.search_val_batches or 4,
            screening_refinement_margin=args.screening_margin,
            screening_refinement_max_per_side=args.screening_max_per_side,
        )
    pool = iter(configs)
    # Inject the same seeded pool through the candidate factory while exercising
    # the real screening, promotion and training entry point on both revisions.
    with patch("darts.search.orchestrator.make_default_search_candidate_config",
               side_effect=lambda *unused, **kwargs: next(pool)):
        result = trainer.multi_fidelity_search(
            *loaders, num_candidates=args.candidates, top_k=args.top_k,
            search_epochs=args.search_epochs, final_epochs=args.final_epochs,
            use_amp=False, max_workers=1, max_samples=8, collect_stats=True,
            stats_dir=directory, run_name="search", phase3_verbose=False,
            phase3_rung_epochs=[2, args.search_epochs],
            phase3_train_max_batches=args.search_batches,
            phase3_val_max_batches=args.search_val_batches or args.search_batches,
            final_train_max_batches=args.final_batches, **options,
        )
    # Use the comparable first-pass score across the complete candidate pool.
    ranks = [(candidate["candidate_id"], candidate["score"]) for candidate in result["candidates"]]
    peak = result.get("hardware_profile", {}).get("cuda_peak_bytes_before_last_reset", 0)
    if len(ranks) != args.candidates:
        raise RuntimeError(f"expected {args.candidates} ranked candidates, got {len(ranks)}")
    phases = result["stats"]["phase_summary"]
    search_seconds = sum(phases[f"phase{phase}"]["wall_time_sec"] for phase in range(1, 5))
    decisions = {
        "screening_promoted_ids": [
            candidate["candidate_id"] for candidate in result["top_candidates"]
        ],
        "screening_refinement": phases["phase2"],
        "refinement_scores": {
            candidate["candidate_id"]: candidate["screening_refinement"]["score"]
            for candidate in result["candidates"] if "screening_refinement" in candidate
        },
        "fixed_trial_results": {
            candidate["candidate_id"]: candidate["screening_refinement"]["metrics"]
            for candidate in result["candidates"]
            if args.fixed_trial_batches and "screening_refinement" in candidate
        },
        "training_rungs": phases["phase3"]["rounds"],
        "selected_id": result["best_candidate"]["candidate"]["candidate_id"],
    }
    return result["final_results"], ranks, peak, search_seconds, decisions


@torch.inference_mode()
def test_and_latency(model, loader, device):
    model.eval()
    squared, absolute, count = 0.0, 0.0, 0
    for x, y in loader:
        error = model(x.to(device)).float() - y.to(device)
        squared += error.square().sum().item()
        absolute += error.abs().sum().item()
        count += error.numel()

    sample = next(iter(loader))[0][:1].to(device)
    for _ in range(10):
        model(sample)
    durations = []
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    for _ in range(30):
        start = time.perf_counter()
        model(sample)
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)
        durations.append((time.perf_counter() - start) * 1000)
    return squared / count, absolute / count, statistics.median(durations)


def rank_values(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = np.empty(len(values))
    start = 0
    while start < len(ordered):
        stop = start + 1
        while stop < len(ordered) and values[ordered[stop]] == values[ordered[start]]:
            stop += 1
        ranks[ordered[start:stop]] = (start + stop - 1) / 2
        start = stop
    return ranks


def ranking_correlation(scores, reference):
    paired = [(score, reference[candidate]) for candidate, score in scores if candidate in reference]
    if len(paired) < 2:
        return None
    left, right = (rank_values(values) for values in zip(*paired))
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def sample_pool_genotypes(model, count, rng):
    template = select_architecture(model)
    pools = [tuple(edge.available_ops) for cell in model.cells for edge in cell.edges]
    combinations = 1
    for ops in pools:
        combinations *= len(ops)
    if count > combinations:
        raise ValueError(f"requested {count} genotypes from a pool with {combinations} choices")
    sampled = set()
    while len(sampled) < count:
        choices = tuple(rng.choice(ops) for ops in pools)
        if choices in sampled:
            continue
        sampled.add(choices)
        genotype = deepcopy(template)
        remaining = iter(choices)
        for cell in genotype.cells:
            for edge in cell.edges:
                edge.operation = next(remaining)
                edge.op_weight = None
            cell.op_distribution = dict(Counter(edge.operation for edge in cell.edges))
        yield genotype


def oracle_scores(seed, loaders, args):
    """Fit exact fixed genotypes independently using train and validation only."""
    seed_rng(seed)
    trainer = trainer_for(args.device, loaders)
    configs = candidate_pool(trainer, seed, args.candidates)
    scores, references = {}, {}
    tables = make_tables(args.deployment_batches)
    for candidate_id, config in enumerate(configs):
        pool_seed = seed + 10_000 + 1_000 * candidate_id
        seed_rng(pool_seed)
        if args.reference_genotypes == 1:
            fixed = trainer.derive_final_architecture(trainer._build_candidate_model(config))
            genotypes = [(None, fixed)]
        else:
            model = trainer._build_candidate_model(config)
            genotypes = [(genotype, None) for genotype in sample_pool_genotypes(
                model, args.reference_genotypes, random.Random(pool_seed),
            )]
            lookup_costs = [genotype_costs(model, genotype, tables) for genotype, _ in genotypes]
            del model
        rows = []
        for index, (genotype, fixed) in enumerate(genotypes):
            fit_seed = pool_seed + 1 + index
            if genotype is not None:
                seed_rng(fit_seed)
                fixed = build_model_from_genotype(trainer._build_candidate_model(config), genotype)
            result = final_training(
                trainer, fixed, (loaders[0], loaders[1], loaders[1]),
                args.reference_epochs or args.final_epochs * 2, args.final_batches,
            )
            deployment = {}
            if tables:
                measured = measure_deployment(result["model"], loaders[1], tables, args.device)
                deployment = {
                    size: {**lookup_costs[index][size], **measured[size]} for size in tables
                }
            rows.append({
                "deployment": deployment,
                "genotype": genotype.to_dict() if genotype is not None else None,
                "fit_seed": fit_seed if genotype is not None else pool_seed,
                "validation_loss": result["training_info"]["best_val_loss"],
            })
        scores[candidate_id] = -min(row["validation_loss"] for row in rows)
        references[candidate_id] = rows
    return scores, references


def reference_scores(seed, loaders, args, fold, horizon, dataset_sha256):
    if args.reference_cache is None or args.deployment_batches:
        return oracle_scores(seed, loaders, args)
    identity = {
        "seed": seed, "fold": fold, "horizon": horizon, "data": dataset_sha256,
        "lookback": loaders[0].dataset[0][0].shape[0],
        "candidates": args.candidates, "reference_genotypes": args.reference_genotypes,
        "reference_epochs": args.reference_epochs or args.final_epochs * 2,
        "final_batches": args.final_batches, "device": args.device,
        "torch": str(torch.__version__),
    }
    identity["runner_sha256"] = file_sha256(Path(__file__))
    name = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    args.reference_cache.mkdir(parents=True, exist_ok=True)
    path = args.reference_cache / f"{name}.json"
    if path.is_file():
        cached = json.loads(path.read_text())
        return tuple({int(key): value for key, value in group.items()} for group in cached)

    scores, fits = oracle_scores(seed, loaders, args)
    write_json_atomically(path, (scores, fits))
    return scores, fits


def top_k_recall(promoted, reference):
    k = min(len(promoted), len(reference))
    if not k:
        return None
    winners = sorted(reference, key=lambda candidate: (-reference[candidate], candidate))[:k]
    return len(set(promoted) & set(winners)) / k


def estimate_search_batches(samples, target, max_batches, previous=None):
    """Interpolate a budget and use the measured miss to correct a retry."""
    low, high = samples
    if previous is not None:
        old_seconds = previous["search_seconds"]
        old_batches = previous["search_budget"]["chosen_search_batches"]
        measured = {"search_seconds": old_seconds, "search_batches": old_batches}
        if old_seconds > target and old_batches > low["search_batches"]:
            high = measured
        elif old_seconds < target and old_batches < high["search_batches"]:
            low = measured

    lower, upper = low["search_seconds"], high["search_seconds"]
    if upper <= lower:
        return min((low, high), key=lambda sample: abs(sample["search_seconds"] - target))[
            "search_batches"
        ]
    fraction = (target - lower) / (upper - lower)
    start, end = low["search_batches"], high["search_batches"]
    return max(1, min(max_batches, round(start + fraction * (end - start))))


def calibrate_search_batches(seed, loaders, args):
    """Fit a timing-only budget estimate with the same pool and validation fold."""
    pilot = copy(args)
    pilot.final_epochs = 1
    pilot.final_batches = 1
    samples = []
    # The high probe is bounded by the user's batch cap. Final fitting in
    # pilot runs uses validation for evaluation, keeping the test fold untouched.
    max_batches = min(args.search_batches, len(loaders[0]))
    if max_batches < 2:
        raise ValueError("GPU-time calibration requires at least two training batches")
    before = time.perf_counter()
    pilot.search_val_batches = args.search_val_batches or max_batches
    # Initialize kernels and optimizer paths before fitting the timing model.
    for probe, batches in enumerate((1, 1, max_batches)):
        seed_rng(seed)
        trainer = trainer_for(args.device, loaders)
        configs = candidate_pool(trainer, seed, args.candidates)
        pilot.search_batches = batches
        with tempfile.TemporaryDirectory(prefix="forenas-timing-") as directory:
            final, _, _, seconds, _ = multifidelity_search(
                trainer, (loaders[0], loaders[1], loaders[1]), pilot, directory, configs,
            )
        if probe:
            samples.append({"search_batches": batches, "search_seconds": seconds})
        del final, trainer
        gc.collect()
        sync(args.device)

    batches = estimate_search_batches(
        samples, args.search_budget_seconds, max_batches, getattr(args, "previous_timing", None),
    )
    return batches, samples, time.perf_counter() - before


def run_seed(seed, args, loaders=None, fold=None, horizon=None, dataset_sha256=None):
    seed_rng(seed)
    if loaders is None:
        loaders = make_loaders(seed)
    calibration = None
    if args.search_budget_seconds is not None:
        batches, samples, calibration_seconds = calibrate_search_batches(seed, loaders, args)
        calibration = {
            "target_seconds": args.search_budget_seconds,
            "pilot_samples": samples,
            "pilot_gpu_hours": calibration_seconds / 3600,
            "chosen_search_batches": batches,
        }
        args = copy(args)
        args.search_val_batches = args.search_val_batches or min(
            args.search_batches, len(loaders[0]),
        )
        args.search_batches = batches
        seed_rng(seed)
    trainer = trainer_for(args.device, loaders)
    configs = candidate_pool(trainer, seed, args.candidates)
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.perf_counter()
    if args.method in {"forenas", "previous"}:
        with tempfile.TemporaryDirectory(prefix="forenas-") as directory:
            final, scores, previous_peak, search_seconds, decisions = multifidelity_search(
                trainer, loaders, args, directory, configs,
            )
    else:
        final, scores, previous_peak, search_seconds, decisions = local_search(trainer, loaders, args, configs)
    if cuda:
        torch.cuda.synchronize(args.device)
    seconds = time.perf_counter() - started
    peak = max(previous_peak, torch.cuda.max_memory_allocated(args.device)) if cuda else None
    mse, mae, latency = test_and_latency(final["model"], loaders[2], args.device)
    del final, trainer
    gc.collect()
    oracle, reference_fits = reference_scores(seed, loaders, args, fold, horizon, dataset_sha256)
    deployment_calibration = summarize_calibration(reference_fits, args.deployment_batches)
    screening_recall = rung_recall = None
    if decisions is not None:
        screening_recall = top_k_recall(decisions["screening_promoted_ids"], oracle)
        rung_recall = [
            top_k_recall(row["promoted_candidate_ids"], oracle)
            for row in decisions["training_rungs"]
        ]
    if calibration is not None:
        relative_error = (search_seconds - args.search_budget_seconds) / args.search_budget_seconds
        calibration["relative_error"] = relative_error
        calibration["within_tolerance"] = abs(relative_error) <= args.search_budget_tolerance
    return dict(
        seed=seed, fold_boundaries=fold, horizon=horizon,
        search_budget=calibration, mse=mse, mae=mae, wall_seconds=seconds,
        gpu_hours=seconds / 3600 if cuda else None,
        search_gpu_hours=search_seconds / 3600 if cuda else None,
        search_seconds=search_seconds, peak_vram_bytes=peak,
        ranking_spearman=ranking_correlation(scores, oracle), latency_ms=latency,
        selection_scores=scores, reference_scores=oracle, promotion_decisions=decisions,
        reference_fits=reference_fits, deployment_calibration=deployment_calibration,
        screening_top_k_recall=screening_recall,
        rung_top_k_recall=rung_recall,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Skip completed runs from a matching output file.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, help="Headered CSV, headerless .txt.gz, or original UCI Electricity ZIP.")
    parser.add_argument("--dataset-name")
    parser.add_argument("--horizons", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--lookback", type=int, default=48)
    parser.add_argument("--origins", type=int, default=2)
    parser.add_argument("--origin-indices", type=int, nargs="+",
                        help="Run only these zero-based origins from the full rolling panel.")
    parser.add_argument("--train-rows", type=int, default=512)
    parser.add_argument("--validation-rows", type=int, default=160)
    parser.add_argument("--test-rows", type=int, default=160)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 47])
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--search-epochs", type=int, default=4)
    parser.add_argument("--search-batches", type=int, default=4,
                        help="Training batch cap, or upper cap for timing calibration.")
    parser.add_argument("--search-val-batches", type=int)
    parser.add_argument("--search-budget-seconds", type=float,
                        help="Calibrate each arm and seed to this single-GPU search wall time.")
    parser.add_argument("--search-budget-tolerance", type=float, default=0.15)
    parser.add_argument("--retry-batch-cap", type=int,
                        help="With --resume, retry timing misses with this training batch cap.")
    parser.add_argument("--final-epochs", type=int, default=4)
    parser.add_argument("--final-batches", type=int, default=8)
    parser.add_argument("--reference-genotypes", type=int, default=1)
    parser.add_argument("--reference-epochs", type=int)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--deployment-batches", type=int, nargs="+", default=[])
    parser.add_argument("--fair-weight-sampling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--screening-refinement-batches", type=int, default=3)
    parser.add_argument("--fixed-trial-batches", type=int, default=0)
    parser.add_argument("--screening-margin", type=float, default=0.1)
    parser.add_argument("--screening-max-per-side", type=int, default=3)
    parser.add_argument("--latency-weight", type=float, default=0.02)
    parser.add_argument("--memory-weight", type=float, default=0.02)
    args = parser.parse_args()
    if min(args.candidates, args.top_k, args.search_epochs, args.search_batches,
           args.final_epochs, args.final_batches, args.reference_genotypes) < 1:
        parser.error("budgets must be positive")
    if args.deployment_batches and (
        min(args.deployment_batches) < 1 or args.reference_genotypes < 2
    ):
        parser.error("deployment calibration requires positive batch sizes and at least two reference genotypes")
    if args.reference_epochs is not None and args.reference_epochs < 1:
        parser.error("reference epochs must be positive")
    if args.search_val_batches is not None and args.search_val_batches < 1:
        parser.error("search validation batch cap must be positive")
    if args.search_budget_seconds is not None:
        if args.method != "forenas" or not args.device.startswith("cuda"):
            parser.error("GPU-time calibration requires --method forenas and a CUDA device")
        if not 0 < args.search_budget_seconds < float("inf") or args.search_batches < 2:
            parser.error("GPU-time calibration requires a finite positive target and a batch cap >= 2")
    if args.retry_batch_cap is not None and (
        not args.resume or not args.output.is_file() or args.search_budget_seconds is None
        or args.retry_batch_cap < 2
    ):
        parser.error("retry requires --resume, an existing output, a search budget, and a batch cap >= 2")
    if not 0 <= args.search_budget_tolerance <= 1:
        parser.error("search budget tolerance must be between 0 and 1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key not in {"output", "resume", "reference_cache", "retry_batch_cap"}
    }
    dataset = None
    data_sha256 = None
    if args.origin_indices is None:
        settings.pop("origin_indices")
    if args.data is None:
        if args.origin_indices is not None:
            parser.error("origin indices require a dataset")
        experiments = [(seed, None, None, 4) for seed in args.seeds]
    else:
        if min(args.lookback, args.origins, *args.horizons) < 1:
            parser.error("lookback, horizons, and origins must be positive")
        load = {
            ".zip": read_uci_electricity,
            ".gz": read_headerless_matrix,
            ".txt": read_headerless_matrix,
        }.get(args.data.suffix.lower(), read_numeric_csv)
        series, columns = load(args.data)
        settings["data"] = str(args.data)
        data_sha256 = file_sha256(args.data)
        dataset = {
            "sha256": data_sha256,
            "name": args.dataset_name or args.data.stem,
            "rows": len(series),
            "columns": columns,
            "units": "training-standardized",
        }
        chosen_origins = set(args.origin_indices or range(args.origins))
        if not chosen_origins <= set(range(args.origins)):
            parser.error("origin indices must be in the full rolling panel")
        experiments = []
        for horizon in args.horizons:
            folds = rolling_origin_loaders(
                series, origins=args.origins, lookback=args.lookback, horizon=horizon,
                train_rows=args.train_rows, validation_rows=args.validation_rows,
                test_rows=args.test_rows,
            )
            for index, (boundaries, loaders) in enumerate(folds):
                if index in chosen_origins:
                    experiments.extend(
                        (seed, loaders, boundaries, horizon) for seed in args.seeds
                    )
    planned = {run_key(seed, horizon, bounds) for seed, _, bounds, horizon in experiments}
    if len(planned) != len(experiments):
        parser.error("seeds and horizons must be unique")
    metadata = {
        "method": args.method,
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "cpu",
        "settings": settings,
        "dataset": dataset,
    }
    rows, retries = [], []
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        previous["settings"].pop("reference_cache", None)
        if any(previous.get(key) != value for key, value in metadata.items()):
            parser.error("existing output differs in settings, data, hardware, or PyTorch")
        rows = previous["runs"]
        retries = previous.get("timing_retries", [])
    done = {
        run_key(row["seed"], row.get("horizon"), row.get("fold_boundaries")): index
        for index, row in enumerate(rows)
    }
    if len(done) != len(rows) or not done.keys() <= planned:
        parser.error("existing output contains duplicate or unplanned runs")
    if args.retry_batch_cap is not None and not planned <= done.keys():
        parser.error("complete the initial panel before retrying timing misses")

    for seed, loaders, boundaries, horizon in experiments:
        index = done.get(run_key(seed, horizon, boundaries))
        if index is None:
            rows.append(run_seed(seed, args, loaders, boundaries, horizon, data_sha256))
        elif args.retry_batch_cap is not None and not rows[index]["search_budget"]["within_tolerance"]:
            retry_args = copy(args)
            retry_args.search_batches = args.retry_batch_cap
            retry_args.previous_timing = rows[index]
            retry_args.search_val_batches = args.search_val_batches or min(
                args.search_batches, len(loaders[0]) if loaders is not None else len(make_loaders(seed)[0]),
            )
            retry = run_seed(seed, retry_args, loaders, boundaries, horizon, data_sha256)
            in_budget = retry["search_budget"]["within_tolerance"]
            retries.append({
                "search_batch_cap": args.retry_batch_cap,
                "replaced_original": in_budget,
                "run": rows[index] if in_budget else retry,
            })
            if in_budget:
                rows[index] = retry
        else:
            continue
        payload = {**metadata, "runs": rows}
        if retries:
            payload["timing_retries"] = retries
        write_json_atomically(args.output, payload)


if __name__ == "__main__":
    main()
