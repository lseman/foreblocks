"""Shared helpers for the multi-fidelity search pipeline.

ASHA-style rung-epoch budget resolution and the phase-1 (zero-cost) timing
benchmark used by :mod:`darts.search.phases.multi_fidelity`.
"""

from __future__ import annotations

import concurrent.futures
import math
import time

import torch
from torch import nn

from ...architecture.darts.finalization import select_architecture
from ...architecture.darts.genotype import build_model_from_genotype
from ...training.training_loop import _run_model_training_epoch, _run_validation_epoch
from ..candidates.pool_scoring import rescore_candidates_poolwise
from ..reporting.stats_reporting import (
    mean_std,
)

# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------


def _resolve_phase3_rung_epochs(
    *,
    search_epochs: int,
    min_epoch_budget: int,
    reduction_factor: int,
    explicit,
) -> list[int]:
    """Build monotonically increasing ASHA rung budgets ending at search_epochs."""
    max_epochs = max(1, int(search_epochs))
    if explicit:
        rung_epochs = sorted(
            {max(1, min(max_epochs, int(v))) for v in explicit if int(v) > 0}
        )
        if not rung_epochs:
            return [max_epochs]
        if rung_epochs[-1] != max_epochs:
            rung_epochs.append(max_epochs)
        return rung_epochs

    budgets: list[int] = []
    cur = max(1, min(int(min_epoch_budget), max_epochs))
    while cur < max_epochs:
        budgets.append(int(cur))
        nxt = max(cur + 1, int(cur * reduction_factor))
        if nxt >= max_epochs:
            break
        cur = nxt
    budgets.append(max_epochs)
    return sorted({int(x) for x in budgets})


def _refine_screening_cutoff(
    ranked,
    top_k,
    *,
    evaluate,
    margin,
    max_per_side,
    poolwise,
    diversity_bonus=True,
):
    """Rescore a bounded window of contenders on the same extra batches."""
    cutoff = min(top_k, len(ranked))
    if not 0 < cutoff < len(ranked):
        return ranked[:cutoff], []

    scores = [float(candidate["score"]) for candidate in ranked]
    leading, trailing = scores[cutoff - 1 : cutoff + 1]
    if not (math.isfinite(leading) and math.isfinite(trailing)):
        return ranked[:cutoff], []
    finite = [score for score in scores if math.isfinite(score)]
    tolerance = margin * (max(finite) - min(finite))
    if leading - trailing > tolerance:
        return ranked[:cutoff], []

    start = cutoff - 1
    while (
        start > max(0, cutoff - max_per_side)
        and scores[start - 1] - trailing <= tolerance
    ):
        start -= 1
    stop = cutoff + 1
    while (
        stop < min(len(ranked), cutoff + max_per_side)
        and leading - scores[stop] <= tolerance
    ):
        stop += 1

    refined = []
    for candidate in ranked[start:stop]:
        metrics = evaluate(candidate)
        base_score = float(metrics["aggregate_score"])
        success_rates = metrics.get("success_rates")
        if success_rates is not None and not any(success_rates.values()):
            base_score = float("-inf")
        refined.append(
            {
                **candidate,
                "metrics": metrics,
                "base_score": base_score,
                "score": base_score
                + (
                    float(candidate.get("diversity_bonus", 0.0))
                    if diversity_bonus
                    else 0.0
                ),
            }
        )
    if any(not math.isfinite(candidate["score"]) for candidate in refined):
        return ranked[:cutoff], refined

    if poolwise:
        rescore_candidates_poolwise(refined)
    refined.sort(key=lambda candidate: candidate["score"], reverse=True)
    selected = {candidate["candidate_id"] for candidate in refined[: cutoff - start]}
    # Keep first-pass scores comparable across the full pool for downstream
    # tiebreaks and reporting. Store the cutoff-specific evidence alongside them.
    by_id = {candidate["candidate_id"]: candidate for candidate in refined}
    for candidate in ranked[start:stop]:
        result = by_id[candidate["candidate_id"]]
        candidate["screening_refinement"] = {
            "score": result["score"],
            "metrics": result["metrics"],
        }
    promoted = ranked[:start] + [
        candidate
        for candidate in ranked[start:stop]
        if candidate["candidate_id"] in selected
    ]
    return promoted, refined


def _score_fixed_cutoff_trial(
    trainer,
    candidate,
    train_loader,
    val_loader,
    *,
    train_batches,
    val_batches,
):
    """Fit a disposable fixed model using the same supervised batches for each trial."""
    device = torch.device(trainer.device)
    rng_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        torch.random.default_generator.manual_seed(0)
        if rng_devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(0)
        genotype = select_architecture(candidate["model"])
        model = build_model_from_genotype(
            trainer._build_candidate_model(candidate),
            genotype,
        ).to(device)
        parameters = [param for param in model.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=5e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda _: 1.0
        )
        loss = nn.SmoothL1Loss()
        _run_model_training_epoch(
            model=model,
            train_model_loader=train_loader,
            model_params=parameters,
            model_optimizer=optimizer,
            model_scheduler=scheduler,
            scaler=torch.amp.GradScaler(enabled=False),
            loss_fn=loss,
            gradient_accumulation_steps=1,
            device=trainer.device,
            use_amp=False,
            verbose=False,
            epoch=0,
            max_batches=train_batches,
        )
        val_loss = _run_validation_epoch(
            model=model,
            val_loader=val_loader,
            loss_fn=loss,
            device=trainer.device,
            use_amp=False,
            verbose=False,
            max_batches=val_batches,
        )
    return {
        "aggregate_score": -val_loss,
        "validation_loss": val_loss,
        "genotype": genotype.to_dict(),
    }


def _run_phase1_benchmark(
    *, trainer, val_loader, max_samples, workers, n_candidates, run_id, logger
):
    """Run phase-1 timing benchmark at multiple worker counts."""
    results, rows = [], []
    logger.info(
        f"Phase 1 benchmark: workers={workers}, candidates_per_run={n_candidates}"
    )
    for w in workers:
        t0 = time.perf_counter()
        task_times = []

        def _task(cid):
            r = trainer._evaluate_search_candidate(
                candidate_id=cid,
                val_loader=val_loader,
                max_samples=max_samples,
                num_batches=1,
                include_timing=True,
            )
            return float(r.get("phase1_dt", 0.0))

        with concurrent.futures.ThreadPoolExecutor(max_workers=w) as ex:
            for dt in ex.map(_task, range(n_candidates)):
                task_times.append(dt)

        wall = time.perf_counter() - t0
        m, s = mean_std(task_times)
        results.append(
            {
                "workers": w,
                "ncand": n_candidates,
                "wall_time_sec": wall,
                "task_mean_sec": m,
                "task_std_sec": s,
            }
        )
        rows.append([run_id, w, n_candidates, wall, m, s])
        logger.info(
            f"[P1 bench] workers={w}: wall={wall:.3f}s mean={m:.3f}s std={s:.3f}s"
        )
    return results, rows
