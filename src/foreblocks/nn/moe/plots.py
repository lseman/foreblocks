"""Diagnostic figures for MoE routing. Matplotlib loads on the first plot."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _subplots(*, figsize):
    import matplotlib.pyplot as plt

    return plt.subplots(figsize=figsize)


def _steps(d: dict[str, list[Any]]) -> np.ndarray:
    return np.asarray(d.get("step", []), dtype=float)


def _stack_list_of_lists(x: list[list[float]]) -> np.ndarray:
    return np.asarray(x, dtype=float) if len(x) > 0 else np.zeros((0,))


def plot_expert_utilization_over_time(
    log: dict[str, list[Any]], title="Expert Utilization"
):
    steps = _steps(log)
    util = np.asarray(log.get("expert_util", []), dtype=float)  # [S, E]
    if util.ndim != 2 or util.shape[0] == 0:
        return None
    fig, ax = _subplots(figsize=(9, 4))
    ax.stackplot(steps, util.T, step="mid")
    ax.set_xlabel("Step")
    ax.set_ylabel("Fraction of routed tokens")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


def plot_load_imbalance_cv(
    log: dict[str, list[Any]], title="Expert Load Imbalance (CV)"
):
    util = np.asarray(log.get("expert_util", []), dtype=float)  # [S, E]
    steps = _steps(log)
    if util.ndim != 2 or util.shape[0] == 0:
        return None
    mean = util.mean(axis=1) + 1e-12
    cv = util.std(axis=1) / mean
    fig, ax = _subplots(figsize=(7, 3))
    ax.plot(steps, cv)
    ax.set_xlabel("Step")
    ax.set_ylabel("CV ↓")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


def plot_entropy_and_aux(log: dict[str, list[Any]]):
    steps = _steps(log)
    ent = _stack_list_of_lists(log.get("router_entropy", []))
    aux = _stack_list_of_lists(log.get("aux_loss", []))
    fig, ax = _subplots(figsize=(9, 3))
    if len(ent) > 0:
        ax.plot(steps[: len(ent)], ent, label="Router Entropy")
    if len(aux) > 0:
        ax.plot(steps[: len(aux)], aux, label="Aux Loss")
    ax.set_xlabel("Step")
    ax.set_title("Router Entropy / Aux Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig


def plot_tokens_dropped(log: dict[str, list[Any]]):
    steps = _steps(log)
    dropped = np.asarray(log.get("tokens_dropped", []), dtype=float)
    if dropped.size == 0:
        return None
    fig, ax = _subplots(figsize=(7, 3))
    ax.plot(steps[: len(dropped)], dropped)
    ax.set_xlabel("Step")
    ax.set_ylabel("# Tokens")
    ax.set_title("Tokens Dropped (capacity overflow)")
    ax.grid(True, alpha=0.3)
    return fig


def heatmap_expert_by_condition(
    topk_snapshots: list[np.ndarray],  # a few [N,K] arrays
    cond_snapshots: list[np.ndarray],  # a few [N] arrays in [0,C)
    E: int,
    C: int,
    title: str = "Expert × Condition usage",
):
    counts = np.zeros((E, C), dtype=np.int64)
    for topk, cond in zip(topk_snapshots, cond_snapshots):
        topk = np.asarray(topk).reshape(-1)  # use primary expert only
        cond = np.asarray(cond).reshape(-1)
        m = min(len(topk), len(cond))
        if m <= 0:
            continue
        for e, c in zip(topk[:m], cond[:m]):
            if 0 <= e < E and 0 <= c < C:
                counts[e, c] += 1
    fig, ax = _subplots(figsize=(10, 4))
    im = ax.imshow(counts, aspect="auto", origin="lower")
    ax.set_ylabel("Expert")
    ax.set_xlabel("Condition bin")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.9)
    return fig, counts


def reliability_diagram(
    conf: np.ndarray,
    correctness: np.ndarray,
    bins: int = 10,
    title: str = "Router Reliability",
):
    conf = np.asarray(conf).astype(float)
    correctness = np.asarray(correctness).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out_conf, out_acc = [], []
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1])
        if m.any():
            out_conf.append(conf[m].mean())
            out_acc.append(correctness[m].mean())
        else:
            out_conf.append(np.nan)
            out_acc.append(np.nan)
    fig, ax = _subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", alpha=0.5)
    ax.plot(out_conf, out_acc, marker="o")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Observed accuracy (proxy)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


def bar_ablation_delta(
    metric_full: float,
    metric_without_expert: Sequence[float],
    title="Per-Expert Importance (Ablation)",
):
    metric_without_expert = np.asarray(metric_without_expert, dtype=float)
    delta = metric_without_expert - metric_full
    fig, ax = _subplots(figsize=(7, 3))
    ax.bar(np.arange(len(delta)), delta)
    ax.axhline(0, lw=1, color="k")
    ax.set_xlabel("Expert")
    ax.set_ylabel("Δ Metric (↑ worse)")
    ax.set_title(title)
    return fig


def plot_horizon_wise_error(
    err_moe: Sequence[float], err_dense: Sequence[float], title="Horizon-wise Error"
):
    err_moe = np.asarray(err_moe, dtype=float)
    err_dense = np.asarray(err_dense, dtype=float)
    H = np.arange(len(err_moe))
    fig, ax = _subplots(figsize=(8, 3))
    ax.plot(H, err_moe, label="MoE")
    ax.plot(H, err_dense, label="Dense")
    ax.set_xlabel("Horizon τ")
    ax.set_ylabel("Error")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return fig


def pareto_accuracy_latency(
    points: list[dict[str, float]], title="Accuracy–Latency Pareto"
):
    fig, ax = _subplots(figsize=(5.5, 4.2))
    for p in points:
        size = 20 + 2 * float(p.get("size_m", 10))
        ax.scatter(p["latency_ms"], p["metric"], s=size)
        ax.annotate(
            p["name"],
            (p["latency_ms"], p["metric"]),
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("Latency (ms) ↓")
    ax.set_ylabel("Validation Error ↓")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return fig


def plot_attn_entropy_by_expert(
    attn_entropy_per_token: np.ndarray,
    primary_expert_per_token: np.ndarray,
    E: int,
    title="Attention Entropy by Expert",
):
    attn_entropy_per_token = np.asarray(attn_entropy_per_token, dtype=float)
    primary_expert_per_token = np.asarray(primary_expert_per_token, dtype=int)
    vals = [attn_entropy_per_token[primary_expert_per_token == e] for e in range(E)]
    means = [float(v.mean()) if v.size > 0 else np.nan for v in vals]
    fig, ax = _subplots(figsize=(8, 3))
    ax.bar(np.arange(E), means)
    ax.set_xlabel("Expert")
    ax.set_ylabel("Mean attention entropy")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.2)
    return fig
