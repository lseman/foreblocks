"""Standalone binning strategies for numerical features.

Each function accepts an array of values and returns bin edges or a
transformer suitable for sklearn-compatible ``transform`` calls.
"""

from __future__ import annotations

from heapq import heappop, heappush

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import KBinsDiscretizer

from .stats_safe import safe_skew


def _finite(x: np.ndarray) -> np.ndarray:
    """Return finite elements of x."""
    return x[np.isfinite(x)]


def _clean_edges(edges: np.ndarray) -> np.ndarray:
    """Normalize edges array: finite, sorted, unique, padded."""
    e = np.asarray(edges, dtype=float)
    e = e[np.isfinite(e)]
    if e.size < 2:
        return np.array([0.0, 1.0], dtype=float)
    e = np.unique(np.sort(e))
    if e.size < 2:
        return np.array([e[0], e[0] + 1.0], dtype=float)
    e[0] -= 1e-12
    e[-1] += 1e-12
    return e


def _digitize_edges(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin x by edges, returning 0-based bin indices."""
    b = np.digitize(x, edges) - 1
    return np.clip(b, 0, len(edges) - 2)


def _enforce_min_support_edges(
    x: np.ndarray, edges: np.ndarray, min_count: int
) -> np.ndarray:
    """Merge weak bins by removing internal edges until support constraints are met."""
    edges = _clean_edges(edges)
    x_f = _finite(x)
    if x_f.size == 0 or len(edges) <= 2:
        return edges

    while len(edges) > 2:
        b = _digitize_edges(x_f, edges)
        counts = np.bincount(b, minlength=len(edges) - 1)
        weak = np.where(counts < min_count)[0]
        if weak.size == 0:
            break
        i = int(weak[0])
        if i == 0:
            drop_edge_idx = 1
        elif i == len(counts) - 1:
            drop_edge_idx = len(edges) - 2
        else:
            left_c = counts[i - 1]
            right_c = counts[i + 1]
            drop_edge_idx = i if left_c <= right_c else i + 1
        edges = np.delete(edges, drop_edge_idx)

    return _clean_edges(edges)


# ── Strategy functions ───────────────────────────────────────────────


def fd_edges(x: np.ndarray, max_bins: int = 100) -> np.ndarray:
    """Freedman–Diaconis rule → equal-width edges."""
    x_f = _finite(x)
    n = x_f.size
    if n <= 1:
        return np.array([0.0, 1.0])
    iqr = float(np.subtract(*np.percentile(x_f, [75, 25])))
    if iqr <= 0:
        k = min(max_bins, max(1, int(np.sqrt(n))))
    else:
        h = 2 * iqr * (n ** (-1 / 3))
        if h <= 0:
            k = min(max_bins, max(1, int(np.sqrt(n))))
        else:
            k = int(np.ceil((x_f.max() - x_f.min()) / h))
    return np.linspace(x_f.min(), x_f.max(), min(k, max_bins) + 1)


def doane_edges(x: np.ndarray, max_bins: int = 100) -> np.ndarray:
    """Doane's rule (skew-adjusted Sturges) → equal-width edges."""
    x_f = _finite(x)
    n = x_f.size
    if n <= 1:
        return np.array([0.0, 1.0])
    g1 = float(safe_skew(x_f, bias=False)) if n >= 8 else 0.0
    sigma_g1 = np.sqrt((6 * (n - 2)) / ((n + 1) * (n + 3) + 1e-12))
    k = 1 + np.log2(n) + np.log2(1 + abs(g1) / (sigma_g1 + 1e-12))
    k = max(2, int(np.clip(int(round(k)), 1, max_bins)))
    return np.linspace(x_f.min(), x_f.max(), k + 1)


def shimazaki_edges(
    x: np.ndarray, max_bins: int = 128, kmin: int = 4, kmax: int = 128
) -> np.ndarray:
    """Shimazaki–Shinomoto optimal bin count → equal-width edges."""
    x_f = _finite(x)
    n = x_f.size
    if n <= 1:
        return np.array([0.0, 1.0])
    xmin, xmax = x_f.min(), x_f.max()
    if xmax - xmin < 1e-12:
        return np.array([0.0, 1.0])
    best_k, best_cost = 1, np.inf
    kmin = max(2, int(kmin))
    kmax = int(min(max_bins, max(kmin + 1, kmax)))
    for k in range(kmin, kmax + 1):
        counts, _ = np.histogram(x_f, bins=k)
        m = counts.mean()
        v = counts.var()
        h = (xmax - xmin) / k
        cost = (2 * m - v) / (h**2 + 1e-12)
        if cost < best_cost:
            best_cost = cost
            best_k = k
    k = max(2, int(np.clip(best_k, 1, max_bins)))
    return np.linspace(xmin, xmax, k + 1)


def kmeans_edges(x: np.ndarray, k: int = 10, random_state: int = 42) -> np.ndarray:
    """1D K-Means edges (handles multi-modality)."""
    x_f = _finite(x)
    if x_f.size == 0:
        return np.array([0.0, 1.0])
    k = max(2, min(k, x_f.size))
    km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    km.fit(x_f.reshape(-1, 1))
    centers = np.sort(km.cluster_centers_.flatten())
    inner = (centers[1:] + centers[:-1]) / 2
    left = x_f.min() - 1e-12
    right = x_f.max() + 1e-12
    return np.concatenate([[left], inner, [right]])


def quantile_transformer(
    x: np.ndarray, n_bins: int = 10, min_count: int = 10, subsample: int = 20000
) -> KBinsDiscretizer | None:
    """Quantile binned via KBinsDiscretizer with backoff on min support."""
    x_2d = _finite(x).reshape(-1, 1)
    x_f = _finite(x)
    if x_f.size < 20 or x_f.size < min_count * 2:
        return None

    k = int(np.clip(n_bins, 2, max(2, min(x_f.size, np.unique(x_f).size))))
    subsample_n = min(subsample, len(x_2d))
    if len(x_2d) > subsample_n:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(x_2d), subsample_n, replace=False)
        x_fit = x_2d[idx]
    else:
        x_fit = x_2d

    params = {
        "n_bins": k,
        "encode": "ordinal",
        "strategy": "quantile",
        "subsample": subsample_n,
    }
    try:
        disc = KBinsDiscretizer(**params, quantile_method="averaged_inverted_cdf")
    except TypeError:
        disc = KBinsDiscretizer(**params)

    disc.fit(x_fit)
    binned = disc.transform(x_fit).astype(int).ravel()
    actual_bins = len(np.unique(binned))
    counts = np.bincount(binned, minlength=max(actual_bins, 1))

    if actual_bins >= 2 and counts.min() >= min_count:
        return disc
    return None


def uniform_transformer(
    x: np.ndarray, n_bins: int = 10, min_count: int = 10, subsample: int = 20000
) -> KBinsDiscretizer | None:
    """Uniform (equal-width) binned via KBinsDiscretizer with backoff."""
    x_2d = _finite(x).reshape(-1, 1)
    x_f = _finite(x)
    if x_f.size < 20 or x_f.size < min_count * 2:
        return None

    k = int(np.clip(n_bins, 2, max(2, min(x_f.size, np.unique(x_f).size))))
    subsample_n = min(subsample, len(x_2d))
    if len(x_2d) > subsample_n:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(x_2d), subsample_n, replace=False)
        x_fit = x_2d[idx]
    else:
        x_fit = x_2d

    params = {
        "n_bins": k,
        "encode": "ordinal",
        "strategy": "uniform",
        "subsample": subsample_n,
    }
    try:
        disc = KBinsDiscretizer(**params, quantile_method="averaged_inverted_cdf")
    except TypeError:
        disc = KBinsDiscretizer(**params)

    disc.fit(x_fit)
    binned = disc.transform(x_fit).astype(int).ravel()
    actual_bins = len(np.unique(binned))
    counts = np.bincount(binned, minlength=max(actual_bins, 1))

    if actual_bins >= 2 and counts.min() >= min_count:
        return disc
    return None


def _paired_observations(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected equally sized feature and target vectors")
    valid = np.isfinite(x) & pd.notna(y)
    if np.issubdtype(y.dtype, np.number):
        valid &= np.isfinite(y)
    return x[valid], y[valid]


def _prefix_entropy(labels):
    """Entropy and class count of every prefix, without a dense rows-by-classes table."""
    # The j-th occurrence of a class adds j log(j) - (j-1) log(j-1).
    order = np.argsort(labels, kind="stable")
    positions = np.arange(len(labels))
    first = np.r_[True, np.diff(labels[order]) != 0]
    rank = np.empty_like(positions)
    rank[order] = positions - np.maximum.accumulate(np.where(first, positions, 0)) + 1
    size = positions + 1
    terms = size * np.log2(size)
    increments = np.diff(terms, prepend=0)
    entropy = (terms - np.cumsum(increments[rank - 1])) / size
    return entropy, np.cumsum(rank == 1)


def mdlp_edges(x: np.ndarray, y: np.ndarray, max_bins: int = 100) -> np.ndarray:
    """Fayyad-Irani supervised splits, prioritizing information gain under a bin budget."""
    if max_bins < 1:
        raise ValueError("max_bins must be positive")
    x, y = _paired_observations(x, y)
    if not len(x):
        return np.array([0.0, 1.0])
    order = np.argsort(x, kind="stable")
    x = x[order]
    labels = pd.factorize(y[order])[0]
    pending = []

    def propose(start, stop):
        n = stop - start
        if n < 2 or x[start] == x[stop - 1]:
            return
        target = labels[start:stop]
        left, lc = _prefix_entropy(target)
        parent, k = left[-1], int(lc[-1])
        if k < 2:
            return
        right, rc = _prefix_entropy(target[::-1])
        cuts = np.flatnonzero(x[start : stop - 1] < x[start + 1 : stop]) + 1
        li, ri = cuts - 1, n - cuts - 1
        gain = parent - (left[li] * cuts + right[ri] * (n - cuts)) / n
        best = int(gain.argmax())
        a, b = li[best], ri[best]
        # log2(3**k - 2), evaluated without overflowing for many labels.
        penalty = k * np.log2(3) + np.log2(1 - 2 * 3.0 ** (-k))
        delta = penalty - k * parent + lc[a] * left[a] + rc[b] * right[b]
        if gain[best] > (np.log2(n - 1) + delta) / n:
            heappush(pending, (-n * gain[best], start, stop, start + cuts[best]))

    propose(0, len(x))
    boundaries = []
    while pending and len(boundaries) < max_bins - 1:
        _, start, stop, cut = heappop(pending)
        midpoint = x[cut - 1] / 2 + x[cut] / 2
        boundaries.append(midpoint if midpoint > x[cut - 1] else x[cut])
        if len(boundaries) < max_bins - 1:
            propose(start, cut)
            propose(cut, stop)
    return np.array(
        [np.nextafter(x[0], -np.inf), *sorted(boundaries), np.nextafter(x[-1], np.inf)]
    )


def woe_edges_and_map(
    x: np.ndarray, y: np.ndarray, max_bins: int = 100, *, min_count: int = 1
) -> tuple[np.ndarray, dict[int, float], float]:
    """Compute event odds from the final bins after low-support merges."""
    x, y = _paired_observations(x, y)
    classes, encoded = np.unique(y, return_inverse=True)
    if len(classes) > 2:
        raise ValueError("Weight of evidence requires a binary target")
    edges = _enforce_min_support_edges(x, mdlp_edges(x, y, max_bins), min_count)
    size = len(edges) - 1
    if len(classes) < 2:
        return edges, dict.fromkeys(range(size), 0.0), 0.0
    bins = _digitize_edges(x, edges)
    woe, iv = _weight_of_evidence(bins, encoded, size)
    return edges, dict(enumerate(woe.tolist())), iv


def _weight_of_evidence(bins, encoded, size, eps=1e-6):
    """Compute smoothed class-conditional log ratios and information value."""
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("smoothing must be finite and positive")
    events = np.bincount(bins, weights=encoded, minlength=size)
    others = np.bincount(bins, minlength=size) - events
    pos = (events + eps) / (events.sum() + size * eps)
    neg = (others + eps) / (others.sum() + size * eps)
    woe = np.log(pos / neg)
    return woe, float((pos - neg) @ woe)
