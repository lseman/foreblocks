"""Measure whole-model inference and calibrate edge lookup estimates."""

from __future__ import annotations

import statistics
import time

import numpy as np
import torch

from darts.training.hardware import HardwareCostTable


def genotype_costs(mixed, genotype, tables):
    """Sum lookup costs for the exact selected operation on each cell edge."""
    result = {}
    for batch_size, table in tables.items():
        latency, memory = 0.0, 0.0
        for cell, choices in zip(mixed.cells, genotype.cells, strict=True):
            for op, choice in zip(cell.edges, choices.edges, strict=True):
                costs = table.for_edge(op).cpu().tolist()
                latency_ms, memory_mib = costs[op.available_ops.index(choice.operation)]
                latency += latency_ms
                memory += memory_mib * (1024 ** 2)
        result[batch_size] = {"lookup_ms": latency, "lookup_bytes": int(memory)}
    return result


@torch.inference_mode()
def measure_deployment(model, loader, batch_sizes, device):
    model.eval()
    dataset = loader.dataset
    if max(batch_sizes) > len(dataset):
        raise ValueError("deployment batch size exceeds available windows")
    results = {}
    for batch_size in batch_sizes:
        sample = torch.stack([dataset[index][0] for index in range(batch_size)]).to(device)
        for _ in range(5):
            model(sample)
        cuda = device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(15):
            start = time.perf_counter()
            output = model(sample)
            if cuda:
                torch.cuda.synchronize(device)
            durations.append((time.perf_counter() - start) * 1_000)
            del output
        peak_bytes = None
        if cuda:
            storage = {
                (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
                for tensor in (*model.parameters(), *model.buffers())
            }
            peak_bytes = (
                sum(size for _, size in storage)
                + sample.untyped_storage().nbytes()
                + torch.cuda.max_memory_allocated(device) - baseline
            )
        results[batch_size] = {
            "measured_latency_ms": statistics.median(durations),
            "measured_peak_bytes": peak_bytes,
        }
    return results


def fit_held_out_pool(rows, estimate_key, measured_key):
    """Cross-validate an affine lookup calibration over held-out pools."""
    predictions = []
    for held_out in sorted({row["pool"] for row in rows}):
        train = [row for row in rows if row["pool"] != held_out]
        test = [row for row in rows if row["pool"] == held_out]
        if len(train) < 2:
            continue
        x = np.array([row[estimate_key] for row in train])
        y = np.array([row[measured_key] for row in train])
        centered = x - x.mean()
        variance = float(centered @ centered)
        slope = max(0.0, float(centered @ (y - y.mean())) / variance) if variance else 0.0
        intercept = float(y.mean() - slope * x.mean())
        for row in test:
            predictions.append({
                "pool": held_out,
                "genotype_index": row["genotype_index"],
                "raw": row[estimate_key],
                "calibrated": max(0.0, intercept + slope * row[estimate_key]),
                "measured": row[measured_key],
            })
    return predictions


def pareto_indices(values):
    """Return indices that are not dominated when minimizing every objective."""
    return [
        index for index, row in enumerate(values)
        if not any(
            all(a <= b for a, b in zip(other, row, strict=True))
            and any(a < b for a, b in zip(other, row, strict=True))
            for other in values
        )
    ]


def summarize_calibration(references, batch_sizes):
    results = {}
    for batch_size in batch_sizes:
        rows = [
            {
                **fit["deployment"][batch_size],
                "pool": pool,
                "genotype_index": index,
                "validation_loss": fit["validation_loss"],
            }
            for pool, fits in references.items()
            for index, fit in enumerate(fits)
        ]
        latency = fit_held_out_pool(rows, "lookup_ms", "measured_latency_ms")
        peak = []
        frontier = []
        if all(row["measured_peak_bytes"] is not None for row in rows):
            peak = fit_held_out_pool(rows, "lookup_bytes", "measured_peak_bytes")
            points = [
                (row["validation_loss"], row["measured_latency_ms"], row["measured_peak_bytes"])
                for row in rows
            ]
            frontier = [rows[index] for index in pareto_indices(points)]
        results[batch_size] = {
            "latency_predictions": latency,
            "memory_predictions": peak,
            "validation_pareto_frontier": frontier,
        }
    return results


def make_tables(batch_sizes):
    return {size: HardwareCostTable(batch_size=size) for size in batch_sizes}
