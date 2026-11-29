"""Measured mixed-operation costs for the differentiable search objective."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class OperationCost:
    latency_ms: float
    memory_bytes: int


class HardwareCostTable:
    """Per-run lookup for inference on the search device and a fixed batch size.

    GPU memory is parameter/buffer storage plus peak temporary allocation
    above the resident model and input. The CPU fallback uses output storage
    in place of peak temporary allocation.
    """

    def __init__(self, batch_size: int = 1, repeats: int = 5):
        if batch_size < 1 or repeats < 1:
            raise ValueError("hardware profiling batch size and repeats must be positive")
        self.batch_size = batch_size
        self.repeats = repeats
        self.cuda_peak_memory_bytes = 0
        self.entries: dict[tuple, OperationCost] = {}

    def for_edge(self, edge: nn.Module) -> torch.Tensor:
        parameter = next(edge.parameters())
        device, dtype = parameter.device, parameter.dtype
        shape = (self.batch_size, edge.seq_length, edge.input_dim)
        rows = []
        for name, op in zip(edge.available_ops, edge.ops):
            key = (str(device), dtype, shape, edge.latent_dim, name, type(op))
            if key not in self.entries:
                x = torch.zeros(shape, device=device, dtype=dtype)
                modules = (op, edge.output_proj)
                modes = [(module, module.training) for root in modules for module in root.modules()]
                try:
                    for root in modules:
                        root.eval()
                    cuda_devices = [device] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=cuda_devices):
                        self.entries[key] = self._measure(edge, op, x)
                finally:
                    for module, mode in modes:
                        module.training = mode
            cost = self.entries[key]
            rows.append((cost.latency_ms, cost.memory_bytes / (1024 ** 2)))
        return torch.tensor(rows, device=device, dtype=torch.float32)

    def records(self) -> list[dict]:
        return [
            {
                "device": device,
                "dtype": str(dtype),
                "input_shape": list(shape),
                "latent_dim": latent_dim,
                "operation": name,
                "module": module.__name__,
                "latency_ms": cost.latency_ms,
                "memory_bytes": cost.memory_bytes,
            }
            for (device, dtype, shape, latent_dim, name, module), cost in self.entries.items()
        ]

    @torch.inference_mode()
    def _measure(self, edge, op, x):
        device = x.device

        def forward():
            return edge._ensure_output_dim(op(x))

        raw_output = op(x)
        uses_projection = raw_output.size(-1) != edge.latent_dim
        output = edge._ensure_output_dim(raw_output)
        del raw_output
        resident = sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*op.parameters(), *op.buffers())
        )
        if uses_projection:
            resident += sum(p.numel() * p.element_size() for p in edge.output_proj.parameters())
        temporary = 0 if output.data_ptr() == x.data_ptr() else (
            output.numel() * output.element_size()
        )
        del output

        times = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            self.cuda_peak_memory_bytes = max(
                self.cuda_peak_memory_bytes, torch.cuda.max_memory_allocated(device)
            )
            torch.cuda.reset_peak_memory_stats(device)
            with torch.cuda.device(device):
                events = [
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    for _ in range(self.repeats)
                ]
                for start, end in events:
                    start.record()
                    forward()
                    end.record()
                events[-1][1].synchronize()
                times = [start.elapsed_time(end) for start, end in events]
            peak = torch.cuda.max_memory_allocated(device)
            self.cuda_peak_memory_bytes = max(self.cuda_peak_memory_bytes, peak)
            temporary = peak - baseline
        else:
            for _ in range(self.repeats):
                start = time.perf_counter()
                forward()
                times.append((time.perf_counter() - start) * 1000)
        return OperationCost(statistics.median(times), int(resident + temporary))


@dataclass(frozen=True)
class HardwareObjective:
    """Weighted sum of expected latency (ms) and operation memory (MiB)."""

    costs: tuple[tuple[nn.Module, torch.Tensor], ...]
    latency_weight: float
    memory_weight: float

    def penalty(self, reference: torch.Tensor) -> torch.Tensor:
        penalty = reference.new_zeros((), dtype=torch.float32)
        for edge, costs in self.costs:
            probabilities = edge.get_alphas(detach=False).float()
            expected = (probabilities[:, None] * costs).sum(dim=0)
            penalty = penalty + self.latency_weight * expected[0] + self.memory_weight * expected[1]
        return penalty
