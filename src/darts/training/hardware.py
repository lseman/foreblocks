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

    @staticmethod
    def _layout(modules):
        storage_groups = {}
        layout = []
        for root in modules:
            tensors = []
            for name, tensor in (*root.named_parameters(), *root.named_buffers()):
                storage = tensor.untyped_storage()
                # Canonical indices preserve sharing across equivalent model instances.
                group = storage_groups.setdefault(
                    (tensor.device, storage.data_ptr()), len(storage_groups)
                )
                tensors.append((
                    name, tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device,
                    tensor.storage_offset(), storage.nbytes(), group,
                ))
            layout.append((repr(root), tuple(tensors)))
        return tuple(layout)

    def for_edge(self, edge: nn.Module) -> torch.Tensor:
        parameter = next(edge.parameters())
        device, dtype = parameter.device, parameter.dtype
        autocast_dtype = (
            torch.get_autocast_dtype(device.type)
            if torch.is_autocast_enabled(device.type)
            else None
        )
        shape = (self.batch_size, edge.seq_length, edge.input_dim)
        rows = []
        for name, op in zip(edge.available_ops, edge.ops):
            modules = (op, edge.output_proj)
            layout = self._layout(modules)
            key = (str(device), dtype, shape, edge.latent_dim, name, type(op), layout, autocast_dtype)
            if key not in self.entries:
                x = torch.zeros(shape, device=device, dtype=dtype)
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
                "autocast_dtype": str(autocast_dtype) if autocast_dtype is not None else None,
                "input_shape": list(shape),
                "latent_dim": latent_dim,
                "operation": name,
                "module": module.__name__,
                "latency_ms": cost.latency_ms,
                "memory_bytes": cost.memory_bytes,
            }
            for (device, dtype, shape, latent_dim, name, module, _layout, autocast_dtype), cost in self.entries.items()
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
        tensors = [*op.parameters(), *op.buffers()]
        if uses_projection:
            tensors.extend(edge.output_proj.parameters())
            tensors.extend(edge.output_proj.buffers())
        storages = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            storages[tensor.device, storage.data_ptr()] = storage.nbytes()
        resident = sum(storages.values())
        if device.type != "cuda":
            storage = output.untyped_storage()
            alias = (output.device, storage.data_ptr()) in storages or (
                storage.data_ptr() == x.untyped_storage().data_ptr() and output.device == x.device
            )
            temporary = 0 if alias else storage.nbytes()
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
