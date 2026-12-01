#!/usr/bin/env python3
"""Compare complete DeltaNet/GLA modules before and after chunk optimizations.

Run with PYTHONPATH=src from the repository root. Measures projections, optional convolutions/gates, attention, and output projection. Training includes gradient clearing,
loss and backward, excluding optimizer updates and transfers. No FLA required.
"""

import argparse
import json
import statistics
from types import MethodType

import torch
from delta_reference import legacy_chunk_forward as legacy_delta_chunks
from gla_reference import legacy_chunk_forward as legacy_gla_chunks
from torch.utils.benchmark import Timer

import foreblocks.nn.attention.algorithms.linear.deltanet as delta_impl
import foreblocks.nn.attention.algorithms.linear.gla as gla_impl
from foreblocks.nn.attention.algorithms.linear.deltanet import DeltaNetBackend
from foreblocks.nn.attention.algorithms.linear.gla import GLABackend


def step(model, x, initial, training):
    if training:
        model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        out, _, state = model(x, x, x, is_causal=True, layer_state=dict(initial))
        if training:
            out.float().square().mean().backward()
    return out, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["deltanet", "gla"], default="deltanet")
    parser.add_argument("--lengths", nargs="+", type=int, default=[65, 256, 1024])
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    torch.manual_seed(55)
    # Keep both matrix-product paths on the same FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.backend == "deltanet":
        delta_impl.can_use_fla_delta_rule = lambda *args: False
        delta_impl.can_use_fla_recurrent_delta_rule = lambda *args: False
        constructor, legacy, state_key = (
            DeltaNetBackend,
            legacy_delta_chunks,
            "deltanet_S",
        )
    else:
        gla_impl.can_use_fla_gla = lambda *args: False
        constructor, legacy, state_key = GLABackend, legacy_gla_chunks, "gla_S"
    baseline = constructor(args.width, 4, 0).cuda()
    baseline._chunk_forward = MethodType(legacy, baseline)
    candidate = constructor(args.width, 4, 0).cuda()
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float32",
                "backend": args.backend,
                "fla": False,
                "chunk_size": 64,
                "tf32": False,
                "batch": 4,
                "heads": 4,
                "width": args.width,
                "warmup": 3,
                "rounds": args.rounds,
                "min_run_time": 0.2,
            }
        )
    )
    for length in args.lengths:
        x = torch.randn(4, length, args.width, device="cuda")
        initial = {
            state_key: torch.randn(
                4, 4, args.width // 4, args.width // 4, device="cuda"
            )
            * 0.1
        }
        for training in [False, True]:
            baseline.train(training)
            candidate.train(training)
            expected, ref_state = step(baseline, x, initial, training)
            actual, state = step(candidate, x, initial, training)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            for key in initial:
                torch.testing.assert_close(
                    state[key], ref_state[key], atol=3e-4, rtol=2e-5
                )
            if training:
                for (name, a), (_, b) in zip(
                    candidate.named_parameters(), baseline.named_parameters()
                ):
                    assert (
                        a.grad is not None
                        and a.grad.isfinite().all()
                        and a.grad.abs().sum() > 0
                    ), name
                    torch.testing.assert_close(
                        a.grad, b.grad, atol=2e-6, rtol=2e-4, msg=name
                    )
            del actual, expected, state, ref_state
            fns = {
                name: lambda m=model: step(m, x, initial, training)
                for name, model in [("baseline", baseline), ("optimized", candidate)]
            }
            for fn in fns.values():
                for _ in range(3):
                    fn()
            samples = {name: [] for name in fns}
            for i in range(args.rounds):
                for name in list(fns)[:: 1 if i % 2 == 0 else -1]:
                    samples[name].append(
                        Timer(stmt="fn()", globals={"fn": fns[name]})
                        .blocked_autorange(min_run_time=0.2)
                        .median
                        * 1000
                    )
            measurements = {}
            for name, fn in fns.items():
                baseline.zero_grad(set_to_none=True)
                candidate.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result = fn()
                torch.cuda.synchronize()
                measurements[name] = {
                    "latency_ms": samples[name],
                    "median_ms": statistics.median(samples[name]),
                    "peak_extra_mib": (torch.cuda.max_memory_allocated() - allocated)
                    / 2**20,
                }
                del result
            print(
                json.dumps(
                    {
                        "length": length,
                        "mode": "forward_backward" if training else "inference",
                        "measurements": measurements,
                        "speedup": measurements["baseline"]["median_ms"]
                        / measurements["optimized"]["median_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
