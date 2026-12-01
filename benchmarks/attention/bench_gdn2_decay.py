#!/usr/bin/env python3
"""Compare complete GDN2 modules with inverse prefixes vs bounded decay ratios.

Run with PYTHONPATH=src from the repository root. Measures projections, optional convolutions/gates, attention, and output projection. Training includes gradient clearing,
loss and backward, excluding optimizer updates and transfers. No FLA required.
"""

import argparse
import json
import statistics
from types import MethodType

import torch
from gdn2_reference import legacy_gdn2_chunk
from torch.utils.benchmark import Timer

import foreblocks.nn.attention.algorithms.linear.gated_deltanet2 as gdn2_impl
from foreblocks.nn.attention.algorithms.linear.gated_deltanet2 import (
    GatedDeltaNet2Backend,
)


def step(model, x, initial, training):
    if training:
        model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        out, state = model.forward_standalone(x, state=initial)
        if training:
            out.float().square().mean().backward()
    return out, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 1024])
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--baseline", choices=["inverse_prefix", "recurrent"], default="inverse_prefix"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    torch.manual_seed(55)
    # Keep both matrix-product paths on the same FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    gdn2_impl.can_use_fla_gdn2_chunk = lambda *args, **kwargs: False
    gdn2_impl.can_use_fla_gdn2 = lambda *args, **kwargs: False
    baseline = GatedDeltaNet2Backend(args.width, 4, dropout=0, chunk_size=64).cuda()
    if args.baseline == "recurrent":
        baseline.chunk_size = 0
    else:
        baseline._chunk_parallel = MethodType(legacy_gdn2_chunk, baseline)
    candidate = GatedDeltaNet2Backend(args.width, 4, dropout=0, chunk_size=64).cuda()
    # Keep legacy inverse-prefix arithmetic finite for the speed comparison.
    # Strong-decay correctness is checked separately against the recurrence.
    with torch.no_grad():
        baseline.A_log.fill_(-2)
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float32",
                "backend": "gated_deltanet2",
                "baseline": args.baseline,
                "A_log": -2,
                "fla": False,
                "chunk_size": 64,
                "tf32": False,
                "batch": 2,
                "heads": 4,
                "width": args.width,
                "warmup": 3,
                "rounds": args.rounds,
                "min_run_time": 0.2,
            }
        )
    )
    for length in args.lengths:
        x = torch.randn(2, length, args.width, device="cuda")
        initial = (
            torch.randn(2, 4, args.width // 4, args.width // 4, device="cuda") * 0.1
        )
        for training in [False, True]:
            baseline.train(training)
            candidate.train(training)
            expected, ref_state = step(baseline, x, initial, training)
            actual, state = step(candidate, x, initial, training)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(state, ref_state, atol=2e-5, rtol=2e-5)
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
                args.baseline: lambda: step(baseline, x, initial, training),
                "bounded_ratios": lambda: step(candidate, x, initial, training),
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
                        "speedup": measurements[args.baseline]["median_ms"]
                        / measurements["bounded_ratios"]["median_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
