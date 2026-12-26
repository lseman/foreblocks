#!/usr/bin/env python3
"""Compare legacy sequential Kimi updates with the native chunk solve.

Run with PYTHONPATH=src from the repository root. Measures projections, optional convolutions/gates, attention, and output projection. Training includes gradient clearing,
loss and backward, excluding optimizer updates and transfers. No FLA required.
"""

import argparse
import json
import statistics

import torch
from kimi_reference import legacy_kda_chunk_parallel, legacy_kda_seq_step
from torch.utils.benchmark import Timer

import foreblocks.nn.attention.algorithms.linear.kimi as kimi_impl
from foreblocks.nn.attention.algorithms.linear.kimi import _KDA_Fast

_COMBINED_STEP = kimi_impl._kda_seq_step
_COMBINED_CHUNK = kimi_impl._kda_chunk_parallel


def step(model, x, initial, training, optimized):
    kimi_impl._kda_seq_step = _COMBINED_STEP if optimized else legacy_kda_seq_step
    kimi_impl._kda_chunk_parallel = (
        _COMBINED_CHUNK if optimized else legacy_kda_chunk_parallel
    )
    if training:
        model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        out, state = model(x, state=initial)
        if training:
            out.float().square().mean().backward()
    return out, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 128, 256])
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    torch.manual_seed(55)
    # Keep both matrix-product paths on the same FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    kimi_impl.can_use_fla_kda = lambda *args, **kwargs: False
    baseline = _KDA_Fast(
        args.width, 4, dropout=0, chunk_size=64, use_triton=False
    ).cuda()
    candidate = _KDA_Fast(
        args.width, 4, dropout=0, chunk_size=64, use_triton=False
    ).cuda()
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float32",
                "backend": "kimi",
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
            expected, ref_state = step(baseline, x, initial, training, False)
            actual, state = step(candidate, x, initial, training, True)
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
                "two_updates": lambda: step(baseline, x, initial, training, False),
                "combined": lambda: step(candidate, x, initial, training, True),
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
                        "speedup": measurements["two_updates"]["median_ms"]
                        / measurements["combined"]["median_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
