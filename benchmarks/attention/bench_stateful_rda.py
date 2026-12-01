#!/usr/bin/env python3
"""Compare complete RDA modules with cumulative vs chunked recurrent state.

Run with PYTHONPATH=src from the repository root. Measures projections, feature
maps, attention, and output projection. Training includes gradient clearing,
loss and backward, excluding optimizer updates and transfers. No FLA required.
"""

import argparse
import json
import statistics
from types import MethodType

import torch
from torch.utils.benchmark import Timer

from foreblocks.nn.attention.algorithms.linear.rda import RDABackend


def legacy_incremental(self, q, k, v, state):
    dtype = torch.promote_types(q.dtype, torch.float32)
    qa, ka, va = [x.to(dtype) for x in (q, k, v)]
    z = ka.cumsum(2)
    s = (ka.unsqueeze(-1) * va.unsqueeze(-2)).cumsum(2)
    if state.get("k_sum") is not None:
        z = z + state["k_sum"].unsqueeze(2)
        s = s + state["kv_sum"].unsqueeze(2)
    denominator = (qa * z).sum(-1, keepdim=True)
    numerator = torch.einsum("bhlf,bhlfd->bhld", qa, s)
    out = (numerator / (denominator + 1e-6)).to(v.dtype)
    state.update(k_sum=z[:, :, -1], kv_sum=s[:, :, -1])
    batch, _, length, _ = out.shape
    return (
        self.dropout(
            self.out_proj(out.transpose(1, 2).reshape(batch, length, self.d_model))
        ),
        None,
        state,
    )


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
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    torch.manual_seed(55)
    # Keep both matrix-product paths on the same FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    baseline = RDABackend(args.width, 4, 0).cuda()
    baseline._incremental = MethodType(legacy_incremental, baseline)
    candidate = RDABackend(args.width, 4, 0).cuda()
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float32",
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
            "k_sum": torch.ones(4, 4, args.width // 4, device="cuda") * 8,
            "kv_sum": torch.randn(
                4, 4, args.width // 4, args.width // 4, device="cuda"
            ),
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
                for name, model in [("cumulative", baseline), ("chunked", candidate)]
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
                        "speedup": measurements["cumulative"]["median_ms"]
                        / measurements["chunked"]["median_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
