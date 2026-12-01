#!/usr/bin/env python3
"""Compare complete padded DeltaNet modules with row-wise vs batched convolution.

Run with PYTHONPATH=src from the repository root. Measures projections, optional convolutions/gates, attention, and output projection. Training includes gradient clearing,
loss and backward, excluding optimizer updates and transfers. No FLA required.
"""

import argparse
import json
import statistics

import torch
from short_conv_reference import legacy_streaming_causal_conv1d
from torch.utils.benchmark import Timer

import foreblocks.nn.attention.algorithms.linear.deltanet as delta_impl
from foreblocks.nn.attention.algorithms.linear.base import streaming_causal_conv1d
from foreblocks.nn.attention.algorithms.linear.deltanet import DeltaNetBackend


def step(model, x, mask, initial, training, conv_impl):
    delta_impl.streaming_causal_conv1d = conv_impl
    if training:
        model.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        out, _, state = model(
            x, x, x, is_causal=True, key_padding_mask=mask, layer_state=dict(initial)
        )
        if training:
            out.float().square().mean().backward()
    return out, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[4, 16, 32])
    parser.add_argument("--length", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("requires CUDA")
    torch.manual_seed(55)
    # Keep both matrix-product paths on the same FP32 precision policy.
    torch.backends.cuda.matmul.allow_tf32 = False
    delta_impl.can_use_fla_delta_rule = lambda *args: False
    delta_impl.can_use_fla_recurrent_delta_rule = lambda *args: False
    baseline = DeltaNetBackend(args.width, 4, 0).cuda()
    candidate = DeltaNetBackend(args.width, 4, 0).cuda()
    state_key = "deltanet_S"
    candidate.load_state_dict(baseline.state_dict(), strict=True)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float32",
                "backend": "deltanet",
                "length": args.length,
                "padding_probability": 0.3,
                "fla": False,
                "chunk_size": 64,
                "tf32": False,
                "batches": args.batches,
                "heads": 4,
                "width": args.width,
                "warmup": 3,
                "rounds": args.rounds,
                "min_run_time": 0.2,
            }
        )
    )
    length = args.length
    for batch in args.batches:
        x = torch.randn(batch, length, args.width, device="cuda")
        mask = torch.rand(batch, length, device="cuda") < 0.3
        mask[0] = True
        initial = {
            state_key: torch.randn(
                batch, 4, args.width // 4, args.width // 4, device="cuda"
            )
            * 0.1
        }
        for training in [False, True]:
            baseline.train(training)
            candidate.train(training)
            expected, ref_state = step(
                baseline, x, mask, initial, training, legacy_streaming_causal_conv1d
            )
            actual, state = step(
                candidate, x, mask, initial, training, streaming_causal_conv1d
            )
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            for key in initial:
                torch.testing.assert_close(
                    state[key], ref_state[key], atol=3e-4, rtol=2e-5
                )
            for key in ("q", "k", "v"):
                torch.testing.assert_close(
                    state["deltanet_conv"][key],
                    ref_state["deltanet_conv"][key],
                    atol=2e-5,
                    rtol=2e-5,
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
                "rowwise": lambda: step(
                    baseline, x, mask, initial, training, legacy_streaming_causal_conv1d
                ),
                "batched": lambda: step(
                    candidate, x, mask, initial, training, streaming_causal_conv1d
                ),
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
                        "batch": batch,
                        "mode": "forward_backward" if training else "inference",
                        "measurements": measurements,
                        "speedup": measurements["rowwise"]["median_ms"]
                        / measurements["batched"]["median_ms"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
