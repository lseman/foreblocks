#!/usr/bin/env python3
"""Compare full transformer execution before/after dense SwiGLU optimization.

Run from the repository root with PYTHONPATH=src. Baseline restores the previous
single-expert grouped FFN path; all other model settings and weights are identical.
Measures steady-state inference or forward/loss/backward with gradient clearing,
excluding optimizer updates, data transfer and compilation/autotuning warmup.
"""

from __future__ import annotations

import argparse
import json
import statistics
from contextlib import redirect_stdout
from io import StringIO

import torch
from torch.utils.benchmark import Timer

from foreblocks.nn.moe.feedforward import _StandardFeedForwardBlock
from foreblocks.nn.transformer import TransformerDecoder, TransformerEncoder


def build(width, layers, dtype, role):
    stack_type = TransformerEncoder if role == "encoder" else TransformerDecoder
    with redirect_stdout(StringIO()):
        model = (
            stack_type(
                input_size=8,
                output_size=width,
                d_model=width,
                n_heads=4,
                n_kv_heads=2,
                num_layers=layers,
                ff_dim=width * 2,
                dropout=0,
                patching="none",
            )
            .cuda()
            .to(dtype)
        )
    with redirect_stdout(StringIO()):
        baseline = stack_type(model.config).cuda().to(dtype)
    baseline.load_state_dict(model.state_dict(), strict=True)
    for module in baseline.modules():
        if isinstance(module, _StandardFeedForwardBlock):
            module._forward_swiglu_triton = module._forward_swiglu_grouped
    return baseline, model


def step(model, x, target, training, memory=None):
    if training:
        model.zero_grad(set_to_none=True)
        output = (model(x) if memory is None else model(x, memory)).last_hidden_state
        # Explicit FP16 models need loss scaling to keep small Q/K gradients
        # representable. Apply the same fixed scale to both implementations.
        ((output.float() - target).square().mean() * 1024.0).backward()
    else:
        with torch.inference_mode():
            output = (
                model(x) if memory is None else model(x, memory)
            ).last_hidden_state
    return output


def check(baseline, candidate, x, target, training, memory=None):
    expected = step(baseline, x, target, training, memory)
    actual = step(candidate, x, target, training, memory)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)
    if training:
        for (name, a), (_, b) in zip(
            candidate.named_parameters(), baseline.named_parameters()
        ):
            if any(
                part in name
                for part in (
                    "q_proj.weight",
                    "k_up_proj.weight",
                    "v_up_proj.weight",
                    "feed_forward.block.w1.weight",
                )
            ):
                assert a.grad is not None and b.grad is not None, name
                assert a.grad.isfinite().all() and b.grad.isfinite().all(), name
                assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0, name
            if a.grad is None or b.grad is None:
                assert a.grad is None and b.grad is None, name
            else:
                torch.testing.assert_close(
                    a.grad.float() / 1024.0,
                    b.grad.float() / 1024.0,
                    atol=2e-5,
                    rtol=0.03,
                    msg=name,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["128:128", "256:512", "512:1024"],
        help="width:length pairs",
    )
    parser.add_argument("--model", choices=["encoder", "decoder"], default="encoder")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--min-run-time", type=float, default=0.3)
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16", "float32"], default="float16"
    )
    parser.add_argument(
        "--profile", action="store_true", help="print candidate GPU operator profile"
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    if args.rounds < 2:
        parser.error("--rounds must be at least 2")
    dtype = getattr(torch, args.dtype)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": args.dtype,
                "model": args.model,
                "batch": 4,
                "layers": args.layers,
                "warmup_steps": 5,
                "loss_scale": 1024.0,
                "rounds": args.rounds,
                "min_run_time": args.min_run_time,
            }
        )
    )
    for size in args.sizes:
        width, length = map(int, size.split(":"))
        torch.manual_seed(17)
        baseline, candidate = build(width, args.layers, dtype, args.model)
        x = torch.randn(4, length, 8, device="cuda", dtype=dtype)
        target = torch.randn(4, length, width, device="cuda")
        memory = (
            torch.randn(4, length, width, device="cuda", dtype=dtype)
            if args.model == "decoder"
            else None
        )
        for training in [False, True]:
            baseline.train(training)
            candidate.train(training)
            check(baseline, candidate, x, target, training, memory)
            functions = {
                name: (lambda m=model: step(m, x, target, training, memory))
                for name, model in [("grouped", baseline), ("dense", candidate)]
            }
            for fn in functions.values():
                for _ in range(5):
                    fn()
            torch.cuda.synchronize()
            samples = {name: [] for name in functions}
            for i in range(args.rounds):
                for name in list(functions)[:: 1 if i % 2 == 0 else -1]:
                    result = Timer(
                        stmt="fn()", globals={"fn": functions[name]}
                    ).blocked_autorange(min_run_time=args.min_run_time)
                    samples[name].append(result.median * 1000)
            results = {}
            for name, fn in functions.items():
                baseline.zero_grad(set_to_none=True)
                candidate.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                output = fn()
                torch.cuda.synchronize()
                results[name] = {
                    "latency_ms": samples[name],
                    "median_ms": statistics.median(samples[name]),
                    "peak_extra_mib": (torch.cuda.max_memory_allocated() - allocated)
                    / 2**20,
                }
                del output
            print(
                json.dumps(
                    {
                        "width": width,
                        "length": length,
                        "mode": "forward_backward" if training else "inference",
                        "measurements": results,
                        "speedup": results["grouped"]["median_ms"]
                        / results["dense"]["median_ms"],
                    }
                ),
                flush=True,
            )
            if args.profile:
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as profile:
                    functions["dense"]()
                print(
                    profile.key_averages().table(
                        sort_by="self_cuda_time_total", row_limit=15
                    )
                )


if __name__ == "__main__":
    main()
