"""CUDA latency and peak allocation of complete linear attention modules."""

import argparse
import statistics

import torch

from foreblocks.nn.attention.algorithms.linear import ModernLinearAttention


def measure(model, x, training, iterations):
    model.train(training)

    def run():
        with torch.set_grad_enabled(training):
            y = model(x, x, x, is_causal=True)[0]
            if training:
                y.square().mean().backward()
        return y

    for _ in range(5):
        model.zero_grad(set_to_none=True)
        x.grad = None
        y = run()
    assert y.isfinite().all()
    if training:
        assert x.grad.isfinite().all()
    del y
    model.zero_grad(set_to_none=True)
    x.grad = None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for _ in range(iterations):
        model.zero_grad(set_to_none=True)
        x.grad = None
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples), (
        torch.cuda.max_memory_allocated() - base
    ) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=[
            "rda",
            "gla",
            "deltanet",
            "gated_delta",
            "gated_deltanet2",
            "pgdn",
            "kimi",
        ],
    )
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024])
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument(
        "--no-delta-scan",
        action="store_true",
        help="Disable the native Triton recurrence in Kimi and PGDN",
    )
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__)
    print("backend tokens mode median_ms peak_extra_MiB")
    for name in args.backends:
        for length in args.lengths:
            torch.manual_seed(42)
            model = ModernLinearAttention(
                256,
                4,
                backend=name,
                dropout=0,
                chunk_size=64,
                use_triton=not args.no_delta_scan,
            ).cuda()
            x = torch.randn(4, length, 256, device="cuda", requires_grad=True)
            for training in (False, True):
                ms, mib = measure(model, x, training, args.iters)
                print(
                    name,
                    length,
                    "train" if training else "infer",
                    round(ms, 3),
                    round(mib, 2),
                    flush=True,
                )


if __name__ == "__main__":
    main()
