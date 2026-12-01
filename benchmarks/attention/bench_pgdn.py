"""Compare PGDN chunk/recurrent execution and GDN module cost.

Run with PYTHONPATH=src. This measures module latency, not forecasting quality.
PGDN chunk outputs, states, and gradients are checked against recurrence before
measurement. GDN shares the core weights but implements a different operator.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from copy import deepcopy

import torch

from foreblocks.nn.attention.algorithms.linear import ModernLinearAttention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if (
        min(
            args.length,
            args.batch_size,
            args.d_model,
            args.heads,
            args.chunk_size,
            args.iterations,
        )
        <= 0
    ):
        parser.error("shape, chunk-size and iterations must be positive")
    device = torch.device(args.device)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    module = (
        ModernLinearAttention(
            args.d_model,
            args.heads,
            backend="pgdn",
            dropout=0,
            chunk_size=args.chunk_size,
        )
        .to(device)
        .eval()
    )
    recurrent = deepcopy(module)
    recurrent.impl.chunk_size = 0
    gdn = (
        ModernLinearAttention(
            args.d_model,
            args.heads,
            backend="gated_delta",
            dropout=0,
            chunk_size=args.chunk_size,
        )
        .to(device)
        .eval()
    )
    gdn.impl.load_state_dict(module.impl.core.state_dict())
    x = torch.randn(args.batch_size, args.length, args.d_model, device=device)
    a, b = {}, {}
    y = module(x, x, x, layer_state=a)[0]
    z = recurrent(x, x, x, layer_state=b)[0]
    torch.testing.assert_close(y, z, atol=3e-5, rtol=3e-5)
    for first, second in zip(a["pgdn_state"], b["pgdn_state"]):
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-5)
    y.square().mean().backward()
    z.square().mean().backward()
    for first, second in zip(module.parameters(), recurrent.parameters()):
        torch.testing.assert_close(first.grad, second.grad, atol=3e-5, rtol=3e-5)
    del y, z, a, b

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    models = {"pgdn_chunk": module, "pgdn_recurrent": recurrent, "gdn_chunk": gdn}
    for model in models.values():
        model.zero_grad(set_to_none=True)
    results = {}
    for training in (False, True):

        def run(model):
            model.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                output = model(x, x, x, is_causal=True)[0]
                if training:
                    output.square().mean().backward()

        for model in models.values():
            for _ in range(3):
                run(model)
        samples = {name: [] for name in models}
        # Alternate order to reduce clock/temperature ordering effects.
        for index in range(args.iterations):
            order = list(models) if index % 2 == 0 else list(reversed(models))
            for name in order:
                sync()
                started = time.perf_counter()
                run(models[name])
                sync()
                samples[name].append(1000 * (time.perf_counter() - started))
        results["forward_backward" if training else "inference"] = {
            name: {"median_ms": statistics.median(values), "samples_ms": values}
            for name, values in samples.items()
        }
    print(
        json.dumps(
            {
                "config": vars(args),
                "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
                "validation": "PGDN chunk/recurrent outputs, final states and parameter gradients matched",
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
