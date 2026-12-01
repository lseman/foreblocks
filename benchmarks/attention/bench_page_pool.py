"""Benchmark dense and latent paged-cache allocation, append and gather on CUDA.

Use --baseline-file with paged.py from an earlier checkout to compare revisions.
"""

import argparse
import importlib.util
import json
import sys

import torch
from torch.utils.benchmark import Timer

from foreblocks.kernels.attention.paged_decode import triton_paged_decode
from foreblocks.nn.attention.cache.paged import PagedKVCache


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-file")
    parser.add_argument(
        "--baseline-kernel", help="paged_decode.py matching --baseline-file"
    )
    parser.add_argument("--baseline-revision", help="revision of the baseline files")
    args = parser.parse_args()
    implementations = {"current": (PagedKVCache, triton_paged_decode)}
    if args.baseline_file:
        cls = load_module("page_baseline", args.baseline_file).PagedKVCache
        kernel = (
            load_module("kernel_baseline", args.baseline_kernel).triton_paged_decode
            if args.baseline_kernel
            else None
        )
        implementations["baseline"] = (cls, kernel)

    torch.manual_seed(191)
    batch, heads, dim, length, block_size, blocks = 8, 2, 64, 512, 16, 256
    x = torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.float16)
    latent = x[:, 0].contiguous()
    layer = torch.nn.Linear(dim, heads * dim, device="cuda", dtype=x.dtype)
    q = torch.randn(batch, 8, 1, dim, dtype=x.dtype, device=x.device)
    offsets = torch.full((batch,), length - 1, device=x.device, dtype=torch.int32)
    results = []
    with torch.inference_mode():
        for mode in ("dense", "latent"):
            for name, (cls, kernel) in implementations.items():
                cache = cls(
                    batch,
                    heads,
                    dim,
                    dim if mode == "latent" else None,
                    block_size=block_size,
                    max_blocks=blocks,
                    device="cuda",
                    dtype=x.dtype,
                )

                def write():
                    cache.reset_all()
                    if mode == "dense":
                        cache.append(x, x)
                    else:
                        cache.append_latent(latent)

                def read():
                    if mode == "dense":
                        return cache.gather_kv_batched()
                    return cache.upproject_latent_stream(layer, layer)

                write()
                expected = (
                    x
                    if mode == "dense"
                    else layer(latent).view(batch, length, heads, dim).transpose(1, 2)
                )
                for tensor in read():
                    torch.testing.assert_close(tensor, expected)
                storage = sum(
                    t.untyped_storage().nbytes()
                    for t in (
                        cache.storage_k,
                        cache.storage_v,
                        cache.storage_beta,
                        cache.storage_latent,
                        cache.storage_pos,
                    )
                    if t is not None
                )
                times = {}
                operations = {"reset_append": write, "read": read}
                if mode == "dense" and kernel is not None:

                    def decode():
                        return kernel(q, cache, 4, dim**-0.5, q_start_pos=offsets)

                    ref = torch.nn.functional.scaled_dot_product_attention(
                        q.float(), x.float(), x.float(), enable_gqa=True
                    )
                    torch.testing.assert_close(
                        decode().float(), ref, atol=0.001, rtol=0.005
                    )
                    operations["decode"] = decode
                for op, fn in operations.items():
                    times[op + "_ms"] = (
                        Timer(stmt="fn()", globals={"fn": fn})
                        .blocked_autorange(min_run_time=0.4)
                        .median
                        * 1000
                    )
                results.append(
                    {
                        "implementation": name,
                        "mode": mode,
                        "page_pool_mib": storage / 2**20,
                        **times,
                    }
                )
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "baseline_revision": args.baseline_revision,
                "query_heads": q.size(1),
                "gpu": torch.cuda.get_device_name(),
                "batch": batch,
                "heads": heads,
                "dim": dim,
                "length": length,
                "block_size": block_size,
                "blocks": blocks,
                "dtype": "float16",
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
