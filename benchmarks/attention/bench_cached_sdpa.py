#!/usr/bin/env python3
"""Measure cached attention kernels and broadcast-mask allocation on CUDA.

Run from the repository root with PYTHONPATH=src. Cached kernel timings start
with projected inputs. Module timings include projections and static cache updates.
"""

import argparse
import json

import torch
from torch.utils.benchmark import Timer

from foreblocks.nn.attention.cache.kv import StaticKVCache
from foreblocks.nn.attention.config import (
    AttentionCacheConfig,
    AttentionConfig,
    AttentionPositionConfig,
    AttentionShapeConfig,
    AttentionVariantConfig,
    PositionEncoding,
)
from foreblocks.nn.attention.multihead import MultiAttention
from foreblocks.nn.attention.preparation.masking import (
    build_attention_mask,
    to_additive_mask,
)


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    latency = (
        Timer(stmt="fn()", globals={"fn": fn})
        .blocked_autorange(min_run_time=0.3)
        .median
        * 1000
    )
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    del result
    return {"latency_ms": latency, "temporary_mib": peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 4096])
    parser.add_argument("--alibi", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    torch.manual_seed(17)
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": "float16",
                "alibi": args.alibi,
            }
        )
    )
    attention = (
        MultiAttention(
            AttentionConfig(
                shape=AttentionShapeConfig(
                    d_model=512, n_heads=8, n_kv_heads=2, dropout=0
                ),
                cache=AttentionCacheConfig(use_mla=False),
                position=AttentionPositionConfig(
                    encoding=PositionEncoding.ALIBI
                    if args.alibi
                    else PositionEncoding.ROPE
                ),
                variant=AttentionVariantConfig(backend="sdpa"),
            )
        )
        .cuda()
        .half()
        .eval()
    )
    with torch.inference_mode():
        for length in args.lengths:
            q = torch.randn(4, 1, 8, 64, device="cuda", dtype=torch.float16).transpose(
                1, 2
            )
            k, v = [
                torch.randn(
                    4, length, 2, 64, device="cuda", dtype=torch.float16
                ).transpose(1, 2)
                for _ in range(2)
            ]
            offsets = torch.tensor(
                [length - 1, length - 2, length - 3, length - 4], device="cuda"
            )

            def run():
                return attention._compute_attention(
                    q, k, v, None, None, True, False, q_start_pos=offsets
                )[0]

            attention.attn_implementation = "eager"
            expected = run()
            eager = measure(run)
            attention.attn_implementation = "sdpa"
            torch.testing.assert_close(run(), expected, atol=2e-3, rtol=2e-3)
            sdpa = measure(run)
            attention.attn_implementation = "auto"
            torch.testing.assert_close(run(), expected, atol=2e-3, rtol=2e-3)
            auto = measure(run)
            # Rewriting a fixed final position keeps all repetitions on the
            # same cache contents and includes projections, RoPE/ALiBi, cache
            # validation and writes, the causal attention and output projection.
            cache = StaticKVCache(4, 2, length, 64, device=q.device, dtype=q.dtype)
            cache.keys.copy_(k)
            cache.values.copy_(v)
            cache.lengths.copy_(offsets + 1)
            state = {"static_cache": cache, "cache_position": offsets[:, None]}
            token = torch.randn(4, 1, 512, device=q.device, dtype=q.dtype)

            def module_step():
                return attention(token, is_causal=True, layer_state=state)[0]

            attention.attn_implementation = "eager"
            reference = module_step()
            module_eager = measure(module_step)
            attention.attn_implementation = "auto"
            torch.testing.assert_close(module_step(), reference, atol=2e-3, rtol=2e-3)
            module_auto = measure(module_step)
            mask_query = torch.empty(
                4, 8, length, 64, device="cuda", dtype=torch.float16
            )
            padding = torch.zeros(4, length, device="cuda", dtype=torch.bool)
            blocked = build_attention_mask(
                query=mask_query, key_length=length, padding_mask=padding
            )

            def dense_mask():
                return torch.full_like(
                    blocked, float("-inf"), dtype=torch.float16
                ).masked_fill_(~blocked, 0)

            dense = measure(dense_mask)
            compact = measure(lambda: to_additive_mask(blocked, dtype=torch.float16))
            print(
                json.dumps(
                    {
                        "key_length": length,
                        "cached_eager": eager,
                        "cached_sdpa": sdpa,
                        "cached_auto": auto,
                        "module_static_eager": module_eager,
                        "module_static_auto": module_auto,
                        "padding_mask_dense": dense,
                        "padding_mask_compact": compact,
                    }
                )
            )


if __name__ == "__main__":
    main()
