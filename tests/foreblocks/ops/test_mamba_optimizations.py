#!/usr/bin/env python3
"""
Comprehensive Mamba2 optimization tests + benchmarks.

Run:
    python tests/foreblocks/ops/test_mamba_optimizations.py                 # quick tests
    python tests/foreblocks/ops/test_mamba_optimizations.py --benchmark     # full benchmark
    python tests/foreblocks/ops/test_mamba_optimizations.py --correctness   # accuracy checks only
    python tests/foreblocks/ops/test_mamba_optimizations.py --profile       # profile forward + backward
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

GPU = "cuda"
if not torch.cuda.is_available():
    print("WARNING: No GPU found. Tests will run on CPU (slow).")
    GPU = "cpu"


# ── Helpers ──────────────────────────────────────────────────────


def _sync():
    if GPU == "cuda":
        torch.cuda.synchronize()


def _measure(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def _max_abs_err(a, b):
    return (a - b).abs().max().item()


def _make_ssd_tensors(B, T, H, P, N, device=GPU):
    u = torch.randn(B, T, H, P, device=device)
    dt = torch.abs(torch.randn(B, T, H, device=device)) * 0.1 + 1e-4
    A = -torch.exp(torch.randn(H, device=device) * 0.3)
    Bp = torch.randn(B, T, H, N, device=device)
    Cp = torch.randn(B, T, H, N, device=device)
    D = torch.randn(H, P, device=device)
    return u, dt, A, Bp, Cp, D


# ── Correctness Tests ───────────────────────────────────────────


def _check_ssd_forward_correctness():
    """SSD forward: Triton vs torch vs sequential reference."""
    from foreblocks.ops.mamba.ssd import (
        CHUNKED_SSD_TRITON_AVAILABLE,
        _chunked_ssd_forward_torch,
        chunked_ssd_forward,
        chunked_ssd_forward_reference,
        chunked_ssd_forward_triton,
        chunked_ssd_forward_triton_parallel,
        chunked_ssd_forward_triton_tiled,
    )

    torch.manual_seed(42)
    B, T, H, P, N = 2, 256, 8, 16, 8
    u, dt, A, Bp, Cp, D = _make_ssd_tensors(B, T, H, P, N)

    y_ref = chunked_ssd_forward_reference(
        u.clone(),
        dt.clone(),
        A.clone(),
        Bp.clone(),
        Cp.clone(),
        D.clone(),
        chunk_size=64,
    )

    y_torch = _chunked_ssd_forward_torch(
        u.clone(),
        dt.clone(),
        A.clone(),
        Bp.clone(),
        Cp.clone(),
        D.clone(),
        chunk_size=64,
    )

    y_chunk = chunked_ssd_forward(
        u.clone(),
        dt.clone(),
        A.clone(),
        Bp.clone(),
        Cp.clone(),
        D.clone(),
        chunk_size=64,
        use_triton=False,
    )

    y_triton = chunked_ssd_forward(
        u.clone(),
        dt.clone(),
        A.clone(),
        Bp.clone(),
        Cp.clone(),
        D.clone(),
        chunk_size=64,
        use_triton=True,
    )

    outputs = {"torch": y_torch, "chunked": y_chunk, "triton_dispatch": y_triton}
    if u.is_cuda and CHUNKED_SSD_TRITON_AVAILABLE:
        for name, kernel in (
            ("triton_direct", chunked_ssd_forward_triton),
            ("triton_parallel", chunked_ssd_forward_triton_parallel),
            ("triton_tiled", chunked_ssd_forward_triton_tiled),
        ):
            outputs[name] = kernel(u, dt, A, Bp, Cp, D, chunk_size=64)
    else:
        print("  Direct Triton SSD kernels require CUDA and Triton.")

    for name, output in outputs.items():
        torch.testing.assert_close(output, y_ref, rtol=1e-4, atol=1e-5,
                                   msg=lambda message: f"{name}: {message}")
        print(f"    {name} vs reference: {_max_abs_err(output, y_ref):.2e}")

    # Check gradients
    grad = torch.randn_like(y_triton)
    u2 = u.detach().requires_grad_(True)
    dt2 = dt.detach().requires_grad_(True)
    A2 = A.detach().requires_grad_(True)
    Bp2 = Bp.detach().requires_grad_(True)
    Cp2 = Cp.detach().requires_grad_(True)
    D2 = D.detach().requires_grad_(True)
    y_triton_bwd = chunked_ssd_forward(
        u2,
        dt2,
        A2,
        Bp2,
        Cp2,
        D2,
        chunk_size=64,
        use_triton=True,
    )
    u3 = u.detach().requires_grad_(True)
    dt3 = dt.detach().requires_grad_(True)
    A3 = A.detach().requires_grad_(True)
    Bp3 = Bp.detach().requires_grad_(True)
    Cp3 = Cp.detach().requires_grad_(True)
    D3 = D.detach().requires_grad_(True)
    y_torch_bwd = chunked_ssd_forward_reference(
        u3, dt3, A3, Bp3, Cp3, D3, chunk_size=64
    )

    y_triton_bwd.backward(grad)
    y_torch_bwd.backward(grad)

    print("  SSD backward gradients (Triton vs sequential reference):")
    grad_errs = {}
    for name, actual, reference in (
        ("u", u2, u3), ("dt", dt2, dt3), ("A", A2, A3),
        ("B", Bp2, Bp3), ("C", Cp2, Cp3), ("D", D2, D3),
    ):
        torch.testing.assert_close(actual.grad, reference.grad, rtol=1e-4, atol=1e-4)
        grad_errs[name] = _max_abs_err(actual.grad, reference.grad)
        print(f"    d{name}: {grad_errs[name]:.2e}")

    return {
        "ssd_fwd_err_triton": _max_abs_err(y_triton, y_ref),
        "ssd_bwd_grad_max": max(grad_errs.values()),
    }


def test_ssd_forward_correctness():
    _check_ssd_forward_correctness()


def _check_fused_dt_ssd():
    """Compare fused timestep projection followed by SSD with the sequential reference."""
    from foreblocks.kernels.mamba.fused_dt import fused_dt_fallback, fused_dt_triton
    from foreblocks.ops.mamba.ssd import chunked_ssd_forward, chunked_ssd_forward_reference

    torch.manual_seed(42)
    u, _, a, b, c, d = _make_ssd_tensors(2, 65, 8, 16, 8)
    hidden = torch.randn(2, 65, 16, device=GPU)
    weight = torch.randn(8, 16, device=GPU)
    bias = torch.randn(8, device=GPU)
    dt = fused_dt_triton(hidden, weight, bias)
    expected_dt = fused_dt_fallback(hidden, weight, bias)
    actual = chunked_ssd_forward(u, dt, a, b, c, d, chunk_size=64, use_triton=GPU == "cuda")
    expected = chunked_ssd_forward_reference(u, expected_dt, a, b, c, d, chunk_size=64)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    return {"fused_dt_ssd_err": _max_abs_err(actual, expected)}


def test_fused_dt_ssd_correctness():
    _check_fused_dt_ssd()


def _check_dt_prep():
    """dt_prep: Triton vs fallback."""
    from foreblocks.kernels.mamba.gating import dt_prep_fallback, dt_prep_triton

    torch.manual_seed(42)
    B, T, D = 2, 256, 512
    dt_raw = torch.randn(B, T, D, device=GPU)
    bias = torch.randn(D, device=GPU)

    y_triton = dt_prep_triton(dt_raw.clone(), bias.clone())
    y_fallback = dt_prep_fallback(dt_raw.clone(), bias.clone())

    torch.testing.assert_close(y_triton, y_fallback, atol=1e-5, rtol=1e-5)
    err = _max_abs_err(y_triton, y_fallback)
    print(f"  dt_prep forward error: {err:.2e}")
    return {"dt_prep_err": err}


def _check_fused_out():
    """fused_out: Triton vs fallback."""
    from foreblocks.kernels.mamba.gating import fused_out_fallback, fused_out_triton

    torch.manual_seed(42)
    B, T, D = 2, 256, 512
    y = torch.randn(B, T, D, device=GPU)
    z = torch.randn(B, T, D, device=GPU)
    w = torch.randn(D, device=GPU)

    y_triton = fused_out_triton(y.clone(), z.clone(), w.clone())
    y_fallback = fused_out_fallback(y.clone(), z.clone(), w.clone())

    torch.testing.assert_close(y_triton, y_fallback, atol=1e-5, rtol=1e-5)
    err = _max_abs_err(y_triton, y_fallback)
    print(f"  fused_out forward error: {err:.2e}")
    return {"fused_out_err": err}


def test_dt_prep_correctness():
    _check_dt_prep()


def test_fused_out_correctness():
    _check_fused_out()


def _check_full_block_correctness():
    """Full Mamba2 block: triton SSD vs torch SSD."""
    from foreblocks.ops.mamba.mamba2_combined import mamba2_split_conv1d_scan_combined

    torch.manual_seed(42)
    B, T = 2, 128
    num_heads, head_dim = 8, 64
    d_inner = num_heads * head_dim
    n_groups, d_state = 4, 16
    dt_rank = num_heads  # direct (no low-rank bottleneck)
    conv_dim = d_inner + 2 * n_groups * d_state

    projected = torch.randn(
        B, T, d_inner + conv_dim + dt_rank, device=GPU, requires_grad=True
    )
    residual = torch.randn(B, T, d_inner, device=GPU, requires_grad=True)

    args = dict(
        conv_weight=torch.randn(conv_dim, 3, device=GPU),
        conv_bias=torch.randn(conv_dim, device=GPU),
        dt_proj_weight=torch.randn(num_heads, dt_rank, device=GPU),
        dt_bias=torch.randn(num_heads, device=GPU),
        A_log=torch.randn(num_heads, device=GPU),
        Dskip=torch.randn(num_heads, head_dim, device=GPU),
        norm_weight=torch.randn(d_inner, device=GPU),
        out_proj_weight=torch.randn(d_inner, d_inner, device=GPU),
        out_proj_bias=torch.randn(d_inner, device=GPU),
        d_inner=d_inner,
        conv_dim=conv_dim,
        dt_rank=dt_rank,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        chunk_size=64,
        dt_limit=(1e-4, 1.0),
        norm_eps=1e-5,
    )

    y_triton = mamba2_split_conv1d_scan_combined(
        projected.clone(), residual.clone(), use_triton_ssd=True, **args
    )  # type: ignore[arg-type]
    y_torch = mamba2_split_conv1d_scan_combined(
        projected.clone(), residual.clone(), use_triton_ssd=False, **args
    )  # type: ignore[arg-type]

    err = _max_abs_err(y_triton, y_torch)
    print(f"  Full block forward error (triton vs torch SSD): {err:.2e}")

    torch.testing.assert_close(y_triton, y_torch, atol=1e-4, rtol=1e-4)
    grad = torch.randn_like(y_triton)
    actual, = torch.autograd.grad(y_triton, projected, grad)
    expected, = torch.autograd.grad(y_torch, projected, grad)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    return {"full_block_err": err, "full_block_projected_grad_err": _max_abs_err(actual, expected)}


def test_full_block_correctness():
    _check_full_block_correctness()


# ── Benchmarks ───────────────────────────────────────────────────


def bench_ssd_forward_sweep(iters=30):
    """SSD forward latency across sequence lengths."""
    from foreblocks.ops.mamba.ssd import (
        _chunked_ssd_forward_torch,
        chunked_ssd_forward_triton,
    )

    results = {}
    for T in [128, 256, 512, 1024, 2048, 4096, 8192]:
        u, dt, A, Bp, Cp, D = _make_ssd_tensors(2, T, 8, 16, 8)
        chunk_size = 64

        torch_ms = _measure(
            lambda: _chunked_ssd_forward_torch(
                u,
                dt,
                A,
                Bp,
                Cp,
                D,
                chunk_size,
            ),
            iters=iters,
        )

        triton_ms = _measure(
            lambda: chunked_ssd_forward_triton(
                u,
                dt,
                A,
                Bp,
                Cp,
                D,
                chunk_size,
            ),
            iters=iters,
        )

        speedup = torch_ms / triton_ms if triton_ms > 0 else float("inf")
        results[T] = {
            "torch_ms": round(torch_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(speedup, 2),
            "chunks": (T + chunk_size - 1) // chunk_size,
        }
        print(
            f"  SSD fwd T={T:5d} (chunks={results[T]['chunks']:2d}): "
            f"torch={torch_ms:.3f}ms triton={triton_ms:.3f}ms speedup={speedup:.2f}x"
        )

    return results


def bench_ssd_backward_sweep(iters=30):
    """SSD backward latency across sequence lengths."""
    from foreblocks.ops.mamba.ssd import (
        _chunked_ssd_backward_torch,
        _chunked_ssd_forward_torch,
        chunked_ssd_backward_triton,
    )

    results = {}
    for T in [128, 256, 512, 1024, 2048, 4096]:
        u, dt, A, Bp, Cp, D = _make_ssd_tensors(2, T, 8, 16, 8)
        chunk_size = 64

        out = _chunked_ssd_forward_torch(
            u,
            dt,
            A,
            Bp,
            Cp,
            D,
            chunk_size,
        )
        gy = torch.randn_like(out)

        torch_ms = _measure(
            lambda: _chunked_ssd_backward_torch(
                gy,
                u,
                dt,
                A,
                Bp,
                Cp,
                D,
                chunk_size,
                needs_input_grad=(True, True, False, True, True, True),
            ),
            iters=iters,
        )

        triton_ms = _measure(
            lambda: chunked_ssd_backward_triton(
                gy,
                u,
                dt,
                A,
                Bp,
                Cp,
                D,
                chunk_size,
                needs_input_grad=(True, True, False, True, True, True),
            ),
            iters=iters,
        )

        speedup = torch_ms / triton_ms if triton_ms > 0 else float("inf")
        results[T] = {
            "torch_ms": round(torch_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(speedup, 2),
            "chunks": (T + chunk_size - 1) // chunk_size,
        }
        label = f"{'>' if speedup > 1 else '<'}' {speedup:.2f}x"
        print(
            f"  SSD bwd T={T:5d} (chunks={results[T]['chunks']:2d}): "
            f"torch={torch_ms:.3f}ms triton={triton_ms:.3f}ms speedup={speedup:.2f}x {label}"
        )

    return results


def bench_dt_prep_comparison(iters=30):
    """dt_prep: Triton vs fallback across sizes."""
    from foreblocks.kernels.mamba.gating import dt_prep_fallback, dt_prep_triton

    results = {}
    for T, D in [(256, 512), (1024, 2048), (4096, 4096)]:
        dt_raw = torch.randn(2, T, D, device=GPU)
        bias = torch.randn(D, device=GPU)

        torch_ms = _measure(lambda: dt_prep_fallback(dt_raw, bias), iters=iters)
        triton_ms = _measure(lambda: dt_prep_triton(dt_raw, bias), iters=iters)

        speedup = torch_ms / triton_ms if triton_ms > 0 else float("inf")
        results[f"T{T}_D{D}"] = {
            "torch_ms": round(torch_ms, 4),
            "triton_ms": round(triton_ms, 4),
            "speedup": round(speedup, 2),
        }
        label = f"{'>' if speedup > 1 else '<'}' {speedup:.2f}x"
        print(
            f"  dt_prep T={T:4d} D={D:4d}: torch={torch_ms:.4f}ms triton={triton_ms:.4f}ms speedup={speedup:.2f}x {label}"
        )

    return results


def bench_full_block_sweep(iters=30):
    """Full Mamba2 block forward+backward across sequence lengths."""
    from foreblocks.ops.mamba.mamba2_combined import mamba2_split_conv1d_scan_combined

    results = {}
    for T in [128, 256, 512, 1024, 2048, 4096]:
        num_heads, head_dim = 8, 64
        d_inner = num_heads * head_dim
        n_groups, d_state = 4, 16
        dt_rank = num_heads
        conv_dim = d_inner + 2 * n_groups * d_state

        torch.manual_seed(42)
        projected = torch.randn(2, T, d_inner + conv_dim + dt_rank, device=GPU)
        residual = torch.randn(2, T, d_inner, device=GPU)

        args = dict(
            conv_weight=torch.randn(conv_dim, 3, device=GPU),
            conv_bias=torch.randn(conv_dim, device=GPU),
            dt_proj_weight=torch.randn(num_heads, dt_rank, device=GPU),
            dt_bias=torch.randn(num_heads, device=GPU),
            A_log=torch.randn(num_heads, device=GPU),
            Dskip=torch.randn(num_heads, head_dim, device=GPU),
            norm_weight=torch.randn(d_inner, device=GPU),
            out_proj_weight=torch.randn(d_inner, d_inner, device=GPU),
            out_proj_bias=torch.randn(d_inner, device=GPU),
            d_inner=d_inner,
            conv_dim=conv_dim,
            dt_rank=dt_rank,
            num_heads=num_heads,
            head_dim=head_dim,
            n_groups=n_groups,
            d_state=d_state,
            chunk_size=64,
            dt_limit=(1e-4, 1.0),
            norm_eps=1e-5,
        )

        projected.requires_grad_()
        gy = torch.randn_like(residual)

        def run_fwd_bwd(triton):
            y = mamba2_split_conv1d_scan_combined(
                projected, residual, use_triton_ssd=triton, **args
            )
            torch.autograd.grad(y, projected, gy)

        torch_ms = _measure(lambda: run_fwd_bwd(False), iters=iters)
        triton_ms = _measure(lambda: run_fwd_bwd(True), iters=iters)

        speedup = torch_ms / triton_ms if triton_ms > 0 else float("inf")
        results[T] = {
            "torch_ms": round(torch_ms, 3),
            "triton_ms": round(triton_ms, 3),
            "speedup": round(speedup, 2),
        }
        label = f"{'>' if speedup > 1 else '<'}' {speedup:.2f}x"
        print(
            f"  Full block T={T:5d}: torch={torch_ms:.3f}ms triton={triton_ms:.3f}ms speedup={speedup:.2f}x {label}"
        )

    return results


def bench_fused_dt_comparison(iters=30):
    """fused_dt: Triton vs fallback across dt_rank sizes."""
    from foreblocks.kernels.mamba.fused_dt import fused_dt_fallback, fused_dt_triton

    results = {}
    for dt_rank in [16, 64, 256]:
        B, T, H = 2, 1024, 8
        dt_hidden = torch.randn(B, T, dt_rank, device=GPU)
        weight = torch.randn(H, dt_rank, device=GPU)
        bias = torch.randn(H, device=GPU)

        torch_ms = _measure(
            lambda: fused_dt_fallback(dt_hidden, weight, bias),
            iters=iters,
        )
        triton_ms = _measure(
            lambda: fused_dt_triton(dt_hidden, weight, bias),
            iters=iters,
        )

        speedup = torch_ms / triton_ms if triton_ms > 0 else float("inf")
        results[f"rank{dt_rank}"] = {
            "torch_ms": round(torch_ms, 4),
            "triton_ms": round(triton_ms, 4),
            "speedup": round(speedup, 2),
        }
        label = f"{'>' if speedup > 1 else '<'}' {speedup:.2f}x"
        print(
            f"  fused_dt rank={dt_rank:3d}: torch={torch_ms:.4f}ms triton={triton_ms:.4f}ms speedup={speedup:.2f}x {label}"
        )

    return results


# ── Profile Forward + Backward ───────────────────────────────────


def profile_full_block():
    """Profile full Mamba2 block with torch.profiler."""
    from foreblocks.ops.mamba.mamba2_combined import mamba2_split_conv1d_scan_combined

    B, T = 2, 1024
    num_heads, head_dim = 8, 64
    d_inner = num_heads * head_dim
    n_groups, d_state = 4, 16
    dt_rank = num_heads
    conv_dim = d_inner + 2 * n_groups * d_state

    projected = torch.randn(B, T, d_inner + conv_dim + dt_rank, device=GPU)
    residual = torch.randn(B, T, d_inner, device=GPU)

    args = dict(
        conv_weight=torch.randn(conv_dim, 3, device=GPU),
        conv_bias=torch.randn(conv_dim, device=GPU),
        dt_proj_weight=torch.randn(num_heads, dt_rank, device=GPU),
        dt_bias=torch.randn(num_heads, device=GPU),
        A_log=torch.randn(num_heads, device=GPU),
        Dskip=torch.randn(num_heads, head_dim, device=GPU),
        norm_weight=torch.randn(d_inner, device=GPU),
        out_proj_weight=torch.randn(d_inner, d_inner, device=GPU),
        out_proj_bias=torch.randn(d_inner, device=GPU),
        d_inner=d_inner,
        conv_dim=conv_dim,
        dt_rank=dt_rank,
        num_heads=num_heads,
        head_dim=head_dim,
        n_groups=n_groups,
        d_state=d_state,
        chunk_size=64,
        dt_limit=(1e-4, 1.0),
        norm_eps=1e-5,
    )

    print(f"  Profiling forward + backward on {GPU}...")
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
        if GPU == "cuda"
        else [torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        for _ in range(5):
            y = mamba2_split_conv1d_scan_combined(
                projected.detach().requires_grad_(), residual, use_triton_ssd=GPU == "cuda", **args
            )  # type: ignore[arg-type]
            gy = torch.randn_like(y)
            y.backward(gy)

    events = prof.key_averages()
    has_device_timings = any(event.device_time_total > 0 for event in events)
    if GPU == "cuda" and not has_device_timings:
        print("  CUDA kernel timings unavailable. Showing CPU operator timings.")
    sort_key = "device_time_total" if has_device_timings else "cpu_time_total"
    print(events.table(sort_by=sort_key, row_limit=20))
    return prof


# ── Main ─────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Mamba2 optimization tests")
    parser.add_argument(
        "--benchmark", action="store_true", help="Run full benchmark suite"
    )
    parser.add_argument(
        "--correctness", action="store_true", help="Run correctness checks only"
    )
    parser.add_argument("--profile", action="store_true", help="Profile full block")
    parser.add_argument("--output", type=str, help="Save results to JSON file")
    parser.add_argument(
        "--iters", type=int, default=30, help="Iterations per measurement"
    )
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")

    if GPU != "cuda":
        print("⚠ GPU not available. Running on CPU — results will be inaccurate.")

    try:
        import triton
    except ImportError:
        triton = None

    results = {
        "gpu": torch.cuda.get_device_name(0) if GPU == "cuda" else "CPU",
        "cuda_version": str(torch.version.cuda),
        "torch_version": str(torch.__version__),
        "triton_version": triton.__version__ if triton is not None else None,
    }

    if args.correctness:
        print("=" * 60)
        print("CORRECTNESS TESTS")
        print("=" * 60)
        results.update(_check_ssd_forward_correctness())
        results.update(_check_dt_prep())
        results.update(_check_fused_out())
        results.update(_check_full_block_correctness())
        print()
        print("=" * 60)
        print("FUSED SSD CORRECTNESS")
        print("=" * 60)
        results.update(_check_fused_dt_ssd())

    elif args.profile:
        print("=" * 60)
        print("PROFILING")
        print("=" * 60)
        profile_full_block()

    elif args.benchmark:
        print("=" * 60)
        print("SSD FORWARD SWEEP")
        print("=" * 60)
        results["iterations_per_measurement"] = args.iters
        results["ssd_fwd"] = bench_ssd_forward_sweep(iters=args.iters)

        print()
        print("=" * 60)
        print("SSD BACKWARD SWEEP")
        print("=" * 60)
        results["ssd_bwd"] = bench_ssd_backward_sweep(iters=args.iters)

        print()
        print("=" * 60)
        print("DT_PREP COMPARISON")
        print("=" * 60)
        results["dt_prep"] = bench_dt_prep_comparison(iters=args.iters)

        print()
        print("=" * 60)
        print("FUSED_DT COMPARISON")
        print("=" * 60)
        results["fused_dt"] = bench_fused_dt_comparison(iters=args.iters)

        print()
        print("=" * 60)
        print("FULL BLOCK SWEEP")
        print("=" * 60)
        results["full_block"] = bench_full_block_sweep(iters=args.iters)

    else:
        # Default: quick correctness check
        print("=" * 60)
        print("QUICK CORRECTNESS CHECK")
        print("=" * 60)
        results.update(_check_dt_prep())
        results.update(_check_fused_out())
        print()
        print("=" * 60)
        print("QUICK SSD FORWARD CHECK")
        print("=" * 60)
        results.update(_check_ssd_forward_correctness())
        print()
        print("=" * 60)
        print("FUSED SSD CHECK")
        print("=" * 60)
        results.update(_check_fused_dt_ssd())

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output}")

    print("\nDone.")


if __name__ == "__main__":
    main()


def test_strided_fused_dt_projection_and_gradients():
    from foreblocks.kernels.mamba.fused_dt import fused_dt, fused_dt_fallback

    torch.manual_seed(42)
    for rank in (7, 257):
        x = torch.randn(2, 9, rank * 2, device=GPU)[:, :, ::2].requires_grad_()
        w = torch.randn(rank, 4, device=GPU).T.requires_grad_()
        bias = torch.randn(8, device=GPU)[::2].requires_grad_()
        for weight in (w, w.detach()):
            actual = fused_dt(x, weight, bias)
            expected = fused_dt_fallback(x, weight, bias)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            inputs = (x, w, bias) if weight.requires_grad else (x, bias)
            grad = torch.randn_like(actual)
            torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                       torch.autograd.grad(expected, inputs, grad))


def test_small_positive_timesteps_survive_softplus():
    from foreblocks.kernels.mamba.fused_dt import fused_dt
    from foreblocks.kernels.mamba.gating import dt_prep

    x = torch.tensor([[[-20., -18., -16.]]], device=GPU, requires_grad=True)
    bias = torch.zeros(3, device=GPU)
    expected = F.softplus(x)
    for output in (dt_prep(x, bias, 0., 1.), fused_dt(x, torch.eye(3, device=GPU), bias, 0., 1.)):
        torch.testing.assert_close(output, expected, atol=0, rtol=1e-6)
        grad, = torch.autograd.grad(output.sum(), x)
        torch.testing.assert_close(grad, x.sigmoid(), atol=0, rtol=1e-6)


def test_dt_prep_strided_inputs_and_upstream_gradient():
    from foreblocks.kernels.mamba.gating import dt_prep, dt_prep_fallback

    torch.manual_seed(42)
    x = torch.randn(2, 17, 18, device=GPU)[:, :, 1::2].requires_grad_()
    bias = torch.randn(18, device=GPU)[::2].requires_grad_()
    upstream = torch.randn(2, 9, 17, device=GPU).transpose(1, 2)
    actual = dt_prep(x, bias)
    expected = dt_prep_fallback(x, bias)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, bias), upstream),
                               torch.autograd.grad(expected, (x, bias), upstream))


def test_dt_prep_shared_bias_matches_reference_gradients():
    from foreblocks.kernels.mamba.gating import dt_prep, dt_prep_bwd_triton, dt_prep_fallback

    for device in {"cpu", GPU}:
        x = torch.randn(2, 3, 5, device=device, requires_grad=True)
        bias = torch.tensor(0.2, device=device, requires_grad=True)
        grad = torch.randn_like(x)
        actual = dt_prep(x, bias)
        expected = dt_prep_fallback(x, bias)
        torch.testing.assert_close(actual, expected)
        reference = torch.autograd.grad(expected, (x, bias), grad)
        torch.testing.assert_close(torch.autograd.grad(actual, (x, bias), grad), reference)
        torch.testing.assert_close(dt_prep_bwd_triton(grad, x, bias), reference)


def test_fused_dt_mixed_precision_bias_and_shared_bias_gradients():
    from foreblocks.kernels.mamba.fused_dt import fused_dt, fused_dt_fallback

    for shape in [(), (4,)]:
        x = torch.randn(2, 7, 3, dtype=torch.float32, device=GPU, requires_grad=True)
        w = torch.randn(4, 3, dtype=x.dtype, device=GPU, requires_grad=True)
        bias = torch.randn(shape, dtype=torch.float64, device=GPU, requires_grad=True)
        actual = fused_dt(x, w, bias)
        expected = fused_dt_fallback(x, w, bias)
        torch.testing.assert_close(actual, expected)
        inputs = (x, w, bias)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                   torch.autograd.grad(expected, inputs, grad))


def test_fused_output_strided_weight_and_custom_epsilon():
    from foreblocks.kernels.mamba.gating import fused_out, fused_out_fallback

    torch.manual_seed(42)
    y = torch.randn(2, 5, 16, device=GPU)[:, :, ::2].requires_grad_()
    z = torch.randn_like(y).requires_grad_()
    weight = torch.randn(16, device=GPU)[1::2].requires_grad_()
    args = (y, z, weight)
    actual = fused_out(*args, eps=0.2, group_size=4)
    expected = fused_out_fallback(*args, eps=0.2, group_size=4)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, args, grad),
                               torch.autograd.grad(expected, args, grad))


def test_fused_output_large_groups_cover_all_channels():
    from foreblocks.kernels.mamba.gating import fused_out, fused_out_fallback

    torch.manual_seed(42)
    for group in (4096, 4097):
        y = torch.randn(1, 2, 2 * group, device=GPU, requires_grad=True)
        z = torch.randn_like(y, requires_grad=True)
        weight = torch.randn(2 * group, device=GPU, requires_grad=True)
        inputs = (y, z, weight)
        actual = fused_out(*inputs, group_size=group)
        expected = fused_out_fallback(*inputs, group_size=group)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                                   torch.autograd.grad(expected, inputs, grad))


def test_wide_half_output_gate_matches_fp32_normalization():
    from foreblocks.kernels.mamba.gating import fused_out

    for device in {"cpu", GPU}:
        y = torch.full((1, 2, 4097), 512., dtype=torch.float16, device=device, requires_grad=True)
        z = torch.ones_like(y, requires_grad=True)
        w = torch.ones_like(y[0, 0], requires_grad=True)
        actual = fused_out(y, z, w)
        reference = y.float() * torch.rsqrt(y.float().square().mean(-1, keepdim=True) + 1e-5)
        expected = (reference * w.float() * F.silu(z.float())).half()
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, (y, z, w), grad),
                                   torch.autograd.grad(expected, (y, z, w), grad))


def test_output_gate_backward_reduces_broadcast_gradients():
    from foreblocks.kernels.mamba.gating import fused_out_bwd_triton, fused_out_fallback

    for device in {"cpu", GPU}:
        y = torch.randn(1, 5, 8, device=device, requires_grad=True)
        z = torch.randn(3, 1, 8, device=device, requires_grad=True)
        weight = torch.randn((), device=device, requires_grad=True)
        inputs = (y, z, weight)
        result = fused_out_fallback(*inputs, group_size=4)
        upstream = torch.randn_like(result)
        expected = torch.autograd.grad(result, inputs, upstream)
        actual = fused_out_bwd_triton(upstream, *inputs, group_size=4)
        torch.testing.assert_close(actual, expected)


def test_projected_timestep_backward_shared_bias():
    from foreblocks.kernels.mamba.fused_dt import fused_dt_bwd_fallback, fused_dt_fallback

    for device in {"cpu", GPU}:
        x = torch.randn(2, 7, 3, device=device, requires_grad=True)
        bias = torch.tensor(-0.3, dtype=torch.float64, device=device, requires_grad=True)
        for weight in (None, torch.randn(4, 3, device=device, requires_grad=True)):
            result = fused_dt_fallback(x, weight, bias)
            upstream = torch.randn_like(result)
            dx, dw, db = fused_dt_bwd_fallback(upstream, x, weight, bias)
            inputs = (x, bias) if weight is None else (x, weight, bias)
            actual = (dx, db) if weight is None else (dx, dw, db)
            torch.testing.assert_close(actual, torch.autograd.grad(result, inputs, upstream))
