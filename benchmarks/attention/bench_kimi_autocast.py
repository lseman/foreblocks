"""Measure native Kimi CUDA autocast inference with and without the fused scan."""

import os
import statistics

import torch

from foreblocks.nn.attention.algorithms.linear.kimi import HAS_TRITON, _KDA_Fast


@torch.inference_mode()
def main():
    if not HAS_TRITON or not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA and Triton")
    os.environ["FOREBLOCKS_DISABLE_FLA_KDA"] = "1"
    torch.manual_seed(23)
    model = _KDA_Fast(256, 4, chunk_size=64).cuda().eval()
    print(torch.cuda.get_device_name(), torch.__version__)
    for dtype in (torch.float16, torch.bfloat16):
        with torch.autocast("cuda", dtype=dtype):
            for length in (1, 256, 1024):
                x = torch.randn(4, length, 256, device="cuda")
                model.use_triton = False
                ref, expected = model(x)
                model.use_triton = True
                out, final = model(x)
                torch.testing.assert_close(final, expected, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(
                    out, ref, atol=torch.finfo(dtype).eps, rtol=0
                )
                samples = {False: [], True: []}
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                for i in range(12):
                    for fused in (bool(i % 2), not i % 2):
                        model.use_triton = fused
                        start.record()
                        model(x)
                        end.record()
                        end.synchronize()
                        samples[fused].append(start.elapsed_time(end))
                eager, scan = map(statistics.median, samples.values())
                print(
                    f"{dtype} T={length} eager={eager:.3f}ms scan={scan:.3f}ms speedup={eager / scan:.2f}x"
                )


if __name__ == "__main__":
    main()
