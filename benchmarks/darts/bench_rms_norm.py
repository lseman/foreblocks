"""Compare native and Triton RMSNorm for contiguous DARTS activations on CUDA."""

import itertools
import statistics
import time

import torch
import torch.nn.functional as F

from foreblocks.kernels.normalization import RMSNormTritonFunction


def measure(step):
    for _ in range(5):
        step()
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(30):
            step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / 30 * 1e6)
    return statistics.median(times)


def main():
    print(torch.__version__, torch.cuda.get_device_name())
    print("length width dtype backward native_us triton_us")
    for length, width, dtype, backward in itertools.product(
        (32, 96),
        (32, 64, 128),
        (torch.float32, torch.float16, torch.bfloat16),
        (False, True),
    ):
        x = torch.randn(
            8, length, width, device="cuda", dtype=dtype, requires_grad=backward
        )
        scale = torch.ones_like(x[0, 0], requires_grad=backward)
        grad = torch.randn_like(x)

        def measure_backend(norm):
            def step():
                output = norm(x, scale)
                if backward:
                    torch.autograd.grad(output, (x, scale), grad)

            return measure(step)

        native = measure_backend(lambda x, w: F.rms_norm(x, (width,), w, 1e-8))
        triton = measure_backend(lambda x, w: RMSNormTritonFunction.apply(x, w, 1e-8))
        print(length, width, dtype, backward, round(native, 1), round(triton, 1))


if __name__ == "__main__":
    main()
