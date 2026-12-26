"""Compare separate and automatically batched CUDA scans with identical weights."""

from statistics import median

import torch

from foreblocks.nn.transformer import TransformerConfig
from foreblocks.nn.transformer.sequence_mixers import (
    SequenceMixerAdapter,
    build_sequence_mixer,
)


def measure(adapter, x):
    for _ in range(5):
        adapter(x, x, x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    times = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(15):
            adapter(x, x, x)
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) / 15)
    peak = (torch.cuda.max_memory_allocated() - baseline) / 1024**2
    return median(times), peak


@torch.inference_mode()
def main():
    torch.manual_seed(17)
    print(torch.cuda.get_device_name())
    for name in ("mamba2", "mamba3"):
        config = TransformerConfig(
            attention=name, d_model=256, n_heads=8, mixer_options={"d_state": 16}
        )
        auto = build_sequence_mixer(name, config).cuda().eval()
        separate = SequenceMixerAdapter(auto.mixer).eval()
        for batch, length in ((4, 128), (8, 512)):
            x = torch.randn(batch, length, config.d_model, device="cuda")
            torch.testing.assert_close(auto(x, x, x)[0], separate(x, x, x)[0])
            old, old_peak = measure(separate, x)
            new, new_peak = measure(auto, x)
            print(
                f"{name} {batch}x{length} separate -> auto: "
                f"{old:.3f} -> {new:.3f} ms ({old / new:.2f}x), "
                f"peak temporary memory {old_peak:.1f} -> {new_peak:.1f} MiB"
            )


if __name__ == "__main__":
    main()
