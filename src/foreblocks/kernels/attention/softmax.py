"""Row softmax for materialized attention scores with fully blocked rows."""

import torch

from foreblocks.kernels.attention.linear import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _safe_softmax(Scores, Weights, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        offsets = row * WIDTH + cols
        x = tl.load(Scores + offsets, cols < WIDTH, other=-float("inf")).to(tl.float32)
        maximum = tl.max(x, 0)
        blocked = tl.min((x == -float("inf")).to(tl.int32), 0) != 0
        numerator = tl.exp(x - tl.where(blocked, 0.0, maximum))
        weights = numerator / tl.where(blocked, 1.0, tl.sum(numerator, 0))
        tl.store(Weights + offsets, weights, cols < WIDTH)


def attention_softmax(scores, dtype):
    width = scores.size(-1)
    if (
        HAS_TRITON
        and scores.is_cuda
        and not torch.is_grad_enabled()
        and scores.is_contiguous()
        and scores.numel()
        and 1 <= width <= 4096
        and scores.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        weights = torch.empty_like(scores, dtype=dtype)
        with torch.cuda.device(scores.device):
            _safe_softmax[(scores.numel() // width,)](
                scores, weights, width, triton.next_power_of_2(width)
            )
        return weights
    if not width:
        return scores.softmax(dim=-1).to(dtype)
    blocked = torch.isneginf(scores.amax(dim=-1, keepdim=True))
    weights = scores.masked_fill(blocked, 0).softmax(dim=-1)
    return weights.masked_fill(blocked, 0).to(dtype)
