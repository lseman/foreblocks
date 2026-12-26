import pytest
import torch

from foreblocks.kernels.attention.kimi import HAS_TRITON, kimi_scan
from foreblocks.nn.attention.algorithms.linear.kimi import _kda_seq_step


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON), reason="requires Triton CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_kimi_scan_matches_eager_and_resumes(dtype):
    torch.manual_seed(79)
    heads, length, dk, dv = 6, 91, 23, 37
    options = dict(device="cuda", dtype=dtype)
    q, k = [
        torch.nn.functional.normalize(torch.randn(heads, length, dk, **options), dim=-1)
        for _ in range(2)
    ]
    v = torch.randn(heads, dv, length, **options).transpose(1, 2)
    alpha = torch.rand_like(q)
    beta = torch.rand(heads, length, 1, **options)
    initial = torch.randn(heads, dv, dk, **options).transpose(1, 2)
    ref = initial
    outputs = []
    for t in range(length):
        y, ref = _kda_seq_step(ref, k[:, t], v[:, t], q[:, t], alpha[:, t], beta[:, t])
        outputs.append(y)
    args = (q, k, v, alpha, beta)
    out, final = kimi_scan(*args, initial)
    tol = {torch.float32: 2e-6, torch.float16: 2e-3, torch.bfloat16: 0.015}[dtype]
    torch.testing.assert_close(out, torch.stack(outputs, 1), atol=tol, rtol=tol)
    torch.testing.assert_close(final, ref, atol=tol, rtol=tol)
    state = initial
    parts = []
    for start, end in ((0, 17), (17, length)):
        part, state = kimi_scan(*(a[:, start:end].contiguous() for a in args), state)
        parts.append(part)
    torch.testing.assert_close(torch.cat(parts, 1), out, atol=0, rtol=0)
    torch.testing.assert_close(state, final, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="inference-only"):
        kimi_scan(*args, initial.requires_grad_())


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON), reason="requires Triton CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_autocast_scan_keeps_fp32_memory(dtype, monkeypatch):
    from unittest.mock import Mock

    from foreblocks.nn.attention.algorithms.linear import kimi

    monkeypatch.setenv("FOREBLOCKS_DISABLE_FLA_KDA", "1")
    scan = Mock(wraps=kimi_scan)
    monkeypatch.setattr(kimi, "kimi_scan", scan)
    torch.manual_seed(81)
    model = kimi._KDA_Fast(64, 4, use_triton=False).cuda().eval()
    x = torch.randn(2, 71, 64, device="cuda")
    state = torch.randn(2, 4, 16, 16, device="cuda")
    padding = torch.rand(2, 71, device="cuda") < 0.2
    padding[0] = True
    state[0].fill_(1e6)
    with torch.autocast("cuda", dtype=dtype):
        ref, expected = model(x, state=state, padding_mask=padding)
        model.use_triton = True
        out, final = model(x, state=state, padding_mask=padding)
    scan.assert_called_once()
    assert final.dtype == torch.float32
    torch.testing.assert_close(final, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(out, ref, atol=torch.finfo(dtype).eps, rtol=0)
