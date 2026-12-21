import pytest
import torch

from darts.architecture.darts.mixed_op import MixedOp


@pytest.mark.parametrize("candidate", ["TimeConv", "ResidualMLP"])
def test_narrow_candidate_executes_and_transfers_full_width_parameters(candidate):
    edge = MixedOp(
        8, 8, 6, [candidate, "Identity"], use_hierarchical=False,
        adaptive_sampling=False, op_gdas=False, use_drnas=False, use_gumbel=False,
        drop_prob=0.0, pc_ratio=0.25,
    )
    edge.pc_darts_enabled = True
    edge.narrow_candidate_execution = True
    x = torch.randn(3, 6, 8, requires_grad=True)
    observed = []

    def capture(module, args, kwargs):
        observed.append((args[0].shape[-1], kwargs["channels"]))

    hook = edge.ops[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        result = edge(x)
    finally:
        hook.remove()
    width, channels = observed[0]
    assert width == 2
    bypass = torch.ones(8, dtype=torch.bool)
    bypass[channels] = False
    torch.testing.assert_close(result[..., bypass], x[..., bypass])
    result.square().mean().backward()
    assert edge._alphas.grad.abs().sum() > 0
    scale_grad = edge.ops[0].norm.scale.grad
    assert torch.count_nonzero(scale_grad[bypass]) == 0
    assert torch.count_nonzero(scale_grad[channels]) == width
    assert edge.ops[0].eval()(x.detach()).shape == x.shape


def test_dense_partial_channels_isolate_nonfinite_bypass(monkeypatch):
    class MixChannels(torch.nn.Module):
        def forward(self, x):
            return x.sum(dim=-1, keepdim=True).expand_as(x)

    edge = MixedOp(
        4, 4, 3, ["Identity", "TimeConv"], use_hierarchical=False,
        adaptive_sampling=False, op_gdas=False, drop_prob=0.0, pc_ratio=0.5,
    )
    edge.pc_darts_enabled = True
    edge.ops[0] = MixChannels()
    monkeypatch.setattr(edge, "_get_weights", lambda top_k: [(0, torch.tensor(1.0))])
    monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
    x = torch.tensor([2., 3., float("nan"), 7.]).expand(1, 3, 4)
    expected = torch.tensor([5., 5., float("nan"), 7.]).expand_as(x)
    torch.testing.assert_close(edge(x), expected, equal_nan=True)


@pytest.mark.parametrize("narrow", [False, True])
def test_partial_channel_logits_ignore_nonfinite_bypass_in_backward(monkeypatch, narrow):
    edge = MixedOp(
        4, 4, 3, ["TimeConv", "Identity"], use_hierarchical=False,
        adaptive_sampling=False, op_gdas=False, use_gumbel=False, use_drnas=False,
        drop_prob=0, pc_ratio=0.5,
    )
    edge.pc_darts_enabled = True
    edge.narrow_candidate_execution = narrow
    monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
    x = torch.randn(1, 3, 4)
    x[..., 2] = float("nan")
    x.requires_grad_()
    edge(x)[..., :2].sum().backward()
    assert torch.isfinite(edge._alphas.grad).all()
    assert edge._alphas.grad.abs().sum() > 0
    torch.testing.assert_close(x.grad[..., 2:], torch.zeros_like(x[..., 2:]))


def test_autocast_partial_channel_bypass_preserves_input_precision(monkeypatch):
    edge = MixedOp(
        4, 4, 3, ["Identity", "TimeConv"], use_hierarchical=False,
        adaptive_sampling=False, op_gdas=False, drop_prob=0, pc_ratio=0.5,
    )
    edge.ops[0] = torch.nn.Linear(4, 4, bias=False)
    edge.pc_darts_enabled = True
    monkeypatch.setattr(edge, "_get_weights", lambda top_k: [(0, torch.tensor(1.0))])
    monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
    x = torch.full((1, 3, 4), 1.0001, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = edge(x)
    torch.testing.assert_close(result[..., 2:], x[..., 2:], rtol=0, atol=0)
    result[..., 2:].sum().backward()
    torch.testing.assert_close(x.grad[..., 2:], torch.ones_like(x.grad[..., 2:]))


@pytest.mark.parametrize("narrow", [False, True])
def test_all_dropped_fallback_obeys_partial_channel_routing(monkeypatch, narrow):
    edge = MixedOp(
        8, 8, 6, ["TimeConv", "ResidualMLP"], use_hierarchical=False,
        adaptive_sampling=False, op_gdas=False, drop_prob=1, pc_ratio=0.25,
    )
    edge.pc_darts_enabled = True
    edge.narrow_candidate_execution = narrow
    monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
    x = torch.randn(2, 6, 8, requires_grad=True)
    out = edge(x)
    torch.testing.assert_close(out[..., 2:], x[..., 2:], atol=0, rtol=0)
    out[..., 2:].sum().backward()
    torch.testing.assert_close(x.grad[..., 2:], torch.ones_like(x.grad[..., 2:]))
