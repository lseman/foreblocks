import pytest
import torch

from balanced import BalancedMSConv
from foreblocks.nn.heads.blocks.multiscale_conv_head import MultiScalePyramid


@pytest.mark.parametrize("options", [
    dict(learn_scale=True),
    dict(learn_scale=False,learn_residual=True),
    dict(learn_scale=True,learn_residual=True),
    dict(learn_scale=True,learn_residual=True,adaptive=True),
    dict(learn_scale=True,learn_residual=True,adaptive=True,temporal_kernel=5),
])
def test_initial_function_matches_baseline(options):
    x=torch.linspace(-1,1,100).reshape(2,50,1)
    torch.manual_seed(9)
    baseline=MultiScalePyramid(1,num_scales=5,use_channel_mixer=True).eval()
    torch.manual_seed(9)
    candidate=BalancedMSConv(1,**options).eval()
    torch.manual_seed(18);expected=baseline(x)
    torch.manual_seed(18);actual=candidate(x)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)


def test_new_gates_and_temporal_branch_train():
    head=BalancedMSConv(1,learn_residual=True,adaptive=True,temporal_kernel=5)
    x=torch.randn(3,50,1)
    head(x)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.01)
    output=head(x)
    output.square().mean().backward()
    for parameter in [head.relative_logits,head.output_logit,head.context_net[-1].weight,head.temporal.weight]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum()>0
    before=head.relative_logits.detach().clone()
    optimizer.step()
    assert not torch.equal(head.relative_logits,before)


def test_window_context_does_not_mix_batch_examples():
    head=BalancedMSConv(1,learn_residual=True,adaptive=True).eval()
    with torch.no_grad():
        head.context_net[-1].weight.normal_()
        x=torch.randn(3,50,1)
        first=head(x[:1])
        batched=head(x)[:1]
    torch.testing.assert_close(first,batched)
