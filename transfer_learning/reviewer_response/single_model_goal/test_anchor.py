import torch

from anchored import AnchoredMSConv,LastLevel
from foreblocks.nn.heads.blocks.revin_head import RevINHead
from foreblocks.nn.heads.base import BaseHead
from foreblocks.nn.heads.core.types import HeadSpec
from foreblocks.nn.heads.engine.composer import HeadComposer


def test_zero_forecast_decodes_to_last_known_level():
    head=BaseHead(AnchoredMSConv(1))
    composer=HeadComposer([HeadSpec(RevINHead(1),name="norm",combine="invert"),
                          HeadSpec(head,name="anchor",combine="invert")],output_dim=1)
    x=torch.randn(3,50,1)+20.
    _,context=composer.forward_pre(x)
    prediction=composer.inverse_post(torch.zeros(3,5,1),context)
    torch.testing.assert_close(prediction,x[:,-1:].expand(-1,5,-1))


def test_anchor_context_is_per_call_and_translation_equivariant():
    head=LastLevel()
    x=torch.randn(2,50,1)
    centered,context=head(x)
    shifted,other_context=head(x+3.)
    torch.testing.assert_close(centered,shifted)
    prediction=torch.randn(2,5,1)
    torch.testing.assert_close(head.invert(prediction,other_context),head.invert(prediction,context)+3.)


def test_anchored_msconv_has_finite_gradients():
    head=AnchoredMSConv(1)
    x=torch.randn(2,50,1,requires_grad=True)
    features,context=head(x)
    prediction=head.invert(features[:,-5:],context)
    prediction.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert head._filters[0].H.grad.abs().sum()>0
