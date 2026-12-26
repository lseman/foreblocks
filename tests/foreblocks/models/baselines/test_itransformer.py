import torch

from foreblocks.models.baselines import ForecastConfig, ITransformer


def test_variates_are_exchangeable_tokens():
    model = ITransformer(
        ForecastConfig(17, 5, 3, d_model=16, n_heads=2, e_layers=1)
    ).eval()
    x = torch.randn(2, 17, 3)
    y = model(x)
    assert y.shape == (2, 5, 3)
    torch.testing.assert_close(model(x.flip(-1)), y.flip(-1))
    shift = torch.tensor([1.0, 2.0, -3.0])
    torch.testing.assert_close(model(x + shift), y + shift)
