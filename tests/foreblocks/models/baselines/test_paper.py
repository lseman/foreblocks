"""Forecast contracts that do not require external checkouts or data."""

from dataclasses import replace

import pytest
import torch

from foreblocks.models import baselines

CONFIG = baselines.ForecastConfig(
    36,
    7,
    3,
    d_model=16,
    d_ff=32,
    n_heads=2,
    dropout=0,
    patch_len=8,
    stride=4,
    seg_len=8,
)
MODELS = [
    baselines.Autoformer,
    baselines.NonStationaryTransformer,
    baselines.FEDformer,
    baselines.TemporalFusionTransformer,
    baselines.TimeXer,
    baselines.Informer,
    baselines.CrossFormer,
    baselines.ETSformer,
    baselines.TimeMixer,
    baselines.TimesNet,
    baselines.PatchTST,
    baselines.ITransformer,
    baselines.TiDE,
]


@pytest.mark.parametrize("cls", MODELS)
def test_forecast_and_gradients(cls):
    model = cls(CONFIG)
    x = torch.randn(2, 36, 3)
    out = model(x)
    assert out.shape == (2, 7, 3)
    out.square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    model.eval()
    x = torch.randn(1, 36, 3, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="Expected"):
        model(x[:, :-1])


def test_timexer_global_token_uses_exogenous_history():
    model = baselines.TimeXer(replace(CONFIG, features="MS")).eval()
    x = torch.randn(2, 36, 3, requires_grad=True)
    y = model(x)
    assert y.shape == (2, 7, 1)
    y.sum().backward()
    assert x.grad[:, :, :-1].abs().sum() > 0
    assert x.grad[:, -1, -1].abs().sum() > 0


@pytest.mark.parametrize("cls", [baselines.Informer, baselines.TiDE])
def test_future_covariates_and_no_future_targets(cls):
    model = cls(CONFIG).eval()
    x = torch.randn(2, 36, 3)
    past = torch.randn(2, 36, 4)
    future = torch.randn(2, 7, 4, requires_grad=True)
    model(x, past_features=past, future_features=future).sum().backward()
    assert future.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="future_features"):
        model(x, past_features=past, future_features=past)


def test_informer_decoder_receives_history_and_zero_placeholders():
    model = baselines.Informer(CONFIG).eval()
    seen = []
    model.dec_embedding.register_forward_pre_hook(
        lambda _, inputs: seen.append(inputs[0])
    )
    x = torch.randn(1, 36, 3)
    model(x)
    torch.testing.assert_close(seen[0][:, :18], x[:, -18:])
    assert seen[0][:, 18:].count_nonzero() == 0
    assert len(model.encoder.conv_layers) == 1


def test_crossformer_uses_coarser_segments():
    model = baselines.CrossFormer(CONFIG).eval()
    seen = []
    model.encoder.register_forward_hook(
        lambda _, inputs, output: seen.extend(t.shape[2] for t in output[0])
    )
    model(torch.randn(2, 36, 3))
    assert seen == [5, 5, 3]


def test_etsformer_embedding_does_not_wrap_future_to_past():
    model = baselines.ETSformer(CONFIG).eval()
    x = torch.randn(2, 36, 3)
    shifted = x.clone()
    shifted[:, -1] += 10
    torch.testing.assert_close(
        model.enc_embedding(x, None)[:, :-1], model.enc_embedding(shifted, None)[:, :-1]
    )


@pytest.mark.parametrize("independent", [True, False])
def test_timemixer_keeps_markers_and_normalization_local(independent):
    model = baselines.TimeMixer(
        replace(CONFIG, channel_independence=independent)
    ).eval()
    x = torch.randn(2, 36, 3)
    marks = torch.randn(2, 36, 4)
    together = model(x, past_features=marks)
    separate = torch.cat(
        [
            model(a, past_features=b)
            for a, b in zip(x.split(1), marks.split(1), strict=True)
        ]
    )
    torch.testing.assert_close(together, separate, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_constant_single_channel_window(cls):
    cfg = replace(CONFIG, enc_in=1, n_heads=1)
    result = cls(cfg).eval()(torch.ones(1, 36, 1))
    assert result.shape == (1, 7, 1)
    assert result.isfinite().all()


def test_fedformer_preserves_frequency_basis_on_restore():
    cfg = replace(CONFIG, seq_len=96)
    first = baselines.FEDformer(cfg).eval()
    second = baselines.FEDformer(cfg).eval()
    assert any(key.endswith("query_modes") for key in first.state_dict())
    second.load_state_dict(first.state_dict(), strict=True)
    x = torch.randn(2, 96, 3)
    torch.testing.assert_close(second(x), first(x))


def test_tft_uses_static_and_known_inputs():
    model = baselines.TemporalFusionTransformer(
        replace(CONFIG, static_indices=(2,))
    ).eval()
    past = torch.randn(2, 36, 4)
    future = torch.randn(2, 7, 4, requires_grad=True)
    x = torch.randn(2, 36, 3)
    x[:, :, 2] = 2
    y = model(x, past_features=past, future_features=future)
    y[:, 0, :2].sum().backward()
    assert future.grad[:, 0].abs().sum() > 0
    assert future.grad[:, 1:].count_nonzero() == 0
    x[:, :, 2] = 5
    assert not torch.allclose(
        y[..., :2], model(x, past_features=past, future_features=future)[..., :2]
    )


def test_tide_decoder_receives_gradients_even_with_one_target():
    model = baselines.TiDE(replace(CONFIG, enc_in=1, pred_len=1))
    model(torch.randn(4, 36, 1)).sum().backward()
    assert model.temporal_decoder.skip.weight.grad.abs().sum() > 0


def test_tft_direct_quantile_head():
    model = baselines.TemporalFusionTransformer(
        CONFIG, quantiles=(0.1, 0.5, 0.9)
    ).eval()
    x = torch.randn(2, 36, 3)
    y = model(x)
    assert y.shape == (2, 7, 3, 3)
    shift = torch.tensor([1.0, 2.0, -3.0])
    torch.testing.assert_close(
        model(x + shift), y + shift[:, None], atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError, match="quantiles"):
        baselines.TemporalFusionTransformer(CONFIG, quantiles=(0.8, 0.1))


def test_wrapper_registers_factors_before_training():
    class Head(torch.nn.Module):
        def forward(self, x, *, tau, delta):
            assert delta.shape == x.shape[:2]
            return (x * tau.unsqueeze(-1) + delta.unsqueeze(-1))[:, -CONFIG.pred_len :]

    model = baselines.NonStationaryWrapper(Head(), CONFIG)
    params = list(model.parameters())
    x = torch.randn(2, 36, 3)
    model(x).square().mean().backward()
    assert len(params) == len(list(model.parameters()))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
    with pytest.raises(TypeError, match="tau"):
        baselines.NonStationaryWrapper(torch.nn.Identity(), CONFIG)(x)
