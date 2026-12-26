"""Compare forecasting contracts against an installed THUML checkout."""

import inspect
import random

import numpy as np
import torch
from tslib import EXTRA, OVERLAP, Reference

from foreblocks.models import baselines


def local(name, horizon):
    cls = getattr(
        baselines,
        {
            "Crossformer": "CrossFormer",
            "iTransformer": "ITransformer",
            "Nonstationary_Transformer": "NonStationaryTransformer",
        }.get(name, name),
    )
    options = dict(
        input_len=96,
        pred_len=horizon,
        in_channels=7,
        out_channels=7,
        d_model=32,
        n_heads=4,
        dim_feedforward=64,
        dim_ff=64,
        dropout=0.0,
        n_layers=1,
        n_layers_enc=1,
        n_layers_dec=1,
        label_len=48,
        num_obs_vars=6,
        use_time_encoding=False,
    )
    return cls(
        **{k: v for k, v in options.items() if k in inspect.signature(cls).parameters}
    )


def check(model, horizon, tft=False):
    model.eval()
    x = torch.randn(2, 96, 7, requires_grad=not isinstance(model, Reference))
    y = (
        model({"target": x[:, :, :1], "observed": x[:, :, 1:].unsqueeze(-1)}, {})["y"]
        if tft
        else model(x)
    )
    assert y.shape == (2, horizon, 7), y.shape
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    if x.requires_grad:
        assert x.grad is not None and x.grad.isfinite().all()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)


def match_weights(name, horizon, individual=False):
    ref = Reference(name, horizon).eval()
    upstream = ref.model
    x = torch.randn(2, 96, 7, requires_grad=True)
    if name == "DLinear":
        if individual:
            ref.model = type(upstream)(ref.cfg, individual=True).eval()
            upstream = ref.model
        ours = baselines.DLinear(
            horizon, individual=individual, padding_mode="replicate"
        )
        ours(x)
        with torch.no_grad():
            for kind, layers in (
                ("season", upstream.Linear_Seasonal),
                ("trend", upstream.Linear_Trend),
            ):
                # Randomize both components so equal initial weights cannot hide edge errors.
                for param in layers.parameters():
                    param.normal_(std=0.1)
                for prefix, attr in (("W", "weight"), ("b", "bias")):
                    value = (
                        torch.stack([getattr(layer, attr) for layer in layers])
                        if individual
                        else getattr(layers, attr)
                    )
                    getattr(ours, f"{prefix}_{kind}").copy_(value)
    elif name == "TSMixer":
        ours = baselines.TSMixer(96, horizon, 7, hidden=32, depth=1, variant="tslib")
        ours.blocks.load_state_dict(upstream.model.state_dict())
        ours.head.load_state_dict(upstream.projection.state_dict())
    else:
        ours = baselines.SegRNN(96, horizon, 7, hidden=32)
        ours.embed.load_state_dict(upstream.valueEmbedding.state_dict())
        ours.gru.load_state_dict(upstream.rnn.state_dict())
        ours.readout.load_state_dict(upstream.predict.state_dict())
        with torch.no_grad():
            ours.channel.copy_(upstream.channel_emb)
            ours.position.copy_(upstream.pos_emb)
    expected = ref(x)
    actual = ours.eval()(x)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    probe = torch.randn_like(expected)

    def gradient(y):
        return torch.autograd.grad(y, x, probe)[0]

    torch.testing.assert_close(
        gradient(actual), gradient(expected), atol=1e-5, rtol=1e-5
    )


def main():
    torch.set_num_threads(1)
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    for horizon in (24, 96):
        for name in ("DLinear", "TSMixer", "SegRNN"):
            match_weights(name, horizon)
        match_weights("DLinear", horizon, individual=True)
    print("Matched outputs and input gradients in eight shared-weight cases")
    failed = []
    for name in OVERLAP + EXTRA:
        for implementation in [local, Reference] if name in OVERLAP else [Reference]:
            try:
                for horizon in (24, 96):
                    check(
                        implementation(name, horizon),
                        horizon,
                        implementation is local and name == "TemporalFusionTransformer",
                    )
            except Exception as exc:
                failed.append((name, implementation.__name__, repr(exc)))
    if failed:
        raise RuntimeError(failed)
    print("All forecast shape and gradient checks passed")


if __name__ == "__main__":
    main()
