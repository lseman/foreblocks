"""Load matching reference weights, then compare forecasts and parameter gradients.

Run once per trusted checkout. See paper.md for exact revisions and commands.
"""

import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from tslib import Reference

from foreblocks.models import baselines

AUTHORS = ("TimeFilter", "TimeXer", "Informer", "ETSformer", "CrossFormer")
THUML = (
    "TimeXer",
    "TemporalFusionTransformer",
    "NonStationaryTransformer",
    "Autoformer",
    "FEDformer",
    "PatchTST",
    "PAttn",
    "TimeFilter",
    "ITransformer",
    "TimeMixer",
    "TimesNet",
)


def original(name, cfg):
    # The official projects use overlapping top-level package names.
    # Import only one author's project per Python process.
    if name == "TimeFilter":
        from models.TimeFilter import Model

        return Model(
            SimpleNamespace(
                **vars(cfg),
                task_name="long_term_forecast",
                c_out=cfg.enc_in,
                pos=True,
                alpha=0.1,
                top_p=0.5,
            )
        )
    if name == "Informer":
        from models.model import Informer

        return Informer(
            7,
            7,
            7,
            96,
            48,
            cfg.pred_len,
            factor=3,
            d_model=32,
            n_heads=4,
            e_layers=2,
            d_layers=2,
            d_ff=64,
            dropout=0.0,
            embed="timeF",
            device=torch.device("cpu"),
        )
    if name == "CrossFormer":
        from cross_models.cross_former import Crossformer

        return Crossformer(
            7,
            96,
            cfg.pred_len,
            12,
            win_size=2,
            factor=3,
            d_model=32,
            d_ff=64,
            n_heads=4,
            e_layers=2,
            dropout=0.0,
            device=torch.device("cpu"),
        )
    if name == "ETSformer":
        from models.etsformer.model import ETSformer

        return ETSformer(
            SimpleNamespace(
                **vars(cfg), K=cfg.top_k, c_out=7, output_attention=False, std=0.2
            )
        )
    from models.TimeXer import Model

    return Model(
        SimpleNamespace(**vars(cfg), task_name="long_term_forecast", embed="timeF")
    )


def verify(name, horizon, tslib, features="M"):
    np.random.seed(23)
    torch.manual_seed(23)
    cfg = baselines.ForecastConfig(
        96, horizon, 7, d_model=32, d_ff=64, dropout=0.0, features=features
    )
    if tslib:
        cfg = replace(cfg, e_layers=1, d_layers=1, distil=False)
        upstream = {
            "NonStationaryTransformer": "Nonstationary_Transformer",
            "CrossFormer": "Crossformer",
            "ITransformer": "iTransformer",
        }.get(name, name)
        ref = Reference(upstream, horizon).eval()
        model = ref.model
    else:
        model = original(name, cfg).eval()
    ours = getattr(baselines, name)(cfg).eval()
    state = model.state_dict()
    if name == "TemporalFusionTransformer":
        # Per-variable embeddings never receive calendar inputs. Their upstream
        # fixed calendar tables are frozen and have no effect on forecasts.
        state = {k: v for k, v in state.items() if ".temporal_embedding." not in k}
    if name == "FEDformer":
        # Upstream keeps sampled Fourier indices as unsaved Python lists.
        for path, layer in model.named_modules(remove_duplicate=False):
            if hasattr(layer, "index_q"):
                state[path + ".query_modes"] = torch.tensor(layer.index_q)
                state[path + ".key_modes"] = torch.tensor(layer.index_kv)
            elif hasattr(layer, "index"):
                state[path + ".query_modes"] = torch.tensor(layer.index)
    ours.load_state_dict(state, strict=True)
    x = torch.randn(2, 96, 7)
    past = torch.randn(2, 96, 4)
    future = torch.randn(2, horizon, 4)
    kwargs = {}
    torch.manual_seed(21)
    if tslib:
        expected = ref(x)
    elif name == "TimeFilter":
        # Exercise noisy gating and the auxiliary training objective in the authors' model.
        model.train()
        ours.train()
        expected, expected_aux = model(x, ours.relations.float(), is_training=True)
        kwargs = dict(return_aux=True)
    elif name == "CrossFormer":
        expected = model(x)
    elif name == "Informer":
        decoder = torch.cat((x[:, -48:], x.new_zeros(2, horizon, 7)), 1)
        expected = model(x, past, decoder, torch.cat((past[:, -48:], future), 1))
        kwargs = dict(past_features=past, future_features=future)
    else:
        expected = model(x, None, None, None)

    # Replay the query sampling used in ProbSparse attention.
    torch.manual_seed(21)
    actual = ours(x, **kwargs)
    if name == "TimeFilter" and not tslib:
        actual, aux = actual
        torch.testing.assert_close(aux, expected_aux, atol=1e-5, rtol=1e-5)
        (0.05 * aux).backward(retain_graph=True)
        (0.05 * expected_aux).backward(retain_graph=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    probe = torch.randn_like(actual) / actual.numel()
    expected.backward(probe)
    actual.backward(probe)
    params = dict(ours.named_parameters())
    for key, weight in model.named_parameters():
        if key not in params and not weight.requires_grad:
            continue
        torch.testing.assert_close(
            params[key].grad,
            weight.grad,
            atol=1e-5,
            rtol=1e-5,
            msg=lambda msg: f"{key}: {msg}",
        )
    error = (expected - actual).detach().abs().max().item()
    print(
        f"{name} {features} {horizon} steps, max absolute output difference {error:.3g}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=(*AUTHORS, "tslib"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    for horizon in (24, 96):
        if args.source == "tslib":
            for name in THUML:
                verify(name, horizon, True)
        else:
            verify(args.source, horizon, False)
            if args.source == "TimeXer":
                verify(args.source, horizon, False, "MS")


if __name__ == "__main__":
    main()
