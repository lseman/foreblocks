"""Check one trusted authors' checkout per process. See README.md."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from foreblocks.models.baselines import (
    NBEATS,
    SOFTS,
    ModernTCN,
    NBEATSInterpretable,
    NBEATSx,
)


def check_basis(kind, h):
    n = 17
    x = torch.randn(3, n, requires_grad=True)
    history = torch.randn(3, n, 2, requires_grad=True)
    future = torch.randn(3, h, 2, requires_grad=True)
    inputs = [x]
    if kind == "NBEATSx":
        from src.nbeats import nbeats_model as ref

        inputs.extend([history, future])

        def block(width, basis):
            return ref.NBeatsBlock(
                n, 0, 0, width, basis, 4, [16] * 4, None, None, False, 0, "relu"
            )
    else:
        from models import nbeats as ref

        def block(width, basis):
            return ref.NBeatsBlock(n, width, basis, 4, 16)

    for option in (False, True):
        # Only the upstream basis constructors need NumPy's removed float alias.
        with patch.object(np, "float", float, create=True):
            trend = block(6, ref.TrendBasis(2, n, h))
            season = block(4 * (h - 1), ref.SeasonalityBasis(2, n, h))
        if kind == "NBEATSx":
            basis = (
                ref.ExogenousBasisTCN(4, 2)
                if option
                else ref.ExogenousBasisInterpretable()
            )
            original = ref.NBeats(
                nn.ModuleList([trend, season, block(8 if option else 4, basis)])
            )
            local = NBEATSx(
                n,
                h,
                2,
                exog_mode="tcn" if option else "linear",
                n_filters=4,
                n_harmonics=2,
                hidden_size=16,
            )
            for model, target in zip(
                [*local.trend_stack, *local.season_stack, *local.exog_stack],
                original.blocks,
                strict=True,
            ):
                target.layers.load_state_dict(model.layers.state_dict())
            if option:
                for layer, target in zip(
                    local.exog_stack[0].encoder, basis.tcn.network, strict=True
                ):
                    for conv, source in zip(
                        layer.convs, (target.conv1, target.conv2), strict=True
                    ):
                        conv.load_state_dict(source.state_dict())
                    if target.downsample is not None:
                        layer.skip.load_state_dict(target.downsample.state_dict())
            expected = original(x, history.mT, torch.ones_like(x), future.mT, None)
        else:
            if option:
                blocks = [trend] * 3 + [season] * 3
                local = NBEATSInterpretable(n, h, n_harmonics=2, hidden_size=16)
            else:
                blocks = [block(n + h, ref.GenericBasis(n, h)) for _ in range(3)]
                local = NBEATS(n, h, n_blocks=3, hidden_size=16)
            original = ref.NBeats(nn.ModuleList(blocks))
            trainable = (p for p in original.parameters() if p.requires_grad)
            with torch.no_grad():
                for src, dst in zip(local.parameters(), trainable, strict=True):
                    dst.copy_(src)
            expected = original(x, torch.ones_like(x))
        actual = local(*inputs)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(actual)
        for a, b in zip(
            torch.autograd.grad(actual, inputs, probe, allow_unused=True),
            torch.autograd.grad(expected, inputs, probe, allow_unused=True),
            strict=True,
        ):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        print(type(local).__name__, h, option, "matched")


def check_window(kind):
    if kind == "modern":
        from models.ModernTCN import ModernTCN as Reference
    else:
        from models.SOFTS import Model as Reference
    for h in (24, 96):
        for training in (False, True):
            for opt in (False, True):
                c = 3
                x = torch.randn(2, 96, c, dtype=torch.double, requires_grad=True)
                x_ref = x.detach().clone().requires_grad_()
                if kind == "modern":
                    k = 5 if opt else None
                    ref = Reference(
                        8,
                        4,
                        1,
                        2,
                        2,
                        [2],
                        [51],
                        [k],
                        [8] * 4,
                        [8] * 4,
                        c,
                        backbone_dropout=0.3,
                        head_dropout=0.1,
                        use_multi_scale=False,
                        affine=False,
                        freq="h",
                        seq_len=96,
                        c_in=c,
                        target_window=h,
                    )
                    test = ModernTCN(
                        96,
                        h,
                        c,
                        width=8,
                        depth=2,
                        ffn_ratio=2,
                        small_kernel=k,
                        head_dropout=0.1,
                    )
                    refs = [ref.downsample_layers[0], ref.stages[0], ref.head]
                    params = [p for m in refs for p in m.parameters()]
                    for a, b in zip(test.parameters(), params, strict=True):
                        with torch.no_grad():
                            a.copy_(b)

                    def run_ref():
                        return ref(x_ref.mT).mT

                    def run_test():
                        return test(x)
                else:
                    ref = Reference(
                        SimpleNamespace(
                            seq_len=96,
                            pred_len=h,
                            d_model=8,
                            d_core=4,
                            d_ff=17,
                            dropout=0.2,
                            use_norm=opt,
                            activation="gelu",
                            e_layers=2,
                        )
                    )
                    test = SOFTS(
                        96,
                        h,
                        c,
                        hidden=8,
                        core_dim=4,
                        d_ff=17,
                        dropout=0.2,
                        use_norm=opt,
                    )
                    test.load_state_dict(ref.state_dict())
                    params = list(ref.parameters())
                    marks = torch.randn(2, 96, 4, dtype=torch.double) if opt else None

                    def run_ref():
                        return ref(x_ref, marks, None, None)

                    def run_test():
                        return test(x, past_features=marks)

                if kind == "softs" and opt:
                    x_ref.requires_grad_(False)
                test.train(training).double()
                ref.train(training).double()
                torch.manual_seed(111)
                y = run_test()
                torch.manual_seed(111)
                z = run_ref()
                torch.testing.assert_close(y, z, atol=1e-10, rtol=1e-10)
                probe = torch.randn_like(y)
                y.backward(probe)
                z.backward(probe)
                if x_ref.requires_grad:
                    torch.testing.assert_close(
                        x.grad, x_ref.grad, atol=1e-10, rtol=1e-10
                    )
                for a, b in zip(test.parameters(), params, strict=True):
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-10, rtol=1e-10)
                print(kind, h, training, opt, "matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("NBEATS", "NBEATSx", "modern", "softs"))
    source = parser.parse_args().source
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if source in ("modern", "softs"):
        check_window(source)
    else:
        for horizon in (7, 24):
            check_basis(source, horizon)
