"""Compare the periodic baselines and MultiPatchFormer against trusted checkouts."""

import argparse
from importlib import import_module
from types import SimpleNamespace

import torch

from foreblocks.models import baselines


def patch_parameters(local, reference):
    """Pair only layers used by the THUML forecast, skipping aliases and the unused remap."""
    for i, scale in enumerate(local.scales, 1):
        yield scale[1], getattr(reference, f"embedding_patch_{i}")
    yield local.embedding_channel, reference.embedding_channel
    for i, head in enumerate(local.heads, 1):
        yield head, getattr(reference, f"out_linear_{i}")
    for ours, theirs in zip(
        [*local.temporal, local.channel],
        [*reference.encoder_list, reference.encoder_list_ch[0]],
        strict=True,
    ):
        if ours.conv is not None:
            yield ours.conv, theirs.conv
        yield ours.attention, theirs.MHA
        yield ours.ff[0], theirs.feedforward.linear_1
        yield ours.ff[2], theirs.feedforward.linear_2
        yield ours.norm1, theirs.layerNormal_1
        yield ours.norm2, theirs.layerNormal_2


def parameters(name, local, ref, cfg):
    if name == "MultiPatchFormer":
        for ours, theirs in patch_parameters(local, ref):
            yield from zip(ours.parameters(), theirs.parameters(), strict=True)
    elif name == "GTR":
        yield local.cycle, ref.Q
        yield from zip(
            local.query.parameters(), ref.GTR.linear.parameters(), strict=True
        )
        if cfg.individual:
            for i, conv in enumerate(ref.GTR.ds_convs):
                yield local.fusion.weight[i : i + 1], conv.weight
        else:
            yield local.fusion.weight, ref.GTR.conv2d.weight
        for key in ("input_proj", "model", "output_proj"):
            yield from zip(
                getattr(local, key).parameters(),
                getattr(ref, key).parameters(),
                strict=True,
            )
    else:
        yield from zip(local.parameters(), ref.parameters(), strict=True)


def verify(name, horizon, option, training):
    torch.manual_seed(26)
    length = 92 if name in ("CycleNet", "TQNet", "GTR") else 96
    cfg = baselines.ForecastConfig(
        length,
        horizon,
        3,
        d_model=16,
        d_ff=32,
        e_layers=2,
        dropout=0.1,
        use_norm=option,
    )
    source = SimpleNamespace(
        **vars(cfg),
        cycle=24,
        period_len=24,
        model_type="mlp" if option else "linear",
        individual=option,
        use_revin=option,
        task_name="long_term_forecast",
    )
    ref = import_module("models." + name).Model(source).train(training)
    kwargs = {}
    if name in ("SparseTSF", "CycleNet"):
        kwargs["model_type"] = source.model_type
    if name == "GTR":
        kwargs["individual"] = option
    local = getattr(baselines, name)(cfg, **kwargs).train(training)
    phase = name in ("CycleNet", "TQNet", "GTR")
    with torch.no_grad():
        if phase:
            table = (
                ref.Q
                if name == "GTR"
                else ref.temporalQuery
                if name == "TQNet"
                else ref.cycleQueue.data
            )
            table.normal_()
        for ours, theirs in parameters(name, local, ref, source):
            ours.copy_(theirs)
    x = torch.randn(3, length, 3, requires_grad=True)
    # THUML's in-place normalization precludes its input gradient.
    raw = x.detach().clone().requires_grad_(name != "MultiPatchFormer")
    args = (torch.tensor([0, 11, 23]),) if phase else ()
    torch.manual_seed(11)
    expected = (
        ref(raw, None, None, None) if name == "MultiPatchFormer" else ref(raw, *args)
    )
    torch.manual_seed(11)
    actual = local(x, *args)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    probe = torch.randn_like(actual) / actual.numel()
    actual.backward(probe)
    expected.backward(probe)
    if raw.requires_grad:
        torch.testing.assert_close(x.grad, raw.grad, rtol=1e-5, atol=1e-5)
    assert all(p.grad is not None for p in local.parameters())
    for ours, theirs in parameters(name, local, ref, source):
        if name == "GTR" and option and theirs.ndim == 4:
            continue
        torch.testing.assert_close(ours.grad, theirs.grad, rtol=1e-5, atol=1e-5)
    if name == "GTR" and option:
        torch.testing.assert_close(
            local.fusion.weight.grad,
            torch.cat([conv.weight.grad for conv in ref.GTR.ds_convs]),
            rtol=1e-5,
            atol=1e-5,
        )
    print(name, horizon, option, training, "matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", choices=("SparseTSF", "CycleNet", "TQNet", "GTR", "MultiPatchFormer")
    )
    name = parser.parse_args().model
    torch.set_num_threads(1)
    for horizon in (24, 96):
        for option in [False] if name == "MultiPatchFormer" else [False, True]:
            for training in (False, True):
                verify(name, horizon, option, training)
