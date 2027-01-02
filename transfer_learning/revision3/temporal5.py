"""Historical evaluation of frozen residual Transformer design."""

import copy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import panel
from links import guard
from foreblocks.models.baselines.patch import PatchTST
from foreblocks.models.baselines.base import ForecastConfig
from ridge_moe import ResidualMoE, train
from transformer_dev import errors

torch.set_default_dtype(torch.float32)
ROOT = Path("../outputs/temporal5")
DATES = [str(q.date()) for q in pd.date_range("2011-01-01", "2012-10-01", freq="QS")]


def episode(raw, end, stop, testing):
    # Each episode is self-contained. Guard thresholds and scales use fit hours only.
    raw = raw[end - 720 : stop]
    fit = np.diff(raw[:540])
    fit = fit[np.isfinite(fit)]
    if len(fit) < 270 or fit.std() < 1.0e-6:
        return
    levels = torch.tensor(
        guard(raw, max(1.0, 5 * np.quantile(abs(fit), 0.999))), dtype=torch.float32
    )
    sc = levels[:540].diff()
    sc = sc[sc.isfinite()].std()
    if not sc.isfinite() or sc < 1e-6:
        return

    def blocks(a, b, measured=False):
        w = levels.unfold(0, 174, 1)[a - 168 : b - 168]
        valid = w.isfinite().all(1)
        future = (
            torch.tensor(raw, dtype=torch.float64).unfold(0, 174, 1)[
                a - 168 : b - 168, 169:
            ]
            if measured
            else w[:, 169:]
        )
        w = w[valid]
        return (
            (w[:, :169].diff(dim=1) / sc).clamp(-10, 10),
            ((w[:, 119:168] - w[:, 168:169]) / sc).clamp(-30, 30),
            (future[valid] - w[:, 168:169]) / sc,
        )

    parts = [blocks(168, 535), blocks(540, 715), blocks(719, len(raw) - 5, testing)]
    if min(len(a[0]) for a in parts) < 60 or (testing and len(parts[-1][0]) < 300):
        return
    weights = errors(None, parts, return_weights=True)

    def inputs(part):
        x, z, y = part
        ridge = z.double() @ weights
        vol = x.square().mean(1, keepdim=True).sqrt().clamp_min(0.05)
        return x / vol, ridge.float() / vol, (y - ridge) / vol, vol, sc

    return inputs(parts[1]), inputs(parts[2])


def patch_input(x):
    # Reconstruct relative levels with the same clipped, normalized changes.
    z = x.cumsum(1)
    return (z - z[:, -1:]).unsqueeze(-1)


def fit_patch(pool, seed, steps):
    torch.manual_seed(seed)
    net = PatchTST(
        ForecastConfig(
            seq_len=168,
            pred_len=5,
            enc_in=1,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            patch_len=16,
            stride=8,
            dropout=0.0,
        )
    ).cuda()
    x, r, e = [torch.cat(d).float().cuda() for d in list(zip(*pool))[:3]]
    y = r + e
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        ix = torch.randint(len(x), (256,), device="cuda", generator=rng)
        sign = torch.randint(2, (256, 1), device="cuda", generator=rng) * 2 - 1
        pred = net(patch_input(x[ix] * sign)).squeeze(-1)
        loss = nn.functional.smooth_l1_loss(pred, y[ix] * sign, beta=2.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net.eval()


def adapt(base, part, seed):
    model = copy.deepcopy(base).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
    x, r, e = [t.float().cuda() for t in part[:3]]
    rng = torch.Generator(device="cuda").manual_seed(seed + 700)
    for _ in range(12):
        ix = torch.randint(len(x), (64,), device="cuda", generator=rng)
        sign = torch.randint(2, (64, 1), device="cuda", generator=rng) * 2 - 1
        loss = nn.functional.smooth_l1_loss(
            model(x[ix] * sign, r[ix] * sign), e[ix] * sign, beta=2.0
        )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()


@torch.no_grad()
def score(part, models, patch):
    x, r, e, vol, sc = part
    x, r = x.cuda(), r.cuda()

    def mse(delta):
        return float(((e - delta) * vol * sc).square().mean())

    out = dict(origins=len(x), ridge=mse(0))
    for name, model in models.items():
        out[name] = mse(((model(x, r) - model(-x, -r)) / 2).cpu())
    z = patch_input(x)
    pred = (patch(z) - patch(-z)).squeeze(-1) / 2
    out["patch"] = mse((pred - r).cpu())
    return out


def data(q):
    panel.DATA = Path("archive")
    date = pd.Timestamp(q)
    months = pd.date_range(date - pd.DateOffset(months=12), periods=15, freq="MS")
    df = panel.load([(d.year, d.month) for d in months])[0]["vol"]
    ns = int((df.index <= date).sum())
    nf = int((df.index <= date - pd.DateOffset(months=2)).sum())
    pool = []
    donors = []
    tests = {}
    for site in sorted(df.columns):
        raw = df[site].to_numpy(dtype=float)
        if len(donors) < 20:
            episodes = [
                p[1]
                for j in range(720, nf - 719, 720)
                if (p := episode(raw, j, j + 720, False)) is not None
            ]
            if episodes:
                pool.extend(episodes)
                donors.append(site)
                continue
        test = episode(raw, ns, len(raw), True)
        if test is not None:
            tests[site] = test
    if len(donors) != 20 or not tests or set(tests) & set(donors):
        raise ValueError(q)
    return pool, donors, tests


def run(q):
    assert q in DATES
    pool, donors, tests = data(q)
    print(q, len(pool), len(tests), flush=True)
    (ROOT / f"donors_{q}.txt").write_text("\n".join(donors))
    for seed in (1, 2, 3):
        dst = ROOT / f"{q}_{seed}.csv"
        if dst.exists():
            continue
        pretrained = train(pool, seed, "plain", 1200)
        patch = fit_patch(pool, seed, 1200)
        torch.manual_seed(seed)
        scratch = ResidualMoE(mixture=False).cuda()
        rows = []
        for site, (val, test) in tests.items():
            models = dict(
                frozen=pretrained,
                adapted=adapt(pretrained, val, seed),
                scratch=adapt(scratch, val, seed),
            )
            result = score(test, models, patch)
            rows.append(dict(q=q, seed=seed, site=site, **result))
        pd.DataFrame(rows).to_csv(dst.with_suffix(".tmp"), index=False)
        dst.with_suffix(".tmp").replace(dst)
        print(q, seed, "complete", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
