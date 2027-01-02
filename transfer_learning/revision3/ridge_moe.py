"""Development only. Learn post-ridge errors on earlier donor forecasting episodes."""

import argparse
from pathlib import Path
import torch
import pandas as pd
from torch import nn
from transformer_dev import windows, errors


class ResidualMoE(nn.Module):
    def __init__(self, width=32, attention=True, mixture=True):
        super().__init__()
        self.mixture = mixture
        self.daily = nn.Linear(24, width)
        self.recent = nn.Linear(6, width)
        self.query = nn.Linear(5 + 6, width)
        self.pos = nn.Parameter(0.03 * torch.randn(1, 12, width))
        self.encoder = (
            nn.TransformerEncoderLayer(
                width,
                4,
                64,
                dropout=0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            if attention
            else nn.Sequential(
                nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
            )
        )
        self.norm = nn.LayerNorm(width)
        self.router = nn.Linear(width, 4)
        self.experts = nn.Sequential(
            nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 15 if mixture else 5)
        )
        nn.init.zeros_(self.experts[-1].weight)
        nn.init.zeros_(self.experts[-1].bias)

    def forward(self, x, ridge):
        days = self.daily(x.reshape(-1, 7, 24))
        recent = self.recent(x[:, -24:].reshape(-1, 4, 6))
        q = self.query(torch.cat([x[:, -6:], ridge], 1))
        tokens = torch.cat([days, recent, q[:, None]], 1) + self.pos
        h = self.norm(self.encoder(tokens)[:, -1])
        if not self.mixture:
            return self.experts(h)
        # The fourth route has zero residual, leaving the local forecast intact.
        weights = self.router(h).softmax(-1)[:, :3]
        return (weights[:, :, None] * self.experts(h).reshape(-1, 3, 5)).sum(1)


def episode(o, i, end, stop, raw=False):
    scale = o["level"][end - 720 : end - 180, i].float().diff().std().clamp_min(1e-6)
    parts = [
        windows(o, i, a, b, scale, raw=raw and b == stop - 5)
        for a, b in (
            (end - 720 + 168, end - 185),
            (end - 180, end - 5),
            (end - 1, stop - 5),
        )
    ]
    if min(len(p[0]) for p in parts) < 60:
        return
    x, z, y = parts[-1]
    weights = errors(None, parts, return_weights=True)
    forecast = z.double() @ weights
    err = y.double() - forecast
    ridge = forecast.float()
    vol = x.square().mean(1, keepdim=True).sqrt().clamp_min(0.05)
    return x / vol, ridge / vol, err / vol, vol, scale


def train(pool, seed, name, steps):
    torch.manual_seed(seed)
    model = ResidualMoE(attention=name != "local", mixture=name != "plain").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    x, r, y = [torch.cat(d).float().cuda() for d in list(zip(*pool))[:3]]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    for _ in range(steps):
        ix = torch.randint(len(x), (256,), generator=rng, device="cuda")
        sign = torch.randint(2, (256, 1), generator=rng, device="cuda") * 2 - 1
        pred = model(x[ix] * sign, r[ix] * sign)
        loss = nn.functional.smooth_l1_loss(pred, y[ix] * sign, beta=2.0)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def evaluate(models, part):
    x, r, e, vol, scale = part
    x, r = x.cuda(), r.cuda()
    mse = lambda a: (a * vol).square().mean().item()
    row = dict(ridge=mse(e), scale=float(scale), origins=len(x))
    for name, model in models.items():
        delta = ((model(x, r) - model(-x, -r)) / 2).cpu()
        row[name] = mse(e - delta)
        row[name + "_half"] = mse(e - 0.5 * delta)
    return row


def run(args):
    if args.raw and not args.expand:
        raise ValueError("Raw sensitivity requires --expand")
    m = args.month
    o = torch.load(f"cache/A2026-{m}-01.pt", map_location="cpu", weights_only=False)
    ids = sorted(torch.where(o["keep"])[0].tolist(), key=lambda i: o["names"][i])
    pilot = ids[:: len(ids) // 8][:8]
    donors = [i for i in ids if i not in pilot][:20]
    targets = pilot if not args.expand else [i for i in ids if i not in donors + pilot]
    pool = (
        []
        if args.expand
        else [
            p
            for i in donors
            for end in range(720, o["nf"] - 719, 720)
            if (p := episode(o, i, end, end + 720)) is not None
        ]
    )
    tests = {
        i: p
        for i in targets
        if (p := episode(o, i, o["ns"], o["n"], raw=args.raw)) is not None
    }
    print(m, len(pool), len(tests), flush=True)
    root = Path("../outputs/moe")
    root.mkdir(exist_ok=True)
    for seed in (1, 2, 3):
        models = {}
        for name in ("attention", "local", "plain"):
            path = root / f"{m}_{seed}_{name}.pt"
            if args.expand:
                model = ResidualMoE(attention=name != "local", mixture=name != "plain")
                model.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                models[name] = model.cuda().eval()
            else:
                models[name] = train(pool, seed, name, args.steps)
                torch.save(models[name].state_dict(), path)
        rows = [
            dict(month=m, seed=seed, site=o["names"][i], **evaluate(models, p))
            for i, p in tests.items()
        ]
        df = pd.DataFrame(rows)
        print(
            m,
            seed,
            df[["attention", "attention_half", "local"]]
            .div(df.ridge, axis=0)
            .median()
            .to_dict(),
            flush=True,
        )
        tag = "raw" if args.raw else ("expand" if args.expand else "pilot")
        df.to_csv(root / f"{tag}_{m}_{seed}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("month", choices=["01", "04", "07", "10"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--raw", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args())
