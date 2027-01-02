"""Exploratory 2026 benchmark. Run from revision3, one quarter and seed per process."""

import copy
import sys
from pathlib import Path
import pandas as pd
import torch
from torch import nn


class PatchForecast(nn.Module):
    def __init__(self, multi=True, width=24):
        super().__init__()
        self.scales = (1, 2, 4, 8, 24) if multi else (1,)
        self.patch = nn.ModuleList(
            nn.Conv1d(1, width, 7, stride=7) for _ in self.scales
        )
        self.pos = nn.Parameter(torch.randn(1, 24 if not multi else 16, width) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            width,
            4,
            48,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.gate = nn.Linear(width, 1)
        self.head = nn.Linear(width, 5)
        self.linear = nn.Linear(49, 5, bias=False)
        for layer in (self.head, self.linear):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, z):
        tokens = []
        for r, conv in zip(self.scales, self.patch):
            count = 168 if len(self.scales) == 1 else min(28, 168 // r)
            pooled = x[:, -count * r :].reshape(len(x), count, r).sum(-1) / r**0.5
            tokens.append(conv(pooled[:, None]).transpose(1, 2))
        h = self.encoder(torch.cat(tokens, 1) + self.pos)
        return self.linear(z) + self.head((self.gate(h).softmax(1) * h).sum(1))


def windows(o, i, start, stop, scale, *, raw=False):
    level = o["level"][:, i].float()
    t = torch.where(o["ok"][i, start:stop])[0] + start
    w = level.unfold(0, 174, 1)[t - 168]
    x = w[:, :169].diff(dim=1) / scale
    z = (w[:, 119:168] - w[:, 168:169]) / scale
    y = (w[:, 169:] - w[:, 168:169]) / scale
    if raw:
        # Archive Y stores raw future levels minus the guarded origin, in site SDs.
        y = o["Y"][i, t].double() * o["sd"][i].double() / scale
    valid = torch.isfinite(w).all(1) & (
        o["X"][:, i, 5].unfold(0, 174, 1)[t - 168].sum(1) == 0
    )
    return x[valid].clamp(-10, 10), z[valid].clamp(-30, 30), y[valid]


def fit(model, data, steps, seed):
    model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(data[0]), (64,), generator=rng)
        x, z, y = (d[idx] for d in data)
        loss = nn.functional.smooth_l1_loss(model(x, z), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


@torch.no_grad()
def errors(model, parts, *, return_weights=False):
    def residual(x, z, y):
        pred = (
            0
            if model is None
            else torch.cat([model(a, b) for a, b in zip(x.split(256), z.split(256))])
        )
        return z.double(), (y - pred).double()

    (f, y), (v, u), (t, w) = map(lambda a: residual(*a), parts)
    gram = f.T @ f
    eye = torch.eye(f.shape[1], dtype=torch.double) * gram.diag().mean().clamp_min(1e-8)
    candidates = [torch.zeros(f.shape[1], 5, dtype=torch.double)] + [
        torch.linalg.solve(gram + l * eye, f.T @ y)
        for l in (0.0001, 0.001, 0.01, 0.1, 1, 10, 100)
    ]
    best = min(candidates, key=lambda b: ((u - v @ b) ** 2).mean())
    if return_weights:
        return best
    return u - v @ best, w - t @ best


def score(model, parts, blend=False):
    val, test = errors(model, parts)
    if blend and model is not None:
        baseline, ref = errors(None, parts)
        diff = baseline - val
        weight = ((baseline * diff).sum() / diff.square().sum().clamp_min(1e-12)).clamp(
            0, 1
        )
        test = ref + weight * (test - ref)
    return test.square().mean().item()


def run(month, seed, blend=False):
    assert month in ("01", "04", "07", "10")
    o = torch.load(f"cache/A2026-{month}-01.pt", map_location="cpu", weights_only=False)
    ns, nf, n = (o[k] for k in ("ns", "nf", "n"))
    ids = torch.where(o["keep"])[0].tolist()
    ids = sorted(ids, key=lambda i: o["names"][i])
    targets = ids[:: len(ids) // 8][:8]
    donors = [i for i in ids if i not in targets][:20]

    def scale(i, a, b):
        return o["level"][a:b, i].float().diff().std().clamp_min(1e-6)

    pool = [windows(o, i, 168, nf - 5, scale(i, 0, nf)) for i in donors]
    data = tuple(torch.cat(d) for d in zip(*pool))
    models = {}
    for label in ("multi", "single"):
        torch.manual_seed(seed)
        base = PatchForecast(label == "multi")
        models[label] = (base, fit(base, data, 300, seed))
    rows = []
    for i in targets:
        s = scale(i, ns - 720, ns - 180)
        parts = [
            windows(o, i, a, b, s)
            for a, b in (
                (ns - 720 + 168, ns - 180 - 5),
                (ns - 180, ns - 5),
                (ns - 1, n - 5),
            )
        ]
        if min(len(p[0]) for p in parts) < 60:
            continue
        row = dict(month=month, seed=seed, site=o["names"][i], ridge=score(None, parts))
        for label, pair in models.items():
            for arm, initial in zip(("scratch", "transfer"), pair):
                row[label + "_" + arm] = score(
                    fit(initial, parts[0], 50, seed + 1), parts, blend
                )
        rows.append(row)
        print(row["site"], flush=True)
    df = pd.DataFrame(rows)
    if not len(df) or not torch.isfinite(torch.tensor(df.iloc[:, 3:].values)).all():
        raise ValueError("Invalid pilot panel")
    prefix = "blend" if blend else "dev"
    df.to_csv(Path("../outputs") / f"{prefix}_{month}_{seed}.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[-2], int(sys.argv[-1]), "--blend" in sys.argv)
