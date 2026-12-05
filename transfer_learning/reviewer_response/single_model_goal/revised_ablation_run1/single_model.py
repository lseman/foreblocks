"""Train or load one native MSConv model with last-level residual forecasting.

Each model is loaded from one checkpoint. Predictions never average models.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reviewer_response/reproduction"))
import new_api as api  # noqa: E402 -- select the current project API explicitly

np, torch = api.np, api.torch


def build_model(seed=0, *, anchor_last=True, eager=False, device="cuda"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = SimpleNamespace(
        input_size=1,
        output_size=1,
        nhead=4,
        dim_feedforward=256,
        dropout=0.1,
        num_encoder_layers=1,
        num_decoder_layers=1,
        target_len=5,
    )
    model = api.build_model(cfg)
    if anchor_last:
        norm, old = model.head_composer.serial_heads[:2]
        head = api.MultiScaleConvHead(
            1,
            seq_len=50 if eager else None,
            anchor_last=True,
            num_scales=5,
            use_channel_mixer=True,
        )
        head.module._chan_mixer.load_state_dict(old.module._chan_mixer.state_dict())
        model.head_composer = api.HeadComposer(
            [
                api.HeadSpec(norm, name="revin", combine="invert"),
                api.HeadSpec(head, name="msconv", combine="invert"),
            ],
            output_dim=1,
        )
    model.to(device).eval()
    torch.manual_seed(seed + 100_000)
    with torch.no_grad():
        model(torch.zeros(2, 50, 1, device=device))
    return model


def load_model(checkpoint: Path, *, device="cuda"):
    model = build_model(anchor_last=True, eager=True, device=device)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    return model.eval()


def predict(model, windows, *, batch_size=256):
    """One model, [N,50,1] inputs and [N,5,1] outputs, float32 evaluation."""
    x = torch.as_tensor(windows, dtype=torch.float32)
    if (
        x.ndim != 3
        or tuple(x.shape[1:]) != (50, 1)
        or not len(x)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected nonempty finite windows with shape [N,50,1]")
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [model(batch.to(device)).float().cpu() for batch in x.split(batch_size)]
        ).numpy()


def data():
    functions = api.load_notebook_functions(
        json.loads((ROOT / "transfer.ipynb").read_text())
    )
    with (ROOT / "time_series_dict.pkl").open("rb") as f:
        values = pickle.load(f)["S.DO FACÃO"]
    return functions["make_loaders_from_1d"](values, 50, 5, 512)


class BestCheckpoint:
    def __init__(self, x, y):
        self.x, self.y = x, y.numpy()
        self.best = float("inf")
        self.state = None
        self.prediction = None
        self.rows = []

    def on_epoch_end(self, trainer, epoch, logs):
        prediction = predict(trainer.model, self.x)
        loss = float(np.mean((prediction[4:] - self.y[4:]) ** 2))
        self.rows.append(
            dict(epoch=epoch + 1, validation_mse=loss, train_mse=logs["train_loss"])
        )
        if loss < self.best:
            self.best = loss
            self.prediction = prediction
            self.state = {
                k: v.detach().cpu().clone()
                for k, v in trainer.model.state_dict().items()
            }


def train(seed, epochs, out):
    out.mkdir(parents=True, exist_ok=False)
    loader, x, y = data()
    model = build_model(seed)
    trainer = api.Trainer(model=model, auto_track=False)
    ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in ids for p in model.parameters())
    torch.manual_seed(seed + 200_000)
    np.random.seed(seed + 200_000)
    checkpoint = BestCheckpoint(x, y)
    trainer.train(loader, epochs=epochs, callbacks=[checkpoint])
    torch.save(checkpoint.state, out / "model.pt")
    np.savez_compressed(
        out / "predictions.npz", predictions=checkpoint.prediction, targets=y.numpy()
    )
    result = dict(
        seed=seed,
        epochs=epochs,
        best_validation_mse=checkpoint.best,
        best_epoch=min(checkpoint.rows, key=lambda r: r["validation_mse"])["epoch"],
        curve=checkpoint.rows,
        anchor_last=True,
        head_combine="invert",
        seq_len=50,
        source="S.DO FACÃO",
        library=api.foreblocks.__file__,
        ensemble=False,
        evaluation="Previously inspected, boundary-purged saved-array validation; no test or physical-unit claim",
        data_sha256=hashlib.sha256(
            (ROOT / "time_series_dict.pkl").read_bytes()
        ).hexdigest(),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "curve"}, indent=2))


def verify():
    _, x, y = data()
    results = []
    root = HERE / "anchor_run1"
    for phase, seeds in [
        ("confirmation", range(13100, 13105)),
        ("audit", range(14100, 14105)),
    ]:
        for seed in seeds:
            prefix = f"{phase}_anchor_msconv_{seed}"
            model = load_model(root / f"{prefix}.pt")
            actual = predict(model, x)
            with np.load(root / f"{prefix}.npz") as stored:
                expected = stored["predictions"].copy()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            loss = float(np.mean((actual[4:] - y.numpy()[4:]) ** 2))
            results.append(
                dict(
                    phase=phase,
                    seed=seed,
                    mse=loss,
                    checkpoint=str(root / f"{prefix}.pt"),
                )
            )
            print(
                f"Verified one-model checkpoint seed={seed}: MSE={loss:.8f}", flush=True
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
    (root / "native_api_reload_verification.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seed", type=int, default=13100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert str(api.foreblocks.__file__).startswith("/data/dev/foreblocks/src/")
    if args.verify:
        verify()
    else:
        if args.output is None or args.epochs < 1:
            parser.error("Training requires --output and positive --epochs")
        train(args.seed, args.epochs, args.output)


if __name__ == "__main__":
    main()
