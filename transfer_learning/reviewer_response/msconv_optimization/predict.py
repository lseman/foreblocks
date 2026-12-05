"""Load the optimizer-safe MSConv checkpoints using the current project API."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import identity_study as study

api, torch, np = study.api, study.torch, study.np
HERE = Path(__file__).resolve().parent


def load_model(checkpoint: Path, device="cuda"):
    cfg = SimpleNamespace(input_size=1, output_size=1, nhead=4,
        dim_feedforward=256, dropout=.1, num_encoder_layers=1,
        num_decoder_layers=1, target_len=5)
    model = api.build_model(cfg)
    head = next(m for m in model.modules() if isinstance(m,api.MultiScaleConvHead))
    # Length-dependent parameters exist before either optimizer or state loading.
    head.module = api.MultiScaleConvHead(1, seq_len=50, num_scales=5,
                                        use_channel_mixer=True).module
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    return model.to(device).eval()


def predict(checkpoints, windows, device="cuda", batch_size=256, use_amp=False):
    """Average every supplied checkpoint; windows must be [N,50,1]."""
    windows = torch.as_tensor(windows,dtype=torch.float32)
    if windows.ndim!=3 or tuple(windows.shape[1:])!=(50,1) or not torch.isfinite(windows).all():
        raise ValueError("Expected finite windows with shape [N,50,1]")
    if not len(windows) or not checkpoints:
        raise ValueError("Need nonempty windows and checkpoint paths")
    total = None
    for path in checkpoints:
        model = load_model(Path(path),device)
        predictions = []
        with torch.inference_mode():
            for window in windows.split(batch_size):
                # Current ModelEvaluator scores these checkpoints in float32.
                with torch.autocast("cuda",enabled=use_amp and str(device).startswith("cuda")):
                    predictions.append(model(window.to(device)).float().cpu())
        values = torch.cat(predictions)
        total = values if total is None else total+values
        del model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    return (total/len(checkpoints)).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true",help="Check reloaded ensemble against saved validation predictions")
    args = parser.parse_args()
    directory = HERE/"identity_run1"
    paths = [directory/f"confirmation_optimizer_ready_{seed}.pt" for seed in range(3000,3005)]
    if args.verify:
        import pickle
        notebook = json.loads((study.experiment.ROOT/"transfer.ipynb").read_text())
        functions = api.load_notebook_functions(notebook)
        with (study.experiment.ROOT/"time_series_dict.pkl").open("rb") as f:
            values = pickle.load(f)["S.DO FACÃO"]
        _,x,y = functions["make_loaders_from_1d"](values,50,5,512)
        actual = predict(paths,x)
        stored = []
        for seed in range(3000,3005):
            with np.load(directory/f"confirmation_optimizer_ready_{seed}.npz") as archive:
                stored.append(archive["predictions"].copy())
        expected = np.mean(stored,axis=0)
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)
        np.savez_compressed(directory/"optimizer_ready_ensemble.npz",predictions=actual,targets=y.numpy())
        print("Reloaded ensemble validation MSE:",float(np.mean((actual[4:]-y.numpy()[4:])**2)))
    else:
        print("Import predict() and pass the five checkpoint paths with [N,50,1] windows; use --verify for stored validation data.")


if __name__=="__main__":
    main()
