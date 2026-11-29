"""Measure end-to-end CPU fit and prediction through the Python APIs.

Run with the built foreforest module on PYTHONPATH. Use --compare to include
XGBoost, LightGBM and CatBoost. Multiclass ForeTree uses K-1 trees per round.
"""

import argparse
import statistics
import time

import numpy as np
import foreforest as ff


def dataset(args):
    rng = np.random.default_rng(args.seed)
    x = rng.normal(size=(args.rows + args.test_rows, args.features))
    if args.task == "multiclass":
        scores = x @ rng.normal(size=(args.features, args.classes))
        scores += rng.normal(size=scores.shape)
        labels = scores.argmax(axis=1)
    else:
        signal = x[:, 0] + np.sin(x[:, 1]) * x[:, 2] + rng.normal(scale=0.25, size=len(x))
        labels = signal if args.task == "regression" else (signal > 0).astype(int)
    if args.missing:
        x[rng.random(x.shape) < args.missing] = np.nan
    return x[:args.rows], labels[:args.rows], x[args.rows:], labels[args.rows:]


def estimators(args):
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.GBDT
    cfg.device = ff.Device.CPU
    cfg.num_classes = args.classes if args.task == "multiclass" else 1
    cfg.n_estimators = args.rounds * max(1, cfg.num_classes - 1)
    if args.task == "binary":
        cfg.objective = ff.Objective.BinaryLogloss
    cfg.threads = args.threads
    cfg.learning_rate = 0.1
    cfg.tree_cfg.max_depth = args.depth
    cfg.tree_cfg.max_leaves = 2**args.depth
    yield "ForeTree", lambda: ff.ForeForest(cfg)

    if args.compare:
        from catboost import CatBoostClassifier, CatBoostRegressor
        from lightgbm import LGBMClassifier, LGBMRegressor
        from xgboost import XGBClassifier, XGBRegressor

        regression = args.task == "regression"
        lgb = LGBMRegressor if regression else LGBMClassifier
        xgb = XGBRegressor if regression else XGBClassifier
        cat = CatBoostRegressor if regression else CatBoostClassifier
        common = dict(n_estimators=args.rounds, learning_rate=0.1, max_depth=args.depth, n_jobs=args.threads)
        yield "LightGBM", lambda: lgb(**common, num_leaves=2**args.depth, verbosity=-1)
        yield "XGBoost", lambda: xgb(**common, tree_method="hist")
        yield "CatBoost", lambda: cat(iterations=args.rounds, depth=args.depth, learning_rate=0.1,
                                      thread_count=args.threads, verbose=False, allow_writing_files=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--task", choices=["multiclass", "binary", "regression"], default="multiclass")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--test-rows", type=int, default=5000)
    parser.add_argument("--features", type=int, default=12)
    parser.add_argument("--classes", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--missing", type=float, default=0.)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--save-predictions")
    args = parser.parse_args()
    if min(args.rows, args.test_rows, args.rounds, args.threads, args.repeats) < 1 or args.features < 3:
        parser.error("use positive sizes and at least three features")
    if not (0 <= args.missing < 1 and 1 <= args.depth <= 16 and args.classes >= 3):
        parser.error("use missing in [0, 1), depth in [1, 16], and at least three multiclass labels")

    train, y, test, target = dataset(args)
    for name, create in estimators(args):
        times = []
        fit_labels = y.astype(float) if name == "ForeTree" else y
        for run in range(args.repeats + 1):
            model = create()
            fit = model.fit_complete if name == "ForeTree" else model.fit
            start = time.perf_counter()
            fit(train, fit_labels)
            if run:
                times.append(time.perf_counter() - start)
        predict = model.predict if name == "ForeTree" or args.task == "regression" else model.predict_proba
        prediction_times = []
        for run in range(args.repeats + 1):
            start = time.perf_counter()
            pred = predict(test)
            if run:
                prediction_times.append(time.perf_counter() - start)
        if args.task == "regression":
            metric, loss = "RMSE", np.sqrt(np.mean((pred - target)**2))
        else:
            if args.task == "binary" and pred.ndim == 1:
                pred = np.column_stack((1. - pred, pred))
            metric, loss = "logloss", -np.log(np.maximum(pred[np.arange(len(target)), target], 1e-15)).mean()
        print(f"{name} median fit {1000 * statistics.median(times):.2f}ms, "
              f"range {1000 * min(times):.2f}–{1000 * max(times):.2f}ms, "
              f"predict {1000 * statistics.median(prediction_times):.2f}ms, held-out {metric} {loss:.6f}", flush=True)
        if args.save_predictions and name == "ForeTree":
            np.save(args.save_predictions, pred)


if __name__ == "__main__":
    main()
