"""Python-binding regressions for foreforest (skipped unless the module is built).

Run with the build directory on the path, e.g.
    PYTHONPATH=build pytest tests/test_foreforest_python.py
"""

import gc

import numpy as np
import pytest

ff = pytest.importorskip("foreforest")


def _binary_data(n=4000, p=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] + 0.5 * X[:, 1] * X[:, 2] + rng.normal(0, 0.3, n) > 0).astype(np.float64)
    return X, y


def _gbdt(n_estimators=40, cuda=False):
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.GBDT
    cfg.n_estimators = n_estimators
    cfg.objective = ff.Objective.BinaryLogloss
    cfg.enable_cuda_backend = cuda
    return cfg


def _cuda_available():
    try:
        cfg = _gbdt(n_estimators=1)
        cfg.device = ff.Device.CUDA
        X, y = _binary_data(n=200)
        ff.ForeForest(cfg).fit_complete(X, y)
        return True
    except (RuntimeError, ValueError):  # no device / built without CUDA
        return False


def test_returned_arrays_own_their_memory():
    # Arrays used to point at freed C++ vectors: repeated calls and garbage
    # collection changed their contents.
    X, y = _binary_data()
    model = ff.ForeForest(_gbdt())
    model.fit_complete(X, y)
    first = model.predict(X)
    snapshot = first.copy()
    for _ in range(20):
        model.predict(X)
        model.predict_margin(X)
        model.feature_importance_gain()
        gc.collect()
    np.testing.assert_array_equal(first, snapshot)
    np.testing.assert_array_equal(model.predict(X), snapshot)
    assert ((first > 0) & (first < 1)).all()


def test_gbdt_learns_and_cuda_matches_cpu():
    X, y = _binary_data()
    cpu = ff.ForeForest(_gbdt(cuda=False))
    cpu.fit_complete(X, y)
    accuracy = ((cpu.predict(X) > 0.5) == y).mean()
    assert accuracy > 0.9
    if not _cuda_available():
        return
    gpu = ff.ForeForest(_gbdt(cuda=True))
    gpu.fit_complete(X, y)
    # Float32 GPU histograms may flip near-tied splits; predictions stay close.
    assert np.abs(gpu.predict(X) - cpu.predict(X)).mean() < 0.02


def test_isolation_forest_api():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5))
    X[:30] += 6.0
    model = ff.IsolationForest(n_estimators=100, contamination=0.01, random_state=0).fit(X)
    scores = model.anomaly_score(X)
    assert scores.shape == (3000,) and ((scores > 0) & (scores <= 1)).all()
    assert scores[:30].min() > np.median(scores[30:])
    np.testing.assert_allclose(model.score_samples(X), -scores)
    np.testing.assert_allclose(model.decision_function(X), -scores - model.offset)
    labels = model.predict(X)
    assert set(np.unique(labels)) <= {-1, 1}
    assert (labels[:30] == -1).mean() > 0.9
    again = ff.IsolationForest(n_estimators=100, contamination=0.01, random_state=0).fit(X)
    np.testing.assert_array_equal(again.anomaly_score(X), scores)
    extended = ff.IsolationForest(extension_level=-1, random_state=0).fit(X)
    assert extended.anomaly_score(X)[:30].mean() > extended.anomaly_score(X)[30:].mean()
    with pytest.raises(RuntimeError):
        ff.IsolationForest().score_samples(X)


def test_quantized_training_is_deterministic_and_accurate():
    X, y = _binary_data(n=6000)
    exact = ff.ForeForest(_gbdt())
    exact.fit_complete(X, y)
    runs = []
    for _ in range(2):
        cfg = _gbdt()
        cfg.quantized_gradients = True
        model = ff.ForeForest(cfg)
        model.fit_complete(X, y)
        runs.append(model.predict(X))
    np.testing.assert_array_equal(runs[0], runs[1])
    acc_exact = ((exact.predict(X) > 0.5) == y).mean()
    acc_quant = ((runs[0] > 0.5) == y).mean()
    assert acc_quant > acc_exact - 0.01
    cfg = _gbdt(cuda=_cuda_available())
    cfg.quantized_gradients = True
    cfg.quantized_gradient_bits = 4
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y)
    assert ((model.predict(X) > 0.5) == y).mean() > 0.85


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
def test_gpu_training_matches_cpu_and_is_deterministic():
    X, y = _binary_data(n=20000)
    X[np.random.default_rng(1).random(X.shape) < 0.05] = np.nan
    X_valid, y_valid = _binary_data(n=4000, seed=2)

    cpu = ff.ForeForest(_gbdt(n_estimators=60))
    cpu.fit_complete(X, y)

    def gpu_model(**overrides):
        cfg = _gbdt(n_estimators=60)
        cfg.device = ff.Device.CUDA
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return ff.ForeForest(cfg)

    runs = []
    for _ in range(2):
        model = gpu_model()
        model.fit_complete(X, y)
        runs.append(model.predict(X))
    np.testing.assert_array_equal(runs[0], runs[1])
    # Same algorithm, float margins / fixed-point gradients on the device.
    assert np.abs(runs[0] - cpu.predict(X)).mean() < 0.01

    contrib = model.predict_contrib(X[:50])
    np.testing.assert_allclose(contrib.sum(axis=1), model.predict_margin(X[:50]), atol=1e-6)

    stopper = gpu_model(early_stopping_enabled=True, early_stopping_rounds=5, n_estimators=400,
                        learning_rate=0.3)
    stopper.fit_complete(X, y, X_valid, y_valid)
    assert 0 < stopper.best_iteration() <= stopper.size() <= 400

    dart = gpu_model(dart_enabled=True)  # unsupported on GPU: trains on the CPU path
    with pytest.warns(RuntimeWarning, match="DART"):
        dart.fit_complete(X, y)
    assert ((dart.predict(X) > 0.5) == y).mean() > 0.85


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
def test_device_auto_and_gpu_fallback_reporting():
    assert ff.ForeForestConfig().device == ff.Device.Auto
    X, y = _binary_data(n=30000)
    auto = ff.ForeForest(_gbdt(n_estimators=5))
    auto.fit_complete(X, y)
    assert auto.training_backend() == "gpu" and auto.gpu_fallback_reason() == ""

    small = ff.ForeForest(_gbdt(n_estimators=5))
    small.fit_complete(X[:2000], y[:2000])  # too small to benefit: CPU
    assert small.training_backend().startswith("cpu")

    cfg = _gbdt(n_estimators=5)
    cfg.device = ff.Device.CUDA
    cfg.dart_enabled = True
    dart = ff.ForeForest(cfg)
    with pytest.warns(RuntimeWarning, match="DART"):
        dart.fit_complete(X, y)
    assert dart.gpu_fallback_reason() == "DART"

    cfg = _gbdt(n_estimators=5)
    cfg.device = ff.Device.CPU
    cpu = ff.ForeForest(cfg)
    cpu.fit_complete(X, y)
    assert cpu.training_backend().startswith("cpu")


def _multiclass_data(n=6000, p=10, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    score = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.3, n)
    y = np.digitize(score, [-0.5, 0.5]).astype(np.float64)  # classes 0, 1, 2
    return X, y


def _multiclass(n_estimators=120, device=None):
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.GBDT
    cfg.num_classes = 3
    cfg.n_estimators = n_estimators
    if device is not None:
        cfg.device = device
    return cfg


def test_multiclass_probabilities_and_accuracy():
    # Softmax used to ignore the implicit last class: probabilities for it were
    # missing and accuracy collapsed.
    X, y = _multiclass_data()
    X_valid, y_valid = _multiclass_data(n=2000, seed=1)
    model = ff.ForeForest(_multiclass(device=ff.Device.CPU))
    model.fit_complete(X, y)
    proba = model.predict(X_valid)
    assert proba.shape == (len(X_valid), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert (proba.argmax(axis=1) == y_valid).mean() > 0.8
    assert model.predict_margin(X_valid).shape == (len(X_valid), 2)

    cfg = _multiclass(n_estimators=2000, device=ff.Device.CPU)
    cfg.learning_rate = 0.3
    cfg.early_stopping_enabled = True
    cfg.early_stopping_rounds = 5
    stopper = ff.ForeForest(cfg)
    stopper.fit_complete(X, y, X_valid, y_valid)
    assert 0 < stopper.best_iteration() < 2000 and stopper.best_iteration() % 2 == 0


@pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")
def test_gpu_multiclass_and_subsampling_match_cpu():
    X, y = _multiclass_data(n=20000)
    X_valid, y_valid = _multiclass_data(n=4000, seed=1)
    cpu = ff.ForeForest(_multiclass(device=ff.Device.CPU))
    cpu.fit_complete(X, y)
    gpu = ff.ForeForest(_multiclass(device=ff.Device.CUDA))
    gpu.fit_complete(X, y)
    assert gpu.training_backend() == "gpu"
    assert np.abs(gpu.predict(X_valid) - cpu.predict(X_valid)).mean() < 0.01

    cfg = _gbdt(n_estimators=60)
    cfg.device = ff.Device.CUDA
    cfg.gbdt_use_subsample = True
    cfg.gbdt_row_subsample = 0.7
    cfg.colsample_bytree = 0.7
    cfg.colsample_bynode = 0.8
    Xb, yb = _binary_data(n=20000)
    sampled = ff.ForeForest(cfg)
    sampled.fit_complete(Xb, yb)
    assert sampled.training_backend() == "gpu" and sampled.gpu_fallback_reason() == ""
    assert ((sampled.predict(Xb) > 0.5) == yb).mean() > 0.85


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_quantile_stump_fits_residual_quantiles(tau):
    # One split and a full learning-rate step should recover each group's
    # empirical quantile, even when the groups have very different scales.
    X = np.repeat([0., 1.], 101).reshape(-1, 1)
    y = np.r_[np.arange(101.), 200. + 3. * np.arange(101.)]
    cfg = ff.ForeForestConfig()
    cfg.device = ff.Device.CPU
    cfg.mode = ff.Mode.GBDT
    cfg.objective = ff.Objective.QuantileError
    cfg.quantile_tau = tau
    cfg.n_estimators = 1
    cfg.learning_rate = 1.
    cfg.tree_cfg.max_depth = 1
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y, X, y)
    pred = model.predict(X)
    expected = np.quantile(y.reshape(2, 101), tau, axis=1, method="inverted_cdf")
    np.testing.assert_allclose(pred, np.repeat(expected, 101))
    residual = y - pred
    loss = np.maximum(tau * residual, (tau - 1.) * residual).mean()
    np.testing.assert_allclose(model.valid_metric_history(), [loss])


def test_weighted_quantile_intercept():
    X = np.zeros((100, 1))
    y = np.r_[np.zeros(80), np.ones(20)]
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.GBDT
    cfg.device = ff.Device.CPU
    cfg.objective = ff.Objective.QuantileError
    cfg.quantile_tau = 0.5
    cfg.scale_pos_weight = 5.
    cfg.n_estimators = 1
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y)
    np.testing.assert_array_equal(model.predict(X), np.ones(100))


@pytest.mark.parametrize("gamma", [0.5, 2.0])
def test_focal_newton_step_matches_numerical_derivatives(gamma):
    X = np.repeat([0., 1.], 100).reshape(-1, 1)
    y = np.r_[np.zeros(90), np.ones(10), np.zeros(50), np.ones(50)]
    cfg = _gbdt(n_estimators=1)
    cfg.device = ff.Device.CPU
    cfg.objective = ff.Objective.BinaryFocalLoss
    cfg.focal_gamma = gamma
    cfg.learning_rate = 1.
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y, X, y)

    def loss(margin):
        signed = (2. * y - 1.) * margin
        return np.exp(-gamma * np.logaddexp(0., signed)) * np.logaddexp(0., -signed)

    base = np.log(y.mean() / (1. - y.mean()))
    eps = 1e-4
    gradient = (loss(base + eps) - loss(base - eps)) / (2. * eps)
    curvature = (loss(base + eps) + loss(base - eps) - 2. * loss(base)) / eps**2
    steps = -gradient.reshape(2, 100).sum(axis=1) / (
        np.maximum(1e-5, curvature).reshape(2, 100).sum(axis=1) + cfg.tree_cfg.lambda_
    )
    margin = model.predict_margin(X)
    np.testing.assert_allclose(margin, np.repeat(base + steps, 100), atol=1e-6)
    np.testing.assert_allclose(model.predict(X), 1. / (1. + np.exp(-margin)))
    np.testing.assert_allclose(model.valid_metric_history(), [loss(margin).mean()])


def test_zero_gamma_focal_matches_binary_logloss():
    X, y = _binary_data(n=800)
    cfg = _gbdt(n_estimators=8)
    cfg.device = ff.Device.CPU
    logistic = ff.ForeForest(cfg)
    logistic.fit_complete(X, y, X, y)
    cfg.objective = ff.Objective.BinaryFocalLoss
    cfg.focal_gamma = 0.
    focal = ff.ForeForest(cfg)
    focal.fit_complete(X, y, X, y)
    np.testing.assert_array_equal(focal.predict_margin(X), logistic.predict_margin(X))
    np.testing.assert_array_equal(focal.predict(X), logistic.predict(X))
    np.testing.assert_array_equal(focal.valid_metric_history(), logistic.valid_metric_history())


@pytest.mark.parametrize("objective", [ff.Objective.SquaredError, ff.Objective.BinaryLogloss])
def test_multiclass_balances_reference_class_and_reports_logloss(objective):
    counts = [25, 10, 65]
    y = np.repeat(np.arange(3, dtype=float), counts)
    X = np.zeros((len(y), 1))
    cfg = _multiclass(n_estimators=2, device=ff.Device.CPU)
    cfg.objective = objective
    cfg.class_weight = ff.ClassWeight.Balanced
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y, X, y)

    # With a constant feature and equal total weight per class, every
    # class gradient sums to zero apart from floating-point roundoff.
    np.testing.assert_allclose(model.predict_margin(X), 0., atol=1e-12)
    probs = model.predict(X)
    np.testing.assert_allclose(probs, np.full((len(y), 3), 1 / 3), atol=1e-12)
    assert model.eval_metric_name() == "multiclass_logloss"
    np.testing.assert_allclose(model.valid_metric_history(), [-np.log(probs[np.arange(len(y)), y.astype(int)]).mean()])


@pytest.mark.parametrize("label", [-1., 0.5, 3., np.nan])
def test_multiclass_rejects_invalid_train_and_validation_labels(label):
    X, y = _multiclass_data(n=120)
    invalid = y.copy()
    invalid[-1] = label
    model = ff.ForeForest(_multiclass(n_estimators=2, device=ff.Device.CPU))
    with pytest.raises(ValueError, match="class indices"):
        model.fit_complete(X, invalid)
    with pytest.raises(ValueError, match="class indices"):
        model.fit_complete(X, y, X, invalid)


def test_multiclass_starts_with_equal_class_probabilities():
    X, y = _multiclass_data(n=120)
    cfg = _multiclass(n_estimators=0, device=ff.Device.CPU)
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y)
    np.testing.assert_array_equal(model.predict_margin(X), np.zeros((len(y), 2)))
    np.testing.assert_allclose(model.predict(X), np.full((len(y), 3), 1. / 3.))

@pytest.mark.parametrize("classes", [1, 2, 3])
def test_empty_prediction_has_the_same_columns_as_a_nonempty_batch(classes):
    X, y = _binary_data(n=120)
    cfg = _gbdt(n_estimators=2)
    cfg.num_classes = classes
    model = ff.ForeForest(cfg)
    model.fit_complete(X, y)
    for predict in (model.predict, model.predict_margin):
        assert predict(X[:0]).shape == predict(X[:1])[:0].shape
        with pytest.raises(ValueError, match="P mismatch"):
            predict(np.empty((0, X.shape[1] + 1)))


def test_manual_class_weights_match_balancing_on_imbalanced_data():
    counts = np.array([25, 10, 65])
    y = np.repeat(np.arange(3, dtype=float), counts)
    X = np.random.default_rng(5).normal(size=(len(y), 3))
    cfg = _multiclass(n_estimators=8, device=ff.Device.CPU)
    cfg.custom_class_weights = (len(y) / (3 * counts)).tolist()
    manual = ff.ForeForest(cfg)
    manual.fit_complete(X, y)
    cfg.custom_class_weights = []
    unweighted = ff.ForeForest(cfg)
    unweighted.fit_complete(X, y)
    cfg.class_weight = ff.ClassWeight.Balanced
    balanced = ff.ForeForest(cfg)
    balanced.fit_complete(X, y)
    np.testing.assert_array_equal(manual.predict_margin(X), balanced.predict_margin(X))
    assert not np.allclose(manual.predict_margin(X), unweighted.predict_margin(X))


@pytest.mark.parametrize("weights", [[1.], [1., -1.], [np.nan, 1.]])
def test_manual_class_weights_require_a_valid_weight_per_class(weights):
    cfg = _gbdt(n_estimators=1)
    cfg.custom_class_weights = weights
    with pytest.raises(ValueError, match="custom_class_weights"):
        ff.ForeForest(cfg)


@pytest.mark.parametrize("classes", [1, 3])
def test_bagging_oob_holdout_and_reset(classes):
    x, y = _binary_data(n=600, p=4)
    if classes == 3:
        y = np.digitize(x[:, 0], [-0.5, 0.5]).astype(float)
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.Bagging
    cfg.threads = 2
    cfg.num_classes = classes
    cfg.n_estimators = 1
    cfg.rf_bootstrap = False
    cfg.rf_row_subsample = 0.75
    cfg.rf_oob = True
    model = ff.ForeForest(cfg)
    model.fit_complete(x, y)
    votes = model.oob_counts()
    assert votes.sum() == 150
    held = votes == 1
    pred = model.oob_predictions()
    assert np.isnan(pred[~held]).all()
    np.testing.assert_allclose(pred[held], model.predict(x)[held])
    if classes == 1:
        error = ((pred[held] - y[held]) ** 2).mean()
        score = 1 - error / y[held].var()
    else:
        score = (pred[held].argmax(axis=1) == y[held]).mean()
    assert model.oob_score() == pytest.approx(score)
    model.clear()
    assert model.oob_counts().size == model.oob_predictions().size == 0
    assert np.isnan(model.oob_score())


def test_multiclass_bagging_probabilities_and_validation():
    x, _ = _binary_data(n=1500, p=5)
    y = np.digitize(x[:, 0], [-0.5, 0.5]).astype(float)
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.Bagging
    cfg.num_classes = 3
    cfg.threads = 2
    cfg.n_estimators = 16
    cfg.rf_oob = True
    model = ff.ForeForest(cfg)
    model.fit_complete(x[:1200], y[:1200], x[1200:], y[1200:])
    assert model.size() == 48
    assert model.oob_score() > 0.95
    p = model.predict(x[1200:])
    assert (p.argmax(axis=1) == y[1200:]).mean() > 0.95
    margins = model.predict_margin(x[1200:])
    logits = np.column_stack((margins, np.zeros(len(p))))
    exp = np.exp(logits)
    np.testing.assert_allclose(p, exp / exp.sum(axis=1, keepdims=True))
    loss = -np.log(p[np.arange(len(p)), y[1200:].astype(int)]).mean()
    assert model.best_score() == pytest.approx(loss)


def test_oob_without_held_out_rows():
    x, y = _binary_data(n=100)
    cfg = ff.ForeForestConfig()
    cfg.mode = ff.Mode.Bagging
    cfg.rf_oob = True
    cfg.rf_bootstrap = False
    cfg.n_estimators = 2
    model = ff.ForeForest(cfg)
    model.fit_complete(x, y)
    assert not model.oob_counts().any()
    assert np.isnan(model.oob_predictions()).all()
    assert np.isnan(model.oob_score())


@pytest.mark.parametrize("mode", [ff.Mode.Bagging, ff.Mode.GBDT, ff.Mode.FWBoost])
def test_packed_forest_contributions_after_refit(mode):
    cfg = ff.ForeForestConfig()
    cfg.mode = mode
    cfg.n_estimators = 8
    cfg.threads = 2
    cfg.tree_cfg.max_depth = 4
    model = ff.ForeForest(cfg)
    for features in (6, 3):
        x, _ = _binary_data(n=500, p=features)
        y = x[:, 0] + x[:, 1] * x[:, 2]
        model.fit_complete(x, y)
        query = x[:12].copy()
        del x, y
        gc.collect()
        contributions = model.predict_contrib(query)
        assert contributions.shape == (len(query), features + 1)
        np.testing.assert_allclose(contributions.sum(axis=1), model.predict_margin(query), atol=1e-10)
