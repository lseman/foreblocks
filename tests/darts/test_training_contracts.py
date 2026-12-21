"""Training modules share batching semantics and explicit run configuration."""

from dataclasses import asdict

import pytest
import torch
from torch import nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader, TensorDataset, default_collate

from darts.config import DARTSTrainConfig
from darts.trainer import DARTSTrainer
from darts.training.data import create_bilevel_loaders
from darts.training.training_loop import (
    _run_model_training_epoch,
    _run_validation_epoch,
)


class ForecastProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.alpha = nn.Parameter(torch.zeros(2))
        self.calls = []

    def forward(
        self, x, x_future=None, decoder_targets=None, teacher_forcing_ratio=None
    ):
        self.calls.append((x_future, decoder_targets, teacher_forcing_ratio))
        return x_future * self.weight * self.alpha.softmax(0)[0]


def forecasting_loader():
    return DataLoader(
        TensorDataset(
            torch.randn(10, 4, 2), torch.randn(10, 2, 2), torch.randn(10, 2, 2)
        ),
        batch_size=2,
    )


@pytest.mark.parametrize("metadata_dict", [False, True])
def test_training_and_validation_preserve_covariates_without_label_leakage(
    metadata_dict,
):
    model = ForecastProbe()
    loader = forecasting_loader()
    if metadata_dict:
        loader = DataLoader(loader.dataset, batch_size=2, collate_fn=custom_collate)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    _run_model_training_epoch(
        model=model,
        train_model_loader=loader,
        model_params=list(model.parameters()),
        model_optimizer=optimizer,
        model_scheduler=scheduler,
        scaler=GradScaler(enabled=False),
        loss_fn=nn.MSELoss(),
        gradient_accumulation_steps=2,
        device="cpu",
        use_amp=False,
        verbose=False,
        epoch=0,
    )
    assert len(model.calls) == len(loader)
    assert all(
        future is not None and target is not None for future, target, _ in model.calls
    )
    model.calls.clear()
    _run_validation_epoch(
        model=model,
        val_loader=loader,
        loss_fn=nn.MSELoss(),
        device="cpu",
        use_amp=False,
        verbose=False,
    )
    assert all(
        future is not None and target is None and ratio == 0.0
        for future, target, ratio in model.calls
    )


def custom_collate(batch):
    x, y, future = default_collate(batch)
    return x, y, {"x_future": future}


def test_bilevel_split_preserves_collation_and_seeded_order():
    data = TensorDataset(torch.arange(30), torch.arange(30), torch.arange(30))
    loader = DataLoader(data, batch_size=3, collate_fn=custom_collate)
    first = create_bilevel_loaders(loader, seed=12)
    second = create_bilevel_loaders(loader, seed=12)
    different = create_bilevel_loaders(loader, seed=13)
    for a, b, c in zip(first, second, different):
        assert a.collate_fn is custom_collate
        assert a.persistent_workers == loader.persistent_workers
        assert list(a.sampler) == list(b.sampler)
        # Compare fresh generators because iteration advances generator state.
        assert a.generator.initial_seed() != c.generator.initial_seed()
        assert isinstance(next(iter(a))[2], dict)
    assert list(first[1].dataset.indices) == list(range(21))
    assert list(first[0].dataset.indices) == list(range(21, 30))


def test_bilevel_split_rejects_empty_drop_last_partition():
    loader = DataLoader(TensorDataset(torch.arange(4)), batch_size=3, drop_last=True)
    with pytest.raises(ValueError, match="no batches"):
        create_bilevel_loaders(loader)


def test_complete_search_owns_history_and_does_not_mutate_config():
    model = ForecastProbe()
    trainer = DARTSTrainer(
        input_dim=2, hidden_dims=[4], forecast_horizon=2, seq_length=4, device="cpu"
    )
    config = DARTSTrainConfig(
        epochs=2,
        warmup_epochs=5,
        use_amp=False,
        verbose=False,
        progressive_shrinking=False,
        max_train_batches=1,
        max_val_batches=1,
    )
    before = asdict(config)
    result = trainer.train_darts_model(
        model,
        forecasting_loader(),
        forecasting_loader(),
        train_config=config,
        compute_metrics=False,
    )
    assert asdict(config) == before
    assert trainer.training_history == [result]
    assert len(result["train_losses"]) == 2
    assert torch.isfinite(torch.tensor(result["best_val_loss"]))
    assert all(future is not None for future, _, _ in model.calls)


def test_bilevel_nested_fold_uses_only_eligible_chronological_origins():
    base = TensorDataset(torch.arange(25))
    nested = torch.utils.data.Subset(torch.utils.data.Subset(base, range(24, -1, -1)), range(22))
    sampler = torch.utils.data.SubsetRandomSampler([1, 2, 4, 5, 6, 8, 11, 13, 15, 16])
    arch, weights = create_bilevel_loaders(DataLoader(nested, sampler=sampler, batch_size=2),
                                          forecast_horizon=5, window_stride=2)
    def values(loader):
        return sorted(int(v) for batch, in loader for v in batch)
    assert values(arch) == [20, 22, 23]
    assert values(weights) == [8, 9, 11, 13, 16]


def test_bilevel_irregular_target_ends_and_tied_origins():
    data = TensorDataset(torch.arange(10))
    data.forecast_origins = [3, 0, 1, 2, 5, 6, 8, 8, 9, 10]
    data.target_ends = [8, 1, 2, 4, 6, 7, 9, 9, 11, 12]
    arch, weights = create_bilevel_loaders(DataLoader(data, batch_size=1))
    assert weights.dataset.indices == [1, 2, 3, 4, 5]
    assert arch.dataset.indices == [6, 7, 8, 9]


def test_bilevel_regular_windows_purge_only_overlapping_targets():
    loader = DataLoader(TensorDataset(torch.arange(30)), batch_size=1, shuffle=True)
    arch, weights = create_bilevel_loaders(loader, forecast_horizon=5, window_stride=2)
    assert list(weights.dataset.indices) == list(range(19))
    assert list(arch.dataset.indices) == list(range(21, 30))
    with pytest.raises(ValueError, match="purging"):
        create_bilevel_loaders(loader, forecast_horizon=50)


def test_bilevel_rejects_samplers_with_unknown_fold_membership():
    data = TensorDataset(torch.arange(10))
    sampler = torch.utils.data.WeightedRandomSampler(torch.ones(10), 4)
    with pytest.raises(ValueError, match="sampler"):
        create_bilevel_loaders(DataLoader(data, sampler=sampler, batch_size=2))


def test_promoted_candidate_matches_uninterrupted_training():
    trainer = DARTSTrainer(
        input_dim=2, hidden_dims=[4], forecast_horizon=2, seq_length=4, device="cpu"
    )
    config = DARTSTrainConfig(
        epochs=5,
        warmup_epochs=1,
        patience=10,
        use_amp=False,
        use_swa=False,
        verbose=False,
        progressive_shrinking=False,
        max_train_batches=2,
        max_val_batches=2,
    )
    loader = forecasting_loader()
    uninterrupted = ForecastProbe()
    promoted = ForecastProbe()
    promoted.load_state_dict(uninterrupted.state_dict())

    torch.manual_seed(29)
    expected = trainer.train_darts_model(
        uninterrupted, loader, loader, train_config=config, compute_metrics=False
    )
    torch.manual_seed(29)
    training = trainer._train_darts_rungs(
        promoted, loader, loader, train_config=config, rung_epochs=(2, 3, 5)
    )
    first = next(training)
    first_score = first["best_val_loss"]
    assert first_score == min(expected["val_losses"][:2])
    assert next(training)["best_val_loss"] == min(expected["val_losses"][:3])
    actual = next(training)
    training.close()

    assert actual["train_losses"] == expected["train_losses"]
    assert actual["val_losses"] == expected["val_losses"]
    torch.testing.assert_close(promoted.state_dict(), uninterrupted.state_dict())


def test_empty_evaluation_loader_cannot_report_perfect_loss():
    from darts.evaluation.metrics import evaluate_on_loader

    with pytest.raises(ValueError, match="no batches"):
        evaluate_on_loader(torch.nn.Identity(), iter(()), torch.nn.MSELoss(), "cpu")


def test_bfloat16_forecasts_and_targets_support_numpy_metrics():
    from darts.evaluation.metrics import compute_final_metrics

    class LinearForecast(nn.Linear):
        def forward(self, x, **kwargs):
            prediction = super().forward(x)
            assert prediction.dtype == torch.bfloat16
            return prediction

    model = LinearForecast(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    metrics = compute_final_metrics(
        model, [(x, x.bfloat16())], "cpu",
        autocast_ctx=lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    )
    assert metrics["mse"] == 0
    assert metrics["r2_score"] == 1


def test_forecast_metrics_require_one_prediction_per_observation():
    from darts.evaluation.metrics import compute_metrics, forecast_metric_arrays

    values = torch.arange(4.0)
    preds, targets = forecast_metric_arrays(values[:, None], values)
    assert compute_metrics(preds, targets)["mae"] == 0
    with pytest.raises(ValueError, match="one prediction per target"):
        compute_metrics(preds[:1], targets)
    with pytest.raises(ValueError, match="one prediction per target"):
        forecast_metric_arrays(values, values[:1])
    with pytest.raises(ValueError, match="at least one observation"):
        compute_metrics(preds[:0], targets[:0])


def test_final_metrics_preserve_double_precision_forecast_inputs():
    from darts.evaluation.metrics import compute_final_metrics, evaluate_on_loader

    class DoubleForecast(nn.Linear):
        def forward(self, x, **kwargs):
            return super().forward(x)

    model = DoubleForecast(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(1)
    x = torch.tensor([[1.0], [1.0 + 1e-10]], dtype=torch.float64)
    batches = [(x, x)]
    assert evaluate_on_loader(model, batches, nn.MSELoss(), "cpu") == 0
    assert compute_final_metrics(model, batches, "cpu")["mse"] == 0


def test_search_preserves_trained_parameter_precision_for_final_metrics():
    model = ForecastProbe().double()
    trainer = DARTSTrainer(input_dim=2, hidden_dims=[4], forecast_horizon=2,
                           seq_length=4, device="cpu")
    loader = forecasting_loader()
    loader = DataLoader(TensorDataset(*(t.double() for t in loader.dataset.tensors)),
                        batch_size=2)
    result = trainer.train_darts_model(
        model, loader, loader,
        train_config=DARTSTrainConfig(epochs=1, warmup_epochs=2, use_amp=False,
                                      verbose=False, progressive_shrinking=False,
                                      max_train_batches=1, max_val_batches=1),
        compute_metrics=True,
    )
    assert result["model"].weight.dtype == torch.float64
    assert torch.isfinite(torch.tensor(result["final_metrics"]["mse"]))


def test_search_validation_distinguishes_close_double_precision_losses():
    class Forecast(nn.Module):
        def forward(self, x, **kwargs):
            return x

    options = dict(model=Forecast(), device="cpu", loss_fn=nn.MSELoss(),
                   use_amp=False, verbose=False)
    y = torch.zeros(1, dtype=torch.float64)
    lower = _run_validation_epoch(val_loader=[(y + 1, y)], **options)
    higher = _run_validation_epoch(val_loader=[(y + 1 + 1e-10, y)], **options)
    assert higher > lower
    with pytest.raises(ValueError, match="no batches"):
        _run_validation_epoch(val_loader=[], **options)


def test_capped_validation_leaves_next_batch_in_stream():
    class Forecast(nn.Module):
        def forward(self, x, **kwargs):
            return x

    first = torch.tensor([1.])
    second = torch.tensor([2.])
    stream = iter([(first, first), (second, second)])
    assert _run_validation_epoch(model=Forecast(), val_loader=stream,
                                 loss_fn=nn.MSELoss(), device="cpu", use_amp=False,
                                 verbose=False, max_batches=1) == 0
    assert next(stream)[0] is second


def test_scaled_optimizer_advances_schedule_only_after_weight_update():
    from darts.utils.training_helpers import step_scaled_optimizer

    weight = nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    scaler = GradScaler("cpu", init_scale=4, growth_interval=1)
    initial_epoch = scheduler.last_epoch
    for factor in (float("inf"), 1.0):
        optimizer.zero_grad()
        scaler.scale(weight * factor).backward()
        step_scaled_optimizer(scaler, optimizer, scheduler)
        if factor == float("inf"):
            assert scheduler.last_epoch == initial_epoch
            assert weight.item() == 1
    assert scheduler.last_epoch == initial_epoch + 1
    assert weight.item() == pytest.approx(0.9)


@pytest.mark.parametrize("schedule", ["cosine", "linear", "exponential", "step"])
def test_search_temperature_reaches_endpoint_on_last_epoch(schedule):
    from darts.training.schedulers import TemperatureScheduler

    scheduler = TemperatureScheduler(initial_temp=2, final_temp=0.25,
                                     warmup_epochs=2, schedule_type=schedule)
    assert scheduler.get_temperature(2, 6) == pytest.approx(2)
    assert scheduler.get_temperature(5, 6) == pytest.approx(0.25)
    assert scheduler.get_drnas_concentration(2, 6) == pytest.approx(10)
    assert scheduler.get_drnas_concentration(5, 6) == pytest.approx(2)


def test_final_swa_selection_restores_named_module_and_winning_score(monkeypatch):
    from darts.training import final_trainer

    class Forecast(nn.Module):
        def __init__(self):
            super().__init__()
            self.module = nn.Linear(2, 2)

        def forward(self, x, **kwargs):
            return self.module(x[:, -2:])

    expected = {}
    def validation(trainer, model, *args, **kwargs):
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            expected.update({k: v.clone() for k, v in model.module.state_dict().items()})
            return 0.0
        return 1.0

    monkeypatch.setattr(final_trainer, "_evaluate_validation_set", validation)
    trainer = DARTSTrainer(input_dim=2, hidden_dims=[4], forecast_horizon=2,
                           seq_length=4, device="cpu")
    loader = forecasting_loader()
    result = final_trainer.train_final_model(
        trainer, Forecast(), loader, loader, loader, epochs=2, use_swa=True,
        swa_start_ratio=0, use_amp=False, max_train_batches=1,
    )
    assert result["training_info"]["swa_used"]
    assert result["training_info"]["best_val_loss"] == 0
    torch.testing.assert_close(result["model"].state_dict(), expected)


def test_swa_batch_norm_uses_future_covariates_without_teacher_forcing():
    from darts.utils.training_helpers import update_forecast_batch_norm

    class Forecast(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.BatchNorm1d(1, momentum=0.2)

        def forward(self, x, x_future=None, teacher_forcing_ratio=None):
            assert teacher_forcing_ratio == 0
            return self.norm(x_future.transpose(1, 2))

    model = Forecast().eval()
    x = torch.zeros(2, 3, 1)
    y = torch.full((2, 2, 1), 99.)
    batches = [(x, y, torch.full_like(y, value)) for value in (2., 6.)]
    update_forecast_batch_norm(batches, model, "cpu")
    torch.testing.assert_close(model.norm.running_mean, torch.tensor([4.]))
    assert model.norm.num_batches_tracked == 2
    assert model.norm.momentum == 0.2
    assert not model.norm.training


def test_search_swa_validates_with_latest_averaged_checkpoint_temperature(monkeypatch):
    from darts.training import training_loop

    class ScheduledProbe(ForecastProbe):
        temperature = 2.0

        def set_temperature(self, temperature):
            self.temperature = temperature

    temperatures = []
    averaged = []
    def validation(*, model, **kwargs):
        if isinstance(model, torch.optim.swa_utils.AveragedModel):
            averaged.append(model.module.temperature)
            return 0.0
        temperatures.append(model.temperature)
        return 10.0 - len(temperatures)

    monkeypatch.setattr(training_loop, "_run_validation_epoch", validation)
    trainer = DARTSTrainer(input_dim=2, hidden_dims=[4], forecast_horizon=2,
                           seq_length=4, device="cpu")
    config = DARTSTrainConfig(epochs=7, warmup_epochs=0, use_amp=False, use_swa=True,
                              verbose=False, progressive_shrinking=False,
                              max_train_batches=1, max_val_batches=1)
    trainer.train_darts_model(ScheduledProbe(), forecasting_loader(), forecasting_loader(),
                              train_config=config, compute_metrics=False)
    assert temperatures[-1] < temperatures[-2]
    assert averaged == [temperatures[-1]]


@pytest.mark.parametrize("score", [float("nan"), float("-inf"), float("inf")])
def test_no_finite_validation_checkpoint_is_reported(score, monkeypatch):
    from darts.training import final_trainer, training_loop

    trainer = DARTSTrainer(input_dim=2, hidden_dims=[4], forecast_horizon=2,
                           seq_length=4, device="cpu")
    loader = forecasting_loader()
    monkeypatch.setattr(training_loop, "_run_validation_epoch", lambda **kwargs: score)
    monkeypatch.setattr(final_trainer, "_evaluate_validation_set", lambda *a, **kw: score)
    config = DARTSTrainConfig(epochs=1, warmup_epochs=2, use_amp=False,
                              verbose=False, progressive_shrinking=False)
    with pytest.raises(ValueError, match="no finite validation loss"):
        trainer.train_darts_model(ForecastProbe(), loader, loader, train_config=config)
    with pytest.raises(ValueError, match="no finite validation loss"):
        final_trainer.train_final_model(trainer, ForecastProbe(), loader, loader, loader,
                                       epochs=1, use_amp=False)
    assert not trainer.training_history
