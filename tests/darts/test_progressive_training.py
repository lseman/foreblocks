import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from darts.architecture.darts.mixed_op import MixedOp
from darts.architecture.darts.time_series_darts import TimeSeriesDARTS
from darts.config import DARTSTrainConfig
from darts.training.optimizers import AlphaTracker
from darts.training.training_loop import train_darts_model
from darts.utils.training_helpers import split_arch_and_model_params


@pytest.mark.parametrize("hierarchical", [False, True])
def test_stage_retains_candidates_logits_and_observations_by_name(hierarchical):
    edge = MixedOp(8, 8, 12, ["Identity", "TimeConv"], use_hierarchical=hierarchical)
    edge.double().eval()
    index = edge.available_ops.index("TimeConv")
    conv = edge.ops[index]
    with torch.no_grad():
        edge.performance_tracker[index] = 0.7
        if hierarchical:
            for alpha in edge.op_alphas.values():
                alpha.fill_(4)
            edge.group_alphas.fill_(2)
        else:
            edge._alphas[index] = 4
    edge.set_candidate_operations(["ResidualMLP", "TimeConv", "DLinear"])
    index = edge.available_ops.index("TimeConv")
    assert edge.ops[index] is conv
    assert edge.performance_tracker[index].item() == pytest.approx(0.7)
    if hierarchical:
        group, local = edge.op_to_group[index]
        assert edge.group_alphas[group].item() == 2
        assert edge.op_alphas[edge.group_names[group]][local].item() == 4
    else:
        assert edge._alphas[index].item() == 4
    assert all(not op.training for op in edge.ops)
    assert all(p.dtype == torch.float64 for p in edge.parameters())


@pytest.mark.parametrize("use_darts_pt", [False, True])
def test_progressive_training_steps_live_parameters_at_every_stage(monkeypatch, use_darts_pt):
    torch.manual_seed(7)
    model = TimeSeriesDARTS(
        input_dim=3,
        hidden_dim=16,
        latent_dim=16,
        seq_length=12,
        forecast_horizon=2,
        num_cells=1,
        num_nodes=2,
        arch_mode="encoder_only",
        transformer_ffn_variant="swiglu",
        selected_ops=["Identity", "ResidualMLP", "TimeConv", "ConvMixer"],
    )
    tracker = AlphaTracker()
    stages = set()
    for optimizer_class, original, group_index in [
        (torch.optim.Adam, torch.optim.Adam.step, 0),
        (torch.optim.AdamW, torch.optim.AdamW.step, 1),
    ]:

        def checked_step(
            opt, *args, original=original, group_index=group_index, **kwargs
        ):
            expected = split_arch_and_model_params(model, tracker)[group_index]
            actual = {p for group in opt.param_groups for p in group["params"]}
            assert actual == set(expected)
            assert opt.state.keys() <= actual
            stages.add((model.cells[0].progressive_stage, group_index))
            return original(opt, *args, **kwargs)

        monkeypatch.setattr(optimizer_class, "step", checked_step)
    x = torch.randn(32, 12, 3)
    loader = DataLoader(TensorDataset(x, x[:, -2:]), batch_size=2)
    result = train_darts_model(
        model,
        loader,
        loader,
        config=DARTSTrainConfig(
            epochs=3,
            warmup_epochs=0,
            verbose=False,
            use_amp=False,
            use_darts_pt=use_darts_pt,
            max_train_batches=1,
            max_val_batches=1,
            architecture_update_freq=1,
        ),
        device="cpu",
        alpha_tracker=tracker,
        compute_metrics=False,
    )
    assert {(stage, 1) for stage in ("basic", "intermediate", "advanced")} <= stages
    assert ("advanced", 0) in stages
    model.eval()
    with torch.no_grad():
        prediction = model(x[:2], teacher_forcing_ratio=0.0)
        restored_loss = torch.nn.functional.huber_loss(prediction, x[:2, -2:], delta=0.1)
    assert restored_loss.item() == pytest.approx(result["best_val_loss"], abs=1e-7)


def test_screened_checkpoint_restores_exact_candidates_schedule_and_output():
    from darts.architecture.darts.darts_cell import DARTSCell
    from darts.training.utils import snapshot_state_dict
    from darts.utils.training_helpers import (
        capture_progressive_state,
        restore_progressive_state,
    )

    model = torch.nn.Module()
    model.cells = torch.nn.ModuleList(
        [
            DARTSCell(
                8,
                8,
                12,
                num_nodes=3,
                selected_ops=["Identity", "ResidualMLP", "ConvMixer"],
            )
        ]
    )
    cell = model.cells[0]
    model.eval()
    x = torch.randn(2, 12, 8)
    cell.set_temperature(1.7)
    cell.edges[0].op_temperature = 0.42
    with torch.no_grad():
        expected = cell(x)
    weights = snapshot_state_dict(model)
    state = capture_progressive_state(model)

    # Even restoring without changing stage must preserve the screened pool.
    restore_progressive_state(model, state)
    assert cell.available_ops == ["Identity", "ResidualMLP", "ConvMixer"]
    cell.set_progressive_stage("intermediate")
    cell.set_temperature(0.1)
    restore_progressive_state(model, state)
    model.load_state_dict(weights, strict=True)
    assert cell.progressive_stage == "basic"
    assert cell.edges[0].op_temperature == 0.42
    with torch.no_grad():
        torch.testing.assert_close(cell(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hierarchical", [False, True])
def test_low_precision_routing_matches_float_entropy_and_gradients(device, dtype, hierarchical):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    import copy

    edge = MixedOp(8, 8, 12, ["Identity", "TimeConv", "ResidualMLP"],
                   use_hierarchical=hierarchical).to(device=device, dtype=dtype)

    def logits(module):
        return ([module.group_alphas, *module.op_alphas.values()]
                if hierarchical else [module._alphas])

    with torch.no_grad():
        for alpha in logits(edge):
            alpha.copy_(torch.linspace(-24, 24, alpha.numel(), device=device))
    reference = copy.deepcopy(edge).float()
    actual = edge.get_entropy_loss()
    expected = reference.get_entropy_loss()
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, logits(edge))
    expected_grads = torch.autograd.grad(expected, logits(reference))
    for grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(grad, expected_grad.to(dtype))

    # Exercise the training sampler too, including FP16 DrNAS on CPU.
    weights = torch.stack([weight for _, weight in edge._get_weights()])
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights.sum(), weights.new_tensor(1.0))


def test_search_applies_configured_final_temperature_to_live_model():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12,
        forecast_horizon=2, num_cells=1, num_nodes=2, arch_mode="encoder_only",
        selected_ops=["Identity", "ResidualMLP"], final_temperature=0.35,
    )
    loader = DataLoader(TensorDataset(torch.randn(10, 12, 3), torch.randn(10, 2, 3)),
                        batch_size=2)
    config = DARTSTrainConfig(epochs=3, warmup_epochs=1, use_amp=False,
                              verbose=False, progressive_shrinking=False,
                              max_train_batches=1, max_val_batches=1)
    from darts.trainer import DARTSTrainer

    trainer = DARTSTrainer(input_dim=3, hidden_dims=[16], forecast_horizon=2,
                           seq_length=12, device="cpu")
    temperatures = []
    model.register_forward_pre_hook(lambda module, inputs: temperatures.append(module.temperature))
    trainer.train_darts_model(model, loader, loader, train_config=config, compute_metrics=False)
    assert temperatures[-1] == pytest.approx(0.35)


def test_best_checkpoint_restores_schedules_without_progressive_cells():
    from darts.utils.training_helpers import capture_progressive_state, restore_progressive_state

    model = torch.nn.Sequential(torch.nn.Identity())
    model.temperature = 1.5
    model[0].op_temperature = 0.75
    model[0].drnas_concentration = 4.0
    best = capture_progressive_state(model)
    model.temperature = model[0].op_temperature = model[0].drnas_concentration = 0.1
    restore_progressive_state(model, best)
    assert (model.temperature, model[0].op_temperature, model[0].drnas_concentration) == (
        1.5, 0.75, 4.0
    )


@pytest.mark.parametrize("hierarchical", [False, True])
def test_pruning_to_repeated_single_candidate_preserves_trained_operation(hierarchical):
    edge = MixedOp(8, 8, 12, ["ResidualMLP", "TimeConv"], use_hierarchical=hierarchical)
    retained = edge.ops[edge.available_ops.index("ResidualMLP")]
    edge.set_candidate_operations(["ResidualMLP", "ResidualMLP", "unknown"])
    assert sorted(edge.available_ops) == ["Identity", "ResidualMLP"]
    assert edge.ops[edge.available_ops.index("ResidualMLP")] is retained
    assert edge.available_ops[edge.fallback_idx] == "Identity"
    assert len(edge.get_alphas()) == len(edge.ops) == 2


def test_flops_profile_refreshes_priors_before_using_partial_cache(monkeypatch):
    from darts.architecture.darts import mixed_op

    edge = MixedOp(4, 8, 12, ["ResidualMLP", "Identity"])
    key = edge._efficiency_cache_key()
    monkeypatch.setitem(MixedOp._efficiency_cache, key, {"ResidualMLP": 0.123})
    for enabled in (True, False):
        monkeypatch.setattr(mixed_op, "_default_enable_flops", lambda: enabled)
        edge.op_efficiency["Identity"] = 0.0
        edge._flops_profiled = False
        edge._profile_flops()
        assert edge.op_efficiency["Identity"] == 1.0
        expected = 0.123 if enabled else mixed_op.OP_REGISTRY["ResidualMLP"].efficiency
        assert edge.op_efficiency["ResidualMLP"] == expected
        assert edge._dynamic_efficiency_profiled == enabled


@pytest.mark.parametrize("hierarchical", [False, True])
def test_mixed_op_checkpoint_resumes_candidate_expansion(hierarchical):
    import io

    edge = MixedOp(8, 8, 12, ["Identity", "ResidualMLP"], use_hierarchical=hierarchical,
                   use_drnas=False, use_gumbel=False, drop_prob=0).eval()
    x = torch.randn(2, 12, 8)
    expected = edge(x)
    stream = io.BytesIO()
    torch.save(edge, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    torch.testing.assert_close(restored(x), expected)
    retained = restored.ops[restored.available_ops.index("ResidualMLP")]
    restored.set_candidate_operations(["ResidualMLP", "TimeConv"])
    assert restored.ops[restored.available_ops.index("ResidualMLP")] is retained
    assert restored(x).shape == expected.shape


@pytest.mark.parametrize("mode", ["encoder_only", "decoder_only", "encoder_decoder"])
def test_full_search_model_checkpoint_restores_forecast_and_trainable_weights(mode):
    import io

    torch.manual_seed(8)
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=2,
        num_cells=1, num_nodes=2, arch_mode=mode, selected_ops=["Identity", "ResidualMLP"],
    ).eval()
    x = torch.randn(2, 12, 3)
    with torch.no_grad():
        rng_state = torch.get_rng_state()
        expected = model(x, teacher_forcing_ratio=0)
        assert torch.equal(torch.get_rng_state(), rng_state)
    stream = io.BytesIO()
    torch.save(model, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    with torch.no_grad():
        rng_state = torch.get_rng_state()
        torch.testing.assert_close(restored(x, teacher_forcing_ratio=0), expected)
        assert torch.equal(torch.get_rng_state(), rng_state)
    restored.train()
    loss = restored(x, teacher_forcing_ratio=0).square().mean()
    loss.backward()
    grads = [p.grad for p in restored.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads)
    assert any(g.count_nonzero() for g in grads)


def test_parallel_shifted_queries_use_last_available_target_only_in_training():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP"],
    )
    runtime = model._decoder_runtime()
    runtime.decoder_query_alphas = None
    runtime.decoder_query_mode = "shifted_target"
    x = torch.randn(2, 12, 3)
    target = x[:, -1:] + 10
    queries = runtime._build_parallel_decoder_input(x, decoder_targets=target, teacher_forcing_ratio=1)
    torch.testing.assert_close(queries[:, -4:], torch.cat([x[:, -1:], target.expand(-1, 3, -1)], dim=1))
    runtime.training = False
    queries = runtime._build_parallel_decoder_input(x, decoder_targets=target, teacher_forcing_ratio=1)
    torch.testing.assert_close(queries[:, -4:], x[:, -1:].expand(-1, 4, -1))


def test_frozen_autoformer_style_and_fixed_decoder_layers():
    from darts.architecture.common.freeze import _freeze_transformer_decoder_style
    from darts.architecture.darts.fixed_encoder_decoder import FixedDecoder

    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, arch_mode="encoder_decoder",
        selected_ops=["Identity", "ResidualMLP"],
    ).eval()
    decoder = model.forecast_decoder
    _freeze_transformer_decoder_style(decoder, "autoformer")
    assert decoder.resolve_decode_style() == "autoformer"
    torch.testing.assert_close(decoder.get_decode_style_weights(), torch.tensor([0., 0., 1.]))
    runtime = model._decoder_runtime()
    x = torch.randn(2, 12, 3)
    args = (x, None, None, 0, None, None, None)
    with torch.no_grad():
        expected = runtime._decode_autoformer_path(*args)
        runtime.forecast_decoder = FixedDecoder(
            rnn=decoder.transformer, rnn_type="transformer", input_dim=3,
            latent_dim=16, decode_style="autoformer",
        ).eval()
        actual = runtime._decode_autoformer_path(*args)
    assert runtime._get_decoder_layers() is runtime.forecast_decoder.rnn.layers
    assert actual.shape == expected.shape == (2, 4, 3)
    assert actual.isfinite().all()


def test_autoformer_forecast_backpropagates_through_encoder_memory():
    from darts.architecture.common.freeze import _freeze_transformer_cross_attention

    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, arch_mode="encoder_decoder",
        selected_ops=["Identity", "ResidualMLP"],
    ).eval()
    model.forecast_decoder.freeze_decode_style("autoformer")
    transformer = model.forecast_decoder.transformer
    _freeze_transformer_cross_attention(transformer, "sdp")
    forecast = model(torch.randn(2, 12, 3), teacher_forcing_ratio=0)
    forecast.square().mean().backward()
    gradients = [layer["cross_attn"].v_proj.weight.grad for layer in transformer.layers]
    gradients.append(next(p.grad for p in model.forecast_encoder.parameters() if p.grad is not None and p.grad.count_nonzero()))
    assert all(g is not None and g.isfinite().all() and g.count_nonzero() for g in gradients)


def test_hard_memory_pooling_inference_executes_only_selected_bridge():
    from darts.architecture.darts.mixed_encoder_decoder import MixedDecoder

    decoder = MixedDecoder(8, 8, 12, dropout=0).eval()
    source = torch.randn(2, 12, 8)
    calls = []
    with torch.no_grad():
        decoder.memory_query_alphas.copy_(torch.tensor([-1., 0., 2.]))
    expected = decoder._build_shared_memory(source, None, None).detach()
    for index, bridge in enumerate(decoder.memory_pool_bridges):
        bridge.register_forward_hook(lambda *_, idx=index: calls.append(idx))
    with torch.inference_mode():
        actual = decoder._build_shared_memory(source, None, None)
    assert calls == [2]
    torch.testing.assert_close(actual, expected)


def test_operation_weights_report_frozen_informer_queries():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, arch_mode="encoder_decoder",
        selected_ops=["Identity", "ResidualMLP"],
    )
    model.forecast_decoder.freeze_decode_style("informer")
    model.freeze_decoder_query_mode("future_covariate_queries")
    weights = model.get_operation_weights()
    for key, selected in [
        ("decoder_style", "informer"), ("decoder_query_generator", "future_covariate_queries")
    ]:
        assert weights[key][selected] == 1.0
        assert sum(weights[key].values()) == 1.0


def test_encoder_only_query_reporting_uses_configured_fallback():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, arch_mode="encoder_only",
        selected_ops=["Identity", "ResidualMLP"],
    )
    assert model.get_decoder_query_mode_probs() is None
    assert model.resolve_decoder_query_mode() == "repeat_last"
    assert "decoder_query_generator" not in model.get_operation_weights()


def test_operation_report_preserves_pruned_edge_probabilities():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP", "TimeConv"],
    )
    edge = model.cells[0].edges[0]
    edge.set_candidate_operations(["Identity", "TimeConv"])
    with torch.no_grad():
        logits = edge.group_alphas if edge.use_hierarchical else edge._alphas
        logits[0] = 5
    expected = edge.get_alphas()
    assert expected.max() > 0.9
    report = model.get_operation_weights()["cell_0_edge_0"]
    assert report == dict(zip(edge.available_ops, expected.tolist()))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_cold_probability_tempering_preserves_mass(dtype):
    from darts.utils.tensors import as_probability_vector

    for values, expected in [([0.5, 0.5], [0.5, 0.5]), ([0.75, 0.25], [1., 0.])]:
        probs = torch.tensor(values, dtype=dtype)
        torch.testing.assert_close(as_probability_vector(probs, 1e-5), probs.new_tensor(expected))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
))])
def test_cold_fp16_logits_produce_finite_probabilities(device):
    from darts.utils.tensors import as_probability_vector

    logits = torch.tensor([2., 3.], device=device, dtype=torch.float16, requires_grad=True)
    probs = as_probability_vector(logits, 1e-5)
    torch.testing.assert_close(probs, logits.new_tensor([0., 1.]))
    probs[1].backward()
    assert logits.grad.isfinite().all()


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int64])
@pytest.mark.parametrize("values", [[1, 0], [0, 1, 1]])
def test_discrete_architecture_values_match_floating_probabilities(dtype, values):
    from darts.utils.tensors import as_probability_vector

    inputs = torch.tensor(values, dtype=dtype)
    expected = as_probability_vector(inputs.to(torch.get_default_dtype()), temperature=2)
    torch.testing.assert_close(as_probability_vector(inputs, temperature=2), expected)


@pytest.mark.parametrize("temperature", [1., 0.25])
def test_batched_architecture_probabilities_match_independent_rows(temperature):
    from darts.utils.tensors import as_probability_vector

    values = torch.tensor([[.1, .9], [4., -2.], [.8, .2]], requires_grad=True)
    actual = as_probability_vector(values, temperature)
    expected = torch.stack([as_probability_vector(row, temperature) for row in values])
    torch.testing.assert_close(actual, expected)
    for result in (actual, expected):
        gradient, = torch.autograd.grad(result[:, 0].sum(), values)
        if result is actual:
            batched_gradient = gradient
        else:
            torch.testing.assert_close(gradient, batched_gradient)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantized_probability_mass_is_recognized(dtype):
    from darts.utils.tensors import as_probability_vector

    rows = torch.tensor([[0.8, 0.2], [0.8, 0.15]], dtype=dtype)
    expected = torch.stack([rows[0].float() / rows[0].float().sum(), rows[1].float().softmax(-1)])
    torch.testing.assert_close(as_probability_vector(rows), expected.to(dtype))


def test_bf16_parallel_query_inference_uses_only_winning_candidate():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP"],
    ).eval()
    runtime = model._decoder_runtime()
    runtime.variant_gdas = True
    names = runtime.decoder_query_mode_names
    logits = torch.zeros(len(names), dtype=torch.bfloat16)
    logits[names.index("zeros")] = 0.0001
    runtime.decoder_query_alphas = logits
    x = torch.randn(2, 12, 3)
    with torch.no_grad():
        assert runtime.get_decoder_query_mode_probs().unique().numel() == 1
        assert runtime.resolve_decoder_query_mode() == "zeros"
        query = runtime._build_parallel_decoder_input(x, x_future=torch.full_like(x, torch.nan))
    torch.testing.assert_close(query[:, -4:], torch.zeros_like(query[:, -4:]))
    torch.testing.assert_close(query[:, :-4], x[:, -2:])


@pytest.mark.parametrize("style", ["autoregressive", "informer", "autoformer"])
@pytest.mark.parametrize("device,dtype", [
    ("cpu", torch.float64),
    pytest.param("cuda", torch.float16, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda", torch.bfloat16, marks=pytest.mark.skipif(
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires CUDA BF16")),
])
def test_forecast_uses_model_precision_across_decoder_styles(style, device, dtype):
    torch.manual_seed(76)
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP"],
    ).to(device=device, dtype=dtype).train(device == "cuda")
    model.forecast_decoder.freeze_decode_style(style)
    x = torch.randn(2, 12, 3, device=device, dtype=dtype, requires_grad=True)
    output = model(x, teacher_forcing_ratio=0)
    assert output.dtype == dtype and output.isfinite().all()
    output.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert parameter.grad.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_teacher_forcing_sampling_is_independent_of_default_device():
    from darts.architecture.darts.decoding import _teacher_forcing_flags

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(137)
        cpu_state = torch.get_rng_state()
        gpu_state = torch.cuda.get_rng_state()
        expected = _teacher_forcing_flags(16, 0.5, True)
        torch.set_rng_state(cpu_state)
        with torch.device("cuda"):
            actual = _teacher_forcing_flags(16, 0.5, True)
        assert actual == expected
        assert torch.equal(gpu_state, torch.cuda.get_rng_state())


def test_gradient_free_hard_query_search_only_samples_selected_candidate():
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=12, forecast_horizon=4,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP"],
    ).train()
    runtime = model._decoder_runtime()
    runtime.variant_gdas = True
    logits = torch.full((len(runtime.decoder_query_mode_names),), -100.)
    logits[runtime.decoder_query_mode_names.index("zeros")] = 100
    runtime.decoder_query_alphas = logits
    x = torch.randn(2, 12, 3)
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        runtime._get_decoder_query_mode_weights()
        expected_state = torch.get_rng_state()
        torch.manual_seed(43)
        query = runtime._build_parallel_decoder_input(
            x, x_future=torch.full_like(x, torch.nan), decoder_targets=x, teacher_forcing_ratio=0.5
        )
        assert torch.equal(torch.get_rng_state(), expected_state)
    torch.testing.assert_close(query[:, -4:], torch.zeros_like(query[:, -4:]))


@pytest.mark.parametrize("horizon", [8, 96])
def test_autoformer_constant_prefix_has_zero_seasonal_residual(horizon):
    model = TimeSeriesDARTS(
        input_dim=3, hidden_dim=16, latent_dim=16, seq_length=horizon, forecast_horizon=horizon,
        num_cells=1, num_nodes=2, selected_ops=["Identity", "ResidualMLP"],
    ).eval()
    model.forecast_decoder.freeze_decode_style("autoformer")
    seasonal = []
    first_layer = model.forecast_decoder.transformer.layers[0]
    hook = first_layer["norm1"].register_forward_pre_hook(
        lambda module, inputs: seasonal.append(inputs[0].detach())
    )
    try:
        with torch.no_grad():
            model(torch.randn(2, horizon, 3), teacher_forcing_ratio=0)
    finally:
        hook.remove()
    assert len(seasonal) == 1
    torch.testing.assert_close(seasonal[0], torch.zeros_like(seasonal[0]), atol=0, rtol=0)
