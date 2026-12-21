"""Tests for the DARTS engine variants (GDAS, GD-DARTS, R-DARTS, PC-DARTS, Bi-DARTS)."""
import unittest

import torch
import torch.nn as nn

from darts.architecture.darts.darts_cell import DARTSCell
from darts.architecture.darts.mixed_op import MixedOp
from darts.config import (
    DARTSEngineConfig,
    DARTSVariant,
    GD_DARTSEngineConfig,
    R_DARTSEngineConfig,
)
from darts.training.darts_engine import (
    build_engine_config,
    compute_backward_loss,
    compute_gradient_norm_balance,
    configure_mixed_op_for_variant,
    forward_bidirectional,
)
from darts.training.optimizers import BilevelOptimizer
from torch.amp import GradScaler


class TestDARTSVariantEnum(unittest.TestCase):
    """Test DARTSVariant enum and AUTO resolution."""

    def test_all_variants_exist(self):
        """All 5 variants + AUTO must be defined."""
        self.assertEqual(len(DARTSVariant), 6)
        variants = {v.value for v in DARTSVariant}
        self.assertEqual(variants, {"darts", "gd_darts", "r_darts", "pc_darts", "bi_darts", "auto"})

    def test_auto_resolution_small_dataset(self):
        """AUTO resolves to R_DARTS for small datasets (< 10k samples)."""
        self.assertEqual(
            DARTSVariant.resolve_auto(n_samples=5_000),
            DARTSVariant.R_DARTS,
        )

    def test_auto_resolution_medium_dataset(self):
        """AUTO resolves to PC_DARTS for medium datasets (10k-100k samples)."""
        self.assertEqual(
            DARTSVariant.resolve_auto(n_samples=50_000),
            DARTSVariant.PC_DARTS,
        )

    def test_auto_resolution_large_dataset(self):
        """AUTO resolves to R_DARTS for large datasets (> 100k samples)."""
        self.assertEqual(
            DARTSVariant.resolve_auto(n_samples=500_000),
            DARTSVariant.R_DARTS,
        )

    def test_auto_resolution_zero_samples(self):
        """AUTO resolves to R_DARTS when n_samples=0 (unknown size)."""
        self.assertEqual(
            DARTSVariant.resolve_auto(n_samples=0),
            DARTSVariant.R_DARTS,
        )

    def test_engine_config_resolve_variant(self):
        """DARTSEngineConfig.resolve_variant() returns the correct variant."""
        cfg = DARTSEngineConfig(variant=DARTSVariant.GD_DARTS)
        self.assertEqual(cfg.resolve_variant(), DARTSVariant.GD_DARTS)

        cfg = DARTSEngineConfig(variant=DARTSVariant.AUTO, n_samples=5_000)
        self.assertEqual(cfg.resolve_variant(), DARTSVariant.R_DARTS)

        cfg = DARTSEngineConfig(variant=DARTSVariant.AUTO, n_samples=500_000)
        self.assertEqual(cfg.resolve_variant(), DARTSVariant.R_DARTS)


class TestConfigureMixedOpForVariant(unittest.TestCase):
    """Test configure_mixed_op_for_variant for each variant."""

    def test_gd_darts_disables_gumbel(self):
        """GD-DARTS: disable Gumbel-Softmax in MixedOp."""
        op = MixedOp(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            available_ops=["Identity", "TimeConv", "DLinear"],
            temperature=0.5,
            op_gdas=True,
        )
        op.use_gumbel = True  # start with Gumbel enabled

        engine_cfg = DARTSEngineConfig(variant=DARTSVariant.GD_DARTS)
        configure_mixed_op_for_variant(
            op, "gd_darts", engine_cfg, epoch=0, total_epochs=50
        )

        self.assertFalse(op.use_gumbel)

    def test_gd_darts_sets_commitment_temperature(self):
        """GD-DARTS: set commitment temperature."""
        op = MixedOp(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            available_ops=["Identity", "TimeConv", "DLinear"],
            temperature=0.5,
            op_gdas=True,
        )
        self.assertEqual(op.op_temperature, 0.5)

        engine_cfg = DARTSEngineConfig(
            variant=DARTSVariant.GD_DARTS,
            gd_darts=GD_DARTSEngineConfig(commitment_temperature=0.1),
        )
        configure_mixed_op_for_variant(
            op, "gd_darts", engine_cfg, epoch=0, total_epochs=50
        )

        self.assertEqual(op.op_temperature, 0.1)

    def test_gd_darts_hierarchical_op_remains_runnable(self):
        """Changing variants must not invalidate construction-time alpha layout."""
        op = MixedOp(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            available_ops=["Identity", "TimeConv", "DLinear"],
            use_hierarchical=True,
            op_gdas=True,
        )
        engine_cfg = DARTSEngineConfig(variant=DARTSVariant.GD_DARTS)

        configure_mixed_op_for_variant(
            op, "gd_darts", engine_cfg, epoch=0, total_epochs=10
        )
        output = op(torch.randn(2, 8, 4))

        self.assertTrue(op.use_hierarchical)
        self.assertFalse(op.op_gdas)
        self.assertEqual(output.shape, (2, 8, 4))

    def test_pc_darts_sets_perm_l2_weight(self):
        """PC-DARTS enables partial channels and learned edge normalization."""
        cell = DARTSCell(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            num_nodes=3,
            initial_search=False,
            selected_ops=["Identity", "TimeConv", "DLinear"],
            op_gdas=False,  # PC-DARTS disables GDAS
        )

        engine_cfg = DARTSEngineConfig(variant=DARTSVariant.PC_DARTS)
        configure_mixed_op_for_variant(
            cell, "pc_darts", engine_cfg, epoch=0, total_epochs=50
        )

        self.assertTrue(cell.pc_darts_enabled)
        for edge in cell.edges:
            self.assertTrue(edge.pc_darts_enabled)

    def test_pc_darts_candidates_share_one_channel_sample(self):
        op = MixedOp(
            input_dim=8,
            latent_dim=8,
            seq_length=4,
            available_ops=["Identity", "DLinear"],
            use_hierarchical=False,
            drop_prob=0.0,
            pc_ratio=0.25,
            op_gdas=False,
        )
        configure_mixed_op_for_variant(
            op,
            "pc_darts",
            DARTSEngineConfig(variant=DARTSVariant.PC_DARTS),
            epoch=0,
            total_epochs=2,
        )
        seen = []
        hooks = [
            candidate.register_forward_pre_hook(
                lambda _module, args: seen.append(args[0].detach().clone())
            )
            for candidate in op.ops
        ]
        try:
            op.train()(torch.ones(1, 4, 8))
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.equal(seen[0], seen[1]))
        self.assertEqual(torch.count_nonzero(seen[0]).item(), 8)

    def test_bi_darts_sets_bidirectional_training(self):
        """Bi-DARTS: enable bidirectional training on cells."""
        cell = DARTSCell(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            num_nodes=3,
            initial_search=False,
            selected_ops=["Identity", "TimeConv", "DLinear"],
        )

        engine_cfg = DARTSEngineConfig(
            variant=DARTSVariant.BI_DARTS,
            bi_darts=type("BIDARTS", (), {
                "backward_loss_weight": 0.7,
                "backward_passes": 2,
            })(),
        )
        configure_mixed_op_for_variant(
            cell, "bi_darts", engine_cfg, epoch=0, total_epochs=50
        )

        # All cells should have bidirectional_training set.
        for edge in cell.edges:
            if hasattr(edge, "bidirectional_training"):
                self.assertTrue(edge.bidirectional_training)
            if hasattr(edge, "backward_loss_weight"):
                self.assertEqual(edge.backward_loss_weight, 0.7)

    def test_r_darts_sets_norm_balance_warmup(self):
        """R-DARTS: enable gradient-norm balancing."""
        cell = DARTSCell(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            num_nodes=3,
            initial_search=False,
            selected_ops=["Identity", "TimeConv", "DLinear"],
        )

        engine_cfg = DARTSEngineConfig(
            variant=DARTSVariant.R_DARTS,
            r_darts=R_DARTSEngineConfig(norm_balance_warmup=5),
        )
        configure_mixed_op_for_variant(
            cell, "r_darts", engine_cfg, epoch=0, total_epochs=50
        )

        # All cells should have norm_balance_warmup set.
        for edge in cell.edges:
            if hasattr(edge, "norm_balance_warmup"):
                self.assertEqual(edge.norm_balance_warmup, 5)


class TestGradientNormBalance(unittest.TestCase):
    """Test compute_gradient_norm_balance for R-DARTS."""

    def test_balancing_disabled_during_warmup(self):
        """Gradient norm balancing returns 1.0 during warmup."""
        model = nn.Linear(4, 4)
        arch_grads = [torch.ones(4) * 2.0]  # arch grad norm = 2*sqrt(4) = 4
        model_grads = [torch.ones(4) * 1.0]  # model grad norm = 1*sqrt(4) = 2

        # During warmup (epoch=0, warmup=2), should return 1.0.
        factor = compute_gradient_norm_balance(
            model,
            arch_grads,
            model_grads,
            warmup_epochs=2,
            epoch=0,
        )
        self.assertEqual(factor, 1.0)

    def test_balancing_computed_after_warmup(self):
        """Gradient norm balancing returns correct factor after warmup."""
        model = nn.Linear(4, 4)
        arch_grads = [torch.ones(4) * 2.0]  # arch grad norm = 4
        model_grads = [torch.ones(4) * 1.0]  # model grad norm = 2

        # After warmup (epoch=3, warmup=2), should return model/arch = 2/4 = 0.5
        factor = compute_gradient_norm_balance(
            model,
            arch_grads,
            model_grads,
            warmup_epochs=2,
            epoch=3,
        )
        # factor = model_norm / arch_norm = 2 / 4 = 0.5
        self.assertAlmostEqual(factor, 0.5, places=3)

    def test_balancing_with_empty_grads(self):
        """Gradient norm balancing handles empty grads gracefully."""
        model = nn.Linear(4, 4)

        # Empty arch_grads and model_grads.
        factor = compute_gradient_norm_balance(
            model,
            [],
            [],
            warmup_epochs=0,
            epoch=0,
        )
        # Should return 1.0 (no balancing needed).
        self.assertEqual(factor, 1.0)

    def test_bilevel_step_applies_balance_to_arch_gradient(self):
        arch = nn.Parameter(torch.tensor(1.0))
        weight = nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([arch], lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        bilevel = BilevelOptimizer(
            arch_optimizer=optimizer,
            arch_scheduler=scheduler,
            arch_params=[arch],
            edge_arch_params=[],
            component_arch_params=[],
            use_bilevel_optimization=False,
            train_arch_loader=None,
            val_loader=[(torch.zeros(1), torch.zeros(1))],
            train_model_loader=[(torch.zeros(1), torch.zeros(1))],
        )

        # Raw gradients are arch=2 and weight=1, so balancing scales arch by 0.5.
        for scaler in (GradScaler(enabled=False), GradScaler("cpu", init_scale=1024)):
            with torch.no_grad():
                arch.fill_(1.0)
            arch.grad = weight.grad = None
            bilevel.step_architecture(
                arch * 2.0 + weight,
                scaler,
                gradient_balance_params=[weight],
                gradient_balance_epoch=1,
            )
            self.assertAlmostEqual(arch.item(), 0.9, places=6)


class TestForwardBidirectional(unittest.TestCase):
    """Test forward_bidirectional for Bi-DARTS."""

    def test_bidirectional_forward_preserves_shape(self):
        """Bidirectional forward preserves input/output shape."""
        cell = DARTSCell(
            input_dim=4,
            latent_dim=4,
            seq_length=8,
            num_nodes=3,
            initial_search=False,
            selected_ops=["Identity", "TimeConv", "DLinear"],
        )

        x = torch.randn(2, 8, 4)
        out = forward_bidirectional(cell, x, backward_loss_weight=0.5)
        self.assertEqual(out.shape, x.shape)

    def test_backward_loss_uses_weight_and_number_of_passes(self):
        class CountingIdentity(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(1.0))
                self.calls = 0

            def forward(self, x, **kwargs):
                self.calls += 1
                return x * self.scale

        model = CountingIdentity()
        x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
        y = torch.zeros_like(x)
        loss = compute_backward_loss(
            model,
            x,
            y,
            nn.MSELoss(),
            backward_loss_weight=0.25,
            backward_passes=2,
        )

        expected = nn.functional.mse_loss(x, y) * 1.25
        self.assertEqual(model.calls, 3)
        self.assertTrue(torch.allclose(loss, expected))


class TestBuildEngineConfig(unittest.TestCase):
    """Test build_engine_config factory."""

    def test_build_r_darts_config(self):
        """Build engine config for R-DARTS."""
        cfg = build_engine_config("r_darts")
        self.assertEqual(cfg["use_adamw_arch"], True)
        self.assertEqual(cfg["balance_gradient_norms"], True)

    def test_build_gd_darts_config(self):
        """Build engine config for GD-DARTS."""
        cfg = build_engine_config("gd_darts")
        self.assertEqual(cfg["replace_gumbel_softmax"], True)
        self.assertEqual(cfg["commitment_temperature"], 0.1)

    def test_build_pc_darts_config(self):
        """Build engine config for PC-DARTS."""
        cfg = build_engine_config("pc_darts")
        self.assertEqual(cfg["enable_partial_channels"], True)
        self.assertEqual(cfg["enable_edge_normalization"], True)

    def test_build_bi_darts_config(self):
        """Build engine config for Bi-DARTS."""
        cfg = build_engine_config("bi_darts")
        self.assertEqual(cfg["bidirectional_training"], True)

    def test_build_engine_config_with_overrides(self):
        """Build engine config with overrides."""
        cfg = build_engine_config("r_darts", norm_balance_warmup=10)
        self.assertEqual(cfg["use_adamw_arch"], True)
        self.assertEqual(cfg["norm_balance_warmup"], 10)


if __name__ == "__main__":
    unittest.main()


def test_overflow_preserves_architecture_ema_and_adam_history():
    def run(device, overflow):
        params = [nn.Parameter(torch.tensor(1.0, device=device)) for _ in range(2)]
        optimizer = torch.optim.Adam(params, lr=0.01, fused=device == "cuda")
        bilevel = BilevelOptimizer(
            arch_optimizer=optimizer, arch_scheduler=None, arch_params=params,
            edge_arch_params=params, component_arch_params=[], use_bilevel_optimization=False,
            train_arch_loader=None, val_loader=[], train_model_loader=[], arch_grad_ema_beta=0.8,
        )
        scaler = GradScaler(device, init_scale=16.0)
        schedule = ["first", "last"] if not overflow else [
            "raw_overflow", "first", "correction_overflow", "last"
        ]
        for event in schedule:
            optimizer.zero_grad(set_to_none=True)
            loss = params[0] * (float("inf") if event == "raw_overflow" else 2.0)
            if event != "first":
                loss = loss - 3 * params[1]
            correction = None
            if event == "correction_overflow":
                correction = [None, params[1].new_tensor(float("inf"))]
            bilevel.step_architecture(loss, scaler, implicit_corrections=correction)
            scaler.update()
        result = []
        for param in params:
            result.extend([param, bilevel._arch_grad_ema[id(param)], *optimizer.state[param].values()])
        return result, scaler.get_scale()

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        expected, initial_scale = run(device, False)
        actual, reduced_scale = run(device, True)
        assert reduced_scale == initial_scale / 4
        for left, right in zip(actual, expected, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_implicit_correction_updates_edges_used_on_only_one_side():
    from darts.training.perturbation_hessian import compute_implicit_arch_gradient_correction

    class RoutedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.0))
            self.plus = nn.Parameter(torch.tensor(1.0))
            self.minus = nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            edge = self.minus if self.weight < 0 else self.plus
            return x * self.weight + edge

    model = RoutedModel()
    edges = [model.plus, model.minus]
    x = torch.tensor(1.0)
    corrections = compute_implicit_arch_gradient_correction(
        model=model, loss_fn=lambda prediction, _: prediction,
        arch_x=x, arch_y=x, arch_model_kwargs=None, train_x=x, train_y=x,
        train_model_kwargs=None, model_params=[model.weight], arch_params=edges,
        xi=0.2, eps=0.1, device="cpu", use_amp=False,
    )
    torch.testing.assert_close(torch.stack(corrections), torch.tensor([-1., 1.]))
    optimizer = torch.optim.SGD(edges, lr=0.1)
    bilevel = BilevelOptimizer(
        arch_optimizer=optimizer, arch_scheduler=None, arch_params=edges,
        edge_arch_params=edges, component_arch_params=[], use_bilevel_optimization=False,
        train_arch_loader=None, val_loader=[], train_model_loader=[],
    )
    bilevel.step_architecture(model(x), GradScaler("cpu", init_scale=16),
                              implicit_corrections=corrections)
    torch.testing.assert_close(torch.stack(edges), torch.tensor([1., 0.9]))
    assert model.weight.item() == 0.


def test_stochastic_implicit_probes_match_analytical_derivative_and_rng():
    from darts.training.perturbation_hessian import compute_implicit_arch_gradient_correction

    class NoisyModel(nn.Module):
        def __init__(self, device):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1., device=device))
            self.alpha = nn.Parameter(torch.tensor(0., device=device))

        def forward(self, x):
            noise = torch.rand((), device="cpu").to(x) + torch.rand_like(x)
            return self.weight * x + self.alpha * (noise + self.weight * x)

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        model = NoisyModel(device)
        x = torch.tensor(1., device=device)
        torch.manual_seed(73)
        for _ in range(2):
            model(x)
        expected_next = (torch.rand(()), torch.rand_like(x))
        torch.manual_seed(73)
        correction, = compute_implicit_arch_gradient_correction(
            model=model, loss_fn=lambda pred, _: pred, arch_x=x, arch_y=x,
            arch_model_kwargs=None, train_x=x, train_y=x, train_model_kwargs=None,
            model_params=[model.weight], arch_params=[model.alpha],
            xi=0.1, eps=0.125, device=device, use_amp=False,
        )
        torch.testing.assert_close(correction, x.new_tensor(-0.1))
        torch.testing.assert_close(torch.rand(()), expected_next[0], rtol=0, atol=0)
        torch.testing.assert_close(torch.rand_like(x), expected_next[1], rtol=0, atol=0)


def test_implicit_probe_uses_batch_statistics_without_updating_running_buffers():
    from darts.training.perturbation_hessian import compute_implicit_arch_gradient_correction

    class NormalizedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(2)
            self.alpha = nn.Parameter(torch.tensor(0.5))

        def forward(self, x):
            return self.bn(x) * self.alpha

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        model = NormalizedModel().to(device)
        x = torch.tensor([[2., 1.], [4., 7.], [3., 4.]], device=device)
        y = torch.zeros_like(x)
        before = {k: v.clone() for k, v in model.named_buffers()}
        correction, = compute_implicit_arch_gradient_correction(
            model=model, loss_fn=nn.functional.mse_loss, arch_x=x + 50, arch_y=y,
            arch_model_kwargs=None, train_x=x, train_y=y, train_model_kwargs=None,
            model_params=[model.bn.weight], arch_params=[model.alpha], xi=0.1,
            eps=0.01, device=device, use_amp=False,
        )
        # Each feature's normalized variance is approximately one.
        torch.testing.assert_close(correction, x.new_tensor(-0.1 * 2**0.5), atol=1e-5, rtol=1e-4)
        for k, v in model.named_buffers():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        assert model.bn.track_running_stats
        model(x)
        assert model.bn.num_batches_tracked.item() == 1


def test_auxiliary_mixed_op_preserves_fair_routes_and_gradient_statistics():
    from darts.training.perturbation_hessian import _probe_state

    edge = MixedOp(8, 8, 12, ["Identity", "TimeConv"], use_hierarchical=False)
    edge.fair_weight_sampling = True
    edge._fair_op_queue = [1, 0]
    x = torch.randn(2, 12, 8, requires_grad=True)
    with _probe_state(edge):
        result = edge(x)
    result.sum().backward()
    assert edge._fair_op_queue == [1, 0]
    assert not edge.usage_counter.any()
    assert not edge.importance_observations.any()
    edge(x).sum().backward()
    assert edge._fair_op_queue == [1]
    assert edge.usage_counter.sum().item() == edge.importance_observations.sum().item() == 1


def test_half_precision_probe_normalizes_large_and_zero_gradients():
    from darts.training.perturbation_hessian import _perturbations

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        for magnitude in (0., 512.):
            grad = torch.tensor([magnitude, -magnitude], dtype=torch.float16, device=device)
            delta, unused = _perturbations([grad, None], 0.125, device)
            reference = nn.functional.normalize(grad.float(), dim=0) * 0.125
            torch.testing.assert_close(delta, reference.half())
            assert unused is None


def test_curvature_penalty_preserves_caller_graph_and_quadratic_derivative():
    from darts.training.perturbation_hessian import finite_difference_hessian_penalty

    class Quadratic(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.))
            self.alpha = nn.Parameter(torch.tensor(3.))

        def forward(self, x):
            noise = torch.rand_like(x) if self.training else 0.
            return self.alpha * (self.weight.square() * x + noise)

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        for training in (False, True):
            model = Quadratic().to(device).train(training)
            x = model.weight.new_tensor(1.)
            base = model(x)
            penalty = finite_difference_hessian_penalty(
                model=model, loss_fn=lambda prediction, _: prediction, arch_loss=base,
                arch_x=x, arch_y=x, arch_model_kwargs=None, train_x=x, train_y=x,
                train_model_kwargs=None, model_params=[model.weight], device=device,
                eps=0.125, use_amp=False,
            )
            torch.testing.assert_close(penalty, 2 * model.alpha, atol=2e-4, rtol=1e-5)
            grad_w, grad_a = torch.autograd.grad(base + penalty, (model.weight, model.alpha))
            torch.testing.assert_close(grad_w, 2 * model.weight * model.alpha)
            torch.testing.assert_close(grad_a, base / model.alpha + 2, atol=2e-4, rtol=1e-5)


def test_curvature_probe_restores_shared_modules_and_tied_slots():
    from darts.training.perturbation_hessian import finite_difference_hessian_penalty

    class SharedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(1, 1, bias=False)
            self.alias = self.first
            self.tied = nn.Linear(1, 1, bias=False)
            self.tied.weight = self.first.weight

        def forward(self, x):
            assert self.first.weight is self.tied.weight
            return self.first(x) + self.alias(x) + self.tied(x)

    model = SharedModel()
    original = model.first.weight
    x = torch.ones(1, 1)
    target = torch.zeros_like(x)
    base = nn.functional.mse_loss(model(x), target)
    penalty = finite_difference_hessian_penalty(
        model=model, loss_fn=nn.functional.mse_loss, arch_loss=base,
        arch_x=x, arch_y=target, arch_model_kwargs=None, train_x=x, train_y=target,
        train_model_kwargs=None, model_params=[original], device="cpu", eps=0.25, use_amp=False,
    )
    assert model.first.weight is model.alias.weight is model.tied.weight is original
    torch.testing.assert_close(penalty, torch.tensor(18.))
    torch.testing.assert_close(torch.autograd.grad(base + penalty, original)[0], 18 * original)


def test_amp_correction_resolves_small_fp32_linear_displacements():
    from darts.training.perturbation_hessian import compute_implicit_arch_gradient_correction

    class LinearProbe(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(1, 1, bias=False)
            nn.init.ones_(self.projection.weight)
            self.alpha = nn.Parameter(torch.ones(()))

        def forward(self, x):
            return self.alpha * self.projection(x)

    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        model = LinearProbe().to(device)
        x = torch.ones(1, 1, device=device)
        correction, = compute_implicit_arch_gradient_correction(
            model=model, loss_fn=lambda prediction, _: prediction.sum(),
            arch_x=x, arch_y=x, arch_model_kwargs=None, train_x=x, train_y=x,
            train_model_kwargs=None, model_params=[model.projection.weight],
            arch_params=[model.alpha], xi=0.1, eps=1e-4, device=device, use_amp=True,
        )
        torch.testing.assert_close(correction, x.new_tensor(-0.1), rtol=2e-4, atol=0)
