"""Regression checks for MoE padding, routing, and caller precision contracts."""

import copy

import pytest
import torch

from foreblocks.nn.moe import layer as moe


@pytest.fixture
def make_moe(monkeypatch):
    monkeypatch.setattr(moe, "optimized_topk_routing", moe.eager_topk_routing)

    def make(**kwargs):
        options = dict(
            d_model=8,
            d_ff=16,
            num_experts=4,
            top_k=2,
            compile_router=False,
            use_grouped_kernel=False,
            use_fused_router_topk=False,
            jitter=0.0,
        )
        options.update(kwargs)
        return moe.MoEFeedForwardDMoE(**options)

    return make


@pytest.mark.parametrize("all_padding", [False, True])
def test_nan_padding_matches_zero_padding_gradients(make_moe, all_padding):
    model = make_moe().eval()
    reference = copy.deepcopy(model)
    mask = torch.tensor([[False, True, False], [True, False, True]])
    if all_padding:
        mask.fill_(True)
    x = torch.randn(2, 3, 8)
    dirty = x.masked_fill(mask[..., None], float("nan")).requires_grad_()
    clean = x.masked_fill(mask[..., None], 0).requires_grad_()
    y, aux = model(dirty, padding_mask=mask)
    expected, expected_aux = reference(clean, padding_mask=mask)
    torch.testing.assert_close(y, expected)
    assert torch.count_nonzero(y[mask]) == 0
    (y.square().sum() + aux).backward()
    (expected.square().sum() + expected_aux).backward()
    torch.testing.assert_close(dirty.grad, clean.grad)
    for parameter, other in zip(model.parameters(), reference.parameters()):
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            torch.testing.assert_close(parameter.grad, other.grad)


def test_soft_dense_matches_all_expert_reference(make_moe):
    model = make_moe(router_type="soft_dense", router_temperature=0.7).eval()
    x = torch.randn(2, 3, 8, requires_grad=True)
    y, _, state = model(x, return_router_state=True)
    flat = model.input_norm(x).reshape(-1, 8)
    probabilities = model.router(flat).top_p
    expected = sum(
        model.experts.forward_expert(i, flat) * probabilities[:, i : i + 1]
        for i in range(model.num_routed_experts)
    ).reshape_as(x)
    torch.testing.assert_close(y, expected)
    assert state.indices.shape == (6, 4)
    assert model._last_num_assignments == 24
    actual_grads = torch.autograd.grad(
        y.square().sum(), (x, *model.parameters()), allow_unused=True
    )
    reference_grads = torch.autograd.grad(
        expected.square().sum(), (x, *model.parameters()), allow_unused=True
    )
    for actual, reference in zip(actual_grads, reference_grads):
        if actual is not None:
            torch.testing.assert_close(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("autocast_dtype", [None, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("configuration", ["plain", "latent", "concat"])
@pytest.mark.parametrize("grouped", [False, True])
def test_cuda_padding_respects_caller_precision(
    make_moe, autocast_dtype, configuration, grouped
):
    options = {"use_grouped_kernel": grouped}
    if configuration == "latent":
        options.update(moe_use_latent=True, moe_latent_dim=4)
    elif configuration == "concat":
        options.update(num_shared=1, shared_combine="concat")
    model = make_moe(**options).cuda().eval()
    x = torch.randn(2, 3, 8, device="cuda", requires_grad=True)
    mask = torch.tensor([[False, True, False], [True, False, True]], device="cuda")
    router_dtypes = []
    hook = model.router.register_forward_hook(
        lambda module, args, out: router_dtypes.append(out.logits.dtype)
    )
    with torch.autocast(
        "cuda",
        dtype=autocast_dtype or torch.float16,
        enabled=autocast_dtype is not None,
    ):
        y, aux = model(x, padding_mask=mask)
        compact, _ = model(x[~mask].unsqueeze(0))
    hook.remove()
    assert router_dtypes == [autocast_dtype or torch.float32] * 2
    assert y.dtype == compact.dtype
    torch.testing.assert_close(y[~mask], compact.squeeze(0))
    assert torch.count_nonzero(y[mask]) == 0
    (y.float().square().sum() + aux.float()).backward()
    assert torch.isfinite(x.grad).all()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_bf16_autocast_helper_reports_active_policy():
    from foreblocks.nn.moe.utils import autocast_bf16_enabled

    assert not autocast_bf16_enabled("cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert autocast_bf16_enabled("cpu")
    with torch.autocast("cpu", dtype=torch.float16):
        assert not autocast_bf16_enabled("cpu")


@pytest.mark.parametrize("slots", [1, 4])
def test_token_conditioned_auxiliary_router_is_token_local(make_moe, slots):
    torch.manual_seed(13)
    model = make_moe(
        router_type="token_conditioned_auxiliary", router_aux_num_aux=slots
    )
    router = model.router
    x = torch.randn(5, 8)
    altered = x.clone()
    altered[2] = -x[2]
    logits = router(x).logits
    changed = router(altered).logits
    assert not torch.allclose(logits[2], changed[2])
    torch.testing.assert_close(logits[[0, 1, 3, 4]], changed[[0, 1, 3, 4]])
    logits.square().sum().backward()
    assert router.aux_tokens.grad.abs().sum() > 0


def test_expert_choice_normalizes_extreme_logits_and_gradients():
    from foreblocks.nn.moe.dispatchers import ExpertChoiceDispatcher

    logits = torch.tensor(
        [[-101.0, -102.0], [101.0, 102.0]], dtype=torch.double, requires_grad=True
    )
    x = torch.ones_like(logits)
    _, weights, experts, tokens, _, dropped = ExpertChoiceDispatcher(
        2, 2, tokens_per_expert=2
    ).pack(x, logits)
    expected = logits.softmax(1)[tokens, experts]
    torch.testing.assert_close(weights[:, 0], expected)
    grad = torch.arange(4, dtype=logits.dtype)
    actual_grad = torch.autograd.grad(weights[:, 0], logits, grad)[0]
    expected_grad = torch.autograd.grad(expected, logits, grad)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert dropped == 0


@pytest.mark.parametrize("filtered", [True, False])
def test_dropless_packing_preserves_stable_routes_and_gradients(filtered):
    from foreblocks.nn.moe.dispatchers import DroplessPackedDispatcher

    x = torch.randn(3, 7, requires_grad=True)
    weights = torch.tensor([[0.0, 1.0], [0.25, 0.75], [0.5, 0.5]], requires_grad=True)
    ids = torch.tensor([[2, 4], [2, 1], [4, 2]])
    dispatcher = DroplessPackedDispatcher(6, 2)
    packed, probs, experts, tokens, offsets, dropped = dispatcher.pack(
        x, weights, ids, filter_zero_weights=filtered
    )
    routes = [
        (i, j) for i in range(3) for j in range(2) if not filtered or weights[i, j] > 0
    ]
    routes.sort(key=lambda route: int(ids[route]))
    i, j = map(list, zip(*routes))
    expected = (x[i] * weights[i, j, None]).sum()
    torch.testing.assert_close(experts, ids[i, j])
    torch.testing.assert_close(tokens, torch.tensor(i))
    torch.testing.assert_close(
        offsets, torch.tensor([sum(int(v) < e for v in ids[i, j]) for e in range(7)])
    )
    assert dropped == 0
    for actual, ref in zip(
        torch.autograd.grad((packed * probs).sum(), (x, weights)),
        torch.autograd.grad(expected, (x, weights)),
    ):
        torch.testing.assert_close(actual, ref)


def test_router_reports_unclipped_logits_and_finite_half_precision_entropy():
    from foreblocks.nn.moe.routers import LinearRouter, NoisyTopKRouter

    x = torch.ones(1, 1, dtype=torch.float16)
    linear = LinearRouter(1, 3).half()
    noisy = NoisyTopKRouter(1, 3, jitter=0, clamp_range=(-1, 1)).half()
    with torch.no_grad():
        linear.router.weight.copy_(torch.tensor([[65504.0], [65504.0], [-65504.0]]))
        noisy.router.weight.copy_(linear.router.weight)
    output = linear(x)
    torch.testing.assert_close(output.router_entropy, torch.tensor(2.0).log())
    assert not output.router_entropy.requires_grad
    output = noisy(x, return_raw_logits=True)
    torch.testing.assert_close(output.raw_logits, linear.router(x))
    torch.testing.assert_close(output.logits, output.raw_logits.clamp(-1, 1))


@pytest.mark.parametrize("bucket", [[2, 2, 2], [2, 1, 2]])
def test_hash_collisions_dispatch_each_eligible_expert_once(make_moe, bucket):
    model = make_moe(
        router_type="multi_hash_topk",
        router_hash_bucket_size=3,
        router_hash_num_buckets=2,
        top_k=3,
    ).eval()
    with torch.no_grad():
        model.router.hash_tables.copy_(
            torch.tensor(bucket).expand_as(model.router.hash_tables)
        )
    x = torch.randn(2, 3, 8, requires_grad=True)
    actual, _, state = model(x, return_router_state=True)
    flat = model.input_norm(x).flatten(0, 1)
    logits = model.router.router(flat)
    experts = sorted(set(bucket))
    probabilities = (
        logits.softmax(-1)[:, experts]
        if len(experts) == 1
        else logits[:, experts].softmax(-1)
    )
    expected = sum(
        model.experts.forward_expert(expert, flat) * probabilities[:, i : i + 1]
        for i, expert in enumerate(experts)
    ).reshape_as(x)
    torch.testing.assert_close(actual, expected)
    assert model._last_num_assignments == flat.size(0) * len(experts)
    assert (state.per_token_k == len(experts)).all()
    for result in (actual, expected):
        assert torch.isfinite(result).all()
    parameters = (x, model.router.router.weight)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), parameters),
        torch.autograd.grad(expected.sum(), parameters),
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("kind", ["continuous", "straight_through"])
def test_temperature_routing_extreme_half_logits(kind):
    from foreblocks.nn.moe.routers import (
        ContinuousTopKRouter,
        StraightThroughTopKRouter,
    )

    cls = ContinuousTopKRouter if kind == "continuous" else StraightThroughTopKRouter
    router = cls(1, 3, 2, temperature=0.001, jitter=0).half().eval()
    with torch.no_grad():
        router.router.weight.copy_(torch.tensor([[100.0], [-100.0], [-100.0]]))
        router.expert_bias.copy_(torch.tensor([-65000.0, 0, 0]))
    x = torch.ones(1, 1, dtype=torch.float16, requires_grad=True)
    out = router(x, return_raw_logits=True)
    assert torch.isfinite(out.top_p).all()
    torch.testing.assert_close(out.top_p.sum(-1), torch.ones_like(x[:, 0]))
    out.top_p[:, 0].sum().backward()
    assert torch.isfinite(router.router.weight.grad).all()


def test_straight_through_router_uses_soft_surrogate_gradient():
    from foreblocks.nn.moe.routers import StraightThroughTopKRouter

    router = StraightThroughTopKRouter(4, 5, 3, jitter=0).eval()
    x = torch.randn(3, 4, requires_grad=True)
    out = router(x, return_raw_logits=True)
    weights = torch.randn_like(out.top_p)
    soft = router.router(x).softmax(-1).gather(1, out.top_i)
    torch.testing.assert_close(
        torch.autograd.grad((out.top_p * weights).sum(), x)[0],
        torch.autograd.grad((soft * weights).sum(), x)[0],
    )


def test_z_loss_squares_in_float32(make_moe):
    model = make_moe(z_loss_weight=0.01, moe_aux_loss_weight=0)
    logits = torch.full((3, 4), 1000, dtype=torch.float16, requires_grad=True)
    aux = model._compute_aux_loss(logits, 3, torch.arange(3))
    ref = 0.005 * logits.float().logsumexp(-1).square().mean()
    torch.testing.assert_close(aux, ref)
    torch.testing.assert_close(
        torch.autograd.grad(aux, logits)[0], torch.autograd.grad(ref, logits)[0]
    )


def test_expert_choice_balance_uses_expert_assignments(make_moe):
    model = make_moe(
        routing_mode="expert_choice", z_loss_weight=0, moe_aux_loss_weight=1
    ).eval()
    with torch.no_grad():
        model.router.router.weight.zero_()
        model.router.router.weight[0, 0] = 10
    # Each expert picks the same number of tokens regardless of the logits.
    x = torch.zeros(1, 8, 8)
    x[..., 0] = 1
    _, aux = model(x)
    torch.testing.assert_close(aux, aux.new_tensor(1.0))


def test_half_precision_expert_usage_large_assignment_counts(make_moe):
    model = make_moe(moe_num_groups=2).half().train()
    model.momentum.zero_()
    model.reset_stats()
    assert model.get_expert_stats()["usage_entropy"].item() == 0
    model._maybe_update_router_bias()
    assert torch.isfinite(model._get_router_expert_bias()).all()

    counts = torch.tensor([70000, 30000, 0, 0])
    assignments = torch.arange(4).repeat_interleave(counts)
    model._update_expert_usage_ema_from_assignments(assignments)
    stats = model.get_expert_stats()
    torch.testing.assert_close(
        stats["expert_usage"].float(), counts.float() / 100000, atol=3e-4, rtol=0
    )
    torch.testing.assert_close(
        stats["group_usage"], torch.tensor([1.0, 0.0]), atol=3e-4, rtol=0
    )
    assert torch.isfinite(stats["usage_entropy"])


def test_bfloat16_default_usage_momentum_still_updates(make_moe):
    model = make_moe().bfloat16()
    model._update_expert_usage_ema_from_assignments(torch.tensor([0, 0, 2, 2]))
    torch.testing.assert_close(model.expert_usage, torch.tensor([0.0005, 0, 0.0005, 0]))


def test_bfloat16_router_bias_changes_selection_at_large_logits(make_moe):
    model = make_moe(
        top_k=1, router_expert_bias_init=1.0, router_bias_update_rate=0.001
    ).bfloat16()
    model.expert_usage.copy_(torch.tensor([0.0, 0.2, 0.4, 0.4]))
    model._maybe_update_router_bias()
    bias = model._get_router_expert_bias()
    assert bias.dtype == torch.float32
    assert bias[0] > bias[2]
    # A BF16 addition at 64 would erase this difference between experts.
    model.input_norm = torch.nn.Identity()
    model.eval()
    with torch.no_grad():
        model.router.router.weight.fill_(8)
        _, _, state = model(
            torch.ones(1, 1, 8, dtype=torch.bfloat16), return_router_state=True
        )
    assert (state.logits == 64).all()
    assert bias[state.indices.item()] == bias.max()
    assert state.weights.item() == 0.25


@pytest.mark.parametrize("k", [1, 2])
def test_double_routing_weights_and_gradients(k):
    logits = torch.tensor(
        [[9999.0, 9999.0002, 9998.0]], dtype=torch.double, requires_grad=True
    )
    weights, indices = moe.eager_topk_routing(logits, k)
    selected = logits.gather(-1, indices)
    expected = (
        logits.softmax(-1).gather(-1, indices) if k == 1 else selected.softmax(-1)
    )
    torch.testing.assert_close(weights, expected, rtol=1e-13, atol=1e-13)
    actual_grad = torch.autograd.grad(weights[0, 0], logits, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected[0, 0], logits)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-13, atol=1e-13)


def test_soft_dense_half_small_temperature_finite():
    router = (
        moe.SoftDenseRouter(d_model=2, num_experts=3, temperature=0.001).half().eval()
    )
    with torch.no_grad():
        router.router.weight.fill_(100)
    output = router(torch.ones(2, 2, dtype=torch.float16), return_raw_logits=True)
    torch.testing.assert_close(output.top_p, torch.full_like(output.top_p, 1 / 3))


def test_hash_router_weights_invariant_to_common_logit_offset():
    router = moe.HashTopKRouter(
        d_model=1, num_experts=4, top_k=2, bucket_size=4, use_bias=True
    ).eval()
    x = torch.ones(1, 1)
    with torch.no_grad():
        router.router.weight.copy_(torch.arange(4.0).reshape(4, 1))
        before = router(x, return_raw_logits=True)
        router.router.bias.add_(9000)
        after = router(x, return_raw_logits=True)
    torch.testing.assert_close(before.top_i, after.top_i)
    torch.testing.assert_close(before.top_p, after.top_p, rtol=1e-7, atol=1e-7)


def test_adaptive_k_temperature_matches_sampling_and_policy_gradient(make_moe):
    torch.manual_seed(49)
    model = make_moe(router_type="adaptive_noisy_topk", adaptive_k_tau=0.25)
    router = model.router
    with torch.no_grad():
        router.k_logits.weight.zero_()
        router.k_logits.bias.copy_(torch.tensor([0.0, 0.5]))
        result = router(torch.zeros(8192, 8), return_raw_logits=True)
    expected = torch.tensor([0.0, 2.0]).softmax(0)
    frequency = (result.per_token_k == 2).float().mean()
    torch.testing.assert_close(frequency, expected[1], atol=0.02, rtol=0)

    model(torch.randn(2, 4, 8), tau=0.5)
    selected = model.last_per_token_k - 1
    reference = (router.k_logits.bias / 0.5).log_softmax(0)[selected]
    torch.testing.assert_close(model.last_log_prob_k, reference)
    reward = torch.linspace(-1, 1, selected.numel())
    loss = model.compute_adaptive_k_reinforce_loss(reward)
    grad = torch.autograd.grad(loss, router.k_logits.bias)[0]
    expected_grad = torch.autograd.grad(
        -(reference * reward).mean(), router.k_logits.bias
    )[0]
    torch.testing.assert_close(grad, expected_grad)


def test_adaptive_reinforce_empty_batch_preserves_baseline(make_moe):
    model = make_moe(router_type="adaptive_noisy_topk")
    usage = torch.tensor([0.7, 0.2, 0.1, 0.0])
    model.expert_usage.copy_(usage)
    bias = model.router.expert_bias.clone()
    model(torch.randn(2, 3, 8), padding_mask=torch.ones(2, 3, dtype=torch.bool))
    torch.testing.assert_close(model.expert_usage, usage)
    torch.testing.assert_close(model.router.expert_bias, bias)
    before = model.adaptive_k_baseline.clone()
    loss = model.compute_adaptive_k_reinforce_loss(torch.tensor(1.0))
    assert loss.item() == 0
    torch.testing.assert_close(model.adaptive_k_baseline, before)


def test_downstream_loss_trains_adaptive_k_without_sparsity_penalty(make_moe):
    model = make_moe(router_type="adaptive_noisy_topk", adaptive_k_sparsity_lambda=0)
    _, aux = model(torch.randn(2, 3, 8), downstream_loss=torch.tensor(1.0))
    grad = torch.autograd.grad(aux, model.router.k_logits.weight)[0]
    assert grad.abs().sum() > 0


def test_adaptive_rewards_match_routed_tokens_with_padding(make_moe):
    model = make_moe(
        router_type="adaptive_noisy_topk",
        adaptive_k_sparsity_lambda=0.4,
        z_loss_weight=0,
        moe_aux_loss_weight=0,
    )
    x = torch.randn(2, 4, 8)
    losses = torch.tensor(
        [[1.0, float("nan"), 2.0, 3.0], [float("nan"), 4.0, 5.0, 6.0]]
    )
    mask = losses.isnan()
    _, aux = model(x, padding_mask=mask, downstream_loss=losses)
    logs = model.last_log_prob_k
    reward = -losses[~mask] + 0.4 * (model.top_k - model.last_per_token_k)
    torch.testing.assert_close(aux, -(reward * logs).mean())
    before = model.adaptive_k_baseline.clone()
    external = losses[..., None].clone().requires_grad_()
    loss = model.compute_adaptive_k_reinforce_loss(external, detach_reward=False)
    torch.testing.assert_close(loss, -((losses[~mask] - before) * logs).mean())
    gradient = torch.autograd.grad(loss, external)[0].squeeze(-1)
    torch.testing.assert_close(gradient[~mask], -logs / logs.numel())
    assert (gradient[mask] == 0).all()
    baseline = model.adaptive_k_baseline.clone()
    with pytest.raises(ValueError, match="one reward"):
        model.compute_adaptive_k_reinforce_loss(torch.ones(2))
    torch.testing.assert_close(model.adaptive_k_baseline, baseline)


@pytest.mark.parametrize("model_dtype", [torch.float16, torch.bfloat16])
def test_mtp_preserves_target_precision_and_excludes_padding(make_moe, model_dtype):
    model = make_moe(mtp_num_heads=2, mtp_loss_weight=0.5).to(model_dtype)
    x = torch.randn(2, 3, 8, dtype=model_dtype)
    mask = torch.tensor([[False, True, False], [True, False, True]])
    targets = torch.full((2, 3, 2, 8), 512.125, dtype=torch.float64)
    targets[mask] = float("nan")
    targets.requires_grad_()
    output, aux = model(x, padding_mask=mask, mtp_targets=targets)
    expected = (
        0.5 * (model.mtp_heads(output[~mask]).double() - targets[~mask]).square().mean()
    )
    torch.testing.assert_close(model.last_mtp_loss, expected)
    assert torch.isfinite(aux)
    grad = torch.autograd.grad(aux, targets)[0]
    ref_grad = torch.autograd.grad(expected, targets)[0]
    torch.testing.assert_close(grad, ref_grad)


def test_mtp_rejects_swapped_batch_and_time(make_moe):
    model = make_moe(mtp_num_heads=2, mtp_loss_weight=0.5)
    with pytest.raises(ValueError, match="batch and length"):
        model(torch.randn(2, 3, 8), mtp_targets=torch.randn(3, 2, 2, 8))


@pytest.mark.parametrize(
    "kind,count,expected",
    [("hash_topk", 4, 1), ("multi_hash_topk", 1, 2), ("multi_hash_topk", 4, 4)],
)
def test_router_hash_counts(make_moe, kind, count, expected):
    assert (
        make_moe(router_type=kind, router_hash_num_hashes=count).router.num_hashes
        == expected
    )


@pytest.mark.parametrize(
    "kind,noise,expected",
    [
        ("continuous_topk", 0, 0),
        ("perturb_and_pick_topk", 0.005, 0.005),
        ("relaxed_sort_topk", 0, 0.01),
        ("relaxed_sort_topk", 0.2, 0.2),
    ],
)
def test_router_noise_floor(make_moe, kind, noise, expected):
    assert (
        make_moe(router_type=kind, router_perturb_noise=noise).router.perturb_std
        == expected
    )
