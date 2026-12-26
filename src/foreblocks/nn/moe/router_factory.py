"""Construct MoE routers from layer options before optional compilation."""

from foreblocks.nn.moe.routers import (
    AdaptiveNoisyTopKRouter,
    AuxiliaryTokenRouter,
    ContinuousTopKRouter,
    HashTopKRouter,
    LinearRouter,
    NoisyTopKRouter,
    Router,
    SoftDenseRouter,
    StraightThroughTopKRouter,
)


def build_router(
    *,
    d_model: int,
    num_experts: int,
    router_type: str,
    top_k: int,
    adaptive_k_head_dim: int,
    adaptive_k_tau: float,
    input_dropout: float,
    jitter: float,
    use_bias: bool,
    router_expert_bias_init: float,
    router_temperature: float,
    router_perturb_noise: float,
    router_hash_num_hashes: int,
    router_hash_num_buckets: int,
    router_hash_bucket_size: int,
    router_hash_seed: int,
    router_aux_num_aux: int,
) -> Router:

    common = dict(d_model=d_model, num_experts=num_experts, use_bias=use_bias)
    if router_type == "linear":
        return LinearRouter(**common)
    common["input_dropout"] = input_dropout
    if router_type in ("auxiliary_token", "token_conditioned_auxiliary"):
        conditioned = router_type == "token_conditioned_auxiliary"
        common["use_bias"] = use_bias and conditioned
        return AuxiliaryTokenRouter(
            **common,
            num_aux=router_aux_num_aux,
            token_conditioned=conditioned,
            temperature=router_temperature,
        )
    common["expert_bias_init"] = router_expert_bias_init
    if router_type == "soft_dense":
        return SoftDenseRouter(**common, temperature=router_temperature)
    common["jitter"] = jitter
    if router_type == "noisy_topk":
        return NoisyTopKRouter(**common)
    if router_type == "adaptive_noisy_topk":
        return AdaptiveNoisyTopKRouter(
            **common, max_k=top_k, k_head_dim=adaptive_k_head_dim, k_tau=adaptive_k_tau
        )
    if router_type == "st_topk":
        return StraightThroughTopKRouter(
            **common, top_k=top_k, temperature=router_temperature
        )
    if router_type in ("continuous_topk", "relaxed_sort_topk", "perturb_and_pick_topk"):
        noise = (
            max(router_perturb_noise, 1e-2)
            if router_type == "relaxed_sort_topk"
            else router_perturb_noise
        )
        return ContinuousTopKRouter(
            **common, top_k=top_k, temperature=router_temperature, perturb_std=noise
        )
    if router_type in ("hash_topk", "multi_hash_topk"):
        count = 1 if router_type == "hash_topk" else max(2, router_hash_num_hashes)
        return HashTopKRouter(
            **common,
            top_k=top_k,
            num_hashes=count,
            num_buckets=router_hash_num_buckets,
            bucket_size=router_hash_bucket_size,
            hash_seed=router_hash_seed,
        )
    raise ValueError(f"unsupported router_type '{router_type}'")
