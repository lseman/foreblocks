"""foreblocks.nn.moe.dispatchers.

Token packing and scatter for Mixture-of-Experts routing.

Packs token-to-expert assignments by expert index without capacity pruning,
and provides scatter-back for accumulating expert outputs. Supports both token-choice
(every token picks top-K experts) and expert-choice (every expert picks top tokens)
routing modes with hard or soft capacity limits. Use when building custom MoE layers
that need vectorized packing without dropping tokens.

Core API:
- DroplessPackedDispatcher: token-choice dispatcher that preserves every assignment
- ExpertChoiceDispatcher: expert-choice dispatcher with per-expert token selection

"""

from __future__ import annotations

import math

import torch


class DroplessPackedDispatcher:
    def __init__(self, num_experts: int, top_k: int, capacity_factor: float = 1.25):
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.capacity_factor = float(capacity_factor)

    def pack(
        self,
        x_flat: torch.Tensor,  # [T, D]
        topk_p: torch.Tensor,  # [T, K]
        topk_i: torch.Tensor,  # [T, K]
        capacity_factor: float | None = None,
        soft_capacity: bool = False,
        expert_usage: torch.Tensor | None = None,
        soft_capacity_min: float = 0.5,
        soft_capacity_max: float = 2.0,
        filter_zero_weights: bool = False,
    ):
        device = x_flat.device
        T, D = x_flat.shape
        K = topk_i.shape[1]
        S = T * K
        if S == 0:
            empty = x_flat.new_zeros((0, D))
            empty_long = x_flat.new_zeros((0,), dtype=torch.long)
            empty_offsets = x_flat.new_zeros((self.num_experts + 1,), dtype=torch.long)
            return (
                empty,
                x_flat.new_empty((0, 1)),
                empty_long,
                empty_long,
                empty_offsets,
                0,
            )

        experts = topk_i.reshape(-1)
        weights = topk_p.reshape(-1)
        if filter_zero_weights:
            routes = (weights > 0).nonzero(as_tuple=True)[0]
            order = experts.index_select(0, routes).argsort(stable=True)
            routes = routes.index_select(0, order)
        else:
            routes = experts.argsort(stable=True)
        experts_sorted = experts.index_select(0, routes)
        weights_sorted = weights.index_select(0, routes)
        tokens_sorted = routes // K

        # Sorted expert IDs let us find even empty segments without a CUDA
        # bincount (which synchronizes to determine its output size).
        boundaries = torch.arange(
            self.num_experts + 1, device=device, dtype=experts.dtype
        )
        offsets = torch.searchsorted(experts_sorted, boundaries)

        # Pack inputs and weights
        packed_x = x_flat.index_select(0, tokens_sorted)  # [S, D]
        packed_w = weights_sorted.unsqueeze(1)  # [S, 1]

        del capacity_factor, soft_capacity, expert_usage
        del soft_capacity_min, soft_capacity_max
        del filter_zero_weights
        return packed_x, packed_w, experts_sorted, tokens_sorted, offsets, 0

    @staticmethod
    def scatter_back(
        out_accum: torch.Tensor, packed_y: torch.Tensor, tokens_seq: torch.Tensor
    ):
        out_accum.index_add_(0, tokens_seq, packed_y)
        return out_accum


class ConfidenceCapacityDispatcher(DroplessPackedDispatcher):
    def pack(
        self,
        x_flat: torch.Tensor,
        topk_p: torch.Tensor,
        topk_i: torch.Tensor,
        capacity_factor: float | None = None,
        soft_capacity: bool = False,
        expert_usage: torch.Tensor | None = None,
        soft_capacity_min: float = 0.5,
        soft_capacity_max: float = 2.0,
        filter_zero_weights: bool = False,
    ):
        packed_x, packed_w, experts, tokens, offsets, _ = super().pack(
            x_flat, topk_p, topk_i, filter_zero_weights=filter_zero_weights
        )
        assignment_count = int(experts.numel())
        if assignment_count == 0:
            return packed_x, packed_w, experts, tokens, offsets, 0

        token_count = int(x_flat.size(0))
        routes_per_token = int(topk_i.size(1))
        factor = self.capacity_factor if capacity_factor is None else capacity_factor
        total_capacity = math.ceil(token_count * routes_per_token * float(factor))
        base_capacity = total_capacity / max(self.num_experts, 1)
        if soft_capacity and expert_usage is not None:
            usage = expert_usage.float().clamp_min(1e-6)
            scale = usage / usage.sum().clamp_min(1e-12) * self.num_experts
            scale = scale.clamp(min=soft_capacity_min, max=soft_capacity_max)
            capacities = (base_capacity * scale).ceil().long().clamp_min(1)
        else:
            capacities = torch.full(
                (self.num_experts,),
                max(1, math.ceil(base_capacity)),
                dtype=torch.long,
                device=x_flat.device,
            )

        # Stable grouping preserves descending confidence within each expert.
        by_weight = packed_w[:, 0].argsort(descending=True, stable=True)
        grouped = experts[by_weight].argsort(stable=True)
        ranked = by_weight[grouped]
        rank_in_expert = (
            torch.arange(assignment_count, device=experts.device) - offsets[experts]
        )
        kept = ranked[rank_in_expert < capacities[experts]]
        experts = experts.index_select(0, kept)
        tokens = tokens.index_select(0, kept)
        packed_x = packed_x.index_select(0, kept)
        packed_w = packed_w.index_select(0, kept)
        offsets = torch.searchsorted(
            experts,
            torch.arange(
                self.num_experts + 1, device=experts.device, dtype=experts.dtype
            ),
        )
        return (
            packed_x,
            packed_w,
            experts,
            tokens,
            offsets,
            assignment_count - int(kept.numel()),
        )


class ExpertChoiceDispatcher:
    def __init__(
        self,
        num_experts: int,
        top_k: int,
        capacity_factor: float = 1.25,
        tokens_per_expert: int | None = None,
    ):
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.capacity_factor = float(capacity_factor)
        self.tokens_per_expert = (
            int(tokens_per_expert) if tokens_per_expert is not None else None
        )

    def _resolve_tokens_per_expert(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        if self.tokens_per_expert is not None:
            return min(self.tokens_per_expert, num_tokens)
        # Keep default assignment volume close to token-choice mode.
        inferred = math.ceil(
            num_tokens * self.top_k * self.capacity_factor / max(self.num_experts, 1)
        )
        return max(1, min(inferred, num_tokens))

    def pack(self, x_flat: torch.Tensor, logits: torch.Tensor):
        device = x_flat.device
        T, D = x_flat.shape
        E = logits.size(-1)
        cap = self._resolve_tokens_per_expert(T)
        if T == 0 or E == 0 or cap == 0:
            empty = x_flat.new_zeros((0, D))
            empty_long = x_flat.new_zeros((0,), dtype=torch.long)
            empty_offsets = x_flat.new_zeros((E + 1,), dtype=torch.long)
            return (
                empty,
                x_flat.new_empty((0, 1)),
                empty_long,
                empty_long,
                empty_offsets,
                0,
            )

        # Per-expert top tokens: logits [T, E] -> [E, T]
        expert_logits = logits.transpose(0, 1).contiguous()
        top_v, top_tok = torch.topk(expert_logits, k=cap, dim=-1, sorted=False)

        experts_seq = (
            torch.arange(E, device=device, dtype=torch.long)
            .unsqueeze(1)
            .expand(-1, cap)
            .reshape(-1)
        )
        tokens_seq = top_tok.reshape(-1)
        packed_x = x_flat.index_select(0, tokens_seq)

        # Token-wise normalize selected expert scores into combine weights.
        flat_scores = top_v.reshape(-1)
        if flat_scores.dtype in (torch.float16, torch.bfloat16):
            flat_scores = flat_scores.float()
        limit = torch.finfo(flat_scores.dtype).max
        flat_scores = flat_scores.clamp(-limit, limit)
        # A per-token shift preserves softmax even for large negative logits.
        maxima = flat_scores.new_full((T,), -torch.inf)
        maxima.scatter_reduce_(0, tokens_seq, flat_scores.detach(), reduce="amax")
        flat_exp = (flat_scores - maxima.index_select(0, tokens_seq)).exp()
        token_denom = flat_exp.new_zeros((T,))
        token_denom.index_add_(0, tokens_seq, flat_exp)
        flat_w = flat_exp / token_denom.index_select(0, tokens_seq)
        packed_w = flat_w.to(dtype=x_flat.dtype).unsqueeze(1)

        offsets = torch.arange(
            0, (E + 1) * cap, step=cap, device=device, dtype=torch.long
        )

        # At full capacity each expert selected every token.
        not_selected = 0 if cap == T else int((token_denom == 0).sum().item())

        return packed_x, packed_w, experts_seq, tokens_seq, offsets, not_selected

    @staticmethod
    def scatter_back(
        out_accum: torch.Tensor, packed_y: torch.Tensor, tokens_seq: torch.Tensor
    ):
        out_accum.index_add_(0, tokens_seq, packed_y)
        return out_accum


__all__ = [
    "ConfidenceCapacityDispatcher",
    "DroplessPackedDispatcher",
    "ExpertChoiceDispatcher",
]
