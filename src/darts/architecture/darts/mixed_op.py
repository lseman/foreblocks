"""
MixedOp - Enhanced mixed operation for DARTS architecture search.

This module contains the MixedOp class which implements the searchable
operation with GDAS, DrNAS, and hierarchical search support.
"""

from __future__ import annotations

import copy
import math
from functools import partial
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from darts.search.metrics import _default_enable_flops

from ..common.probability import routing_logits
from ..ops.registry import FAMILY_TO_OPS, OP_REGISTRY, build_op

__all__ = ["MixedOp"]

class MixedOp(nn.Module):
    """Enhanced MixedOp using your existing operators with better search strategy"""

    _efficiency_cache: ClassVar[dict[Any, dict[str, float]]] = {}
    _flops_warning_emitted: bool = False

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        seq_length: int,
        available_ops: list[str] | None = None,
        drop_prob: float = 0.1,
        temperature: float = 1.0,
        use_gumbel: bool = True,
        num_nodes: int = 4,
        use_hierarchical: bool = True,
        adaptive_sampling: bool = True,
        group_temperature_mult: float = 1.5,
        min_group_temperature: float = 0.7,
        min_op_temperature: float = 0.3,
        group_min_prob: float = 0.03,
        competition_power: float = 1.25,
        adaptive_bias_scale: float = 0.15,
        performance_ema_decay: float = 0.95,
        pc_ratio: float = 0.25,
        use_drnas: bool = True,
        drnas_concentration: float = 8.0,
        use_fair_darts_hierarchical: bool = True,
        op_gdas: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        self.drop_prob = drop_prob
        self.temperature = temperature
        self.group_temperature_mult = group_temperature_mult
        self.min_group_temperature = min_group_temperature
        self.min_op_temperature = min_op_temperature
        self.group_temperature = max(
            temperature * self.group_temperature_mult, self.min_group_temperature
        )
        self.op_temperature = max(temperature, self.min_op_temperature)
        self.use_gumbel = use_gumbel
        self.op_gdas = bool(op_gdas)
        self.fair_weight_sampling = False
        self._fair_op_queue: list[int] = []
        self.record_search_statistics = True
        self.use_drnas = use_drnas
        self.drnas_concentration = max(drnas_concentration, 1e-3)
        self.use_fair_darts_hierarchical = use_fair_darts_hierarchical
        self.use_hierarchical = use_hierarchical
        self.importance_tracking_interval = 1
        self._importance_countdowns: dict[int, int] = {}
        self.adaptive_sampling = adaptive_sampling
        self.group_min_prob = group_min_prob
        self.competition_power = competition_power
        self.adaptive_bias_scale = adaptive_bias_scale
        self.performance_ema_decay = performance_ema_decay
        self.pc_ratio = float(min(max(pc_ratio, 0.0), 1.0))
        self.pc_darts_enabled = False
        self.narrow_candidate_execution = False

        # Operation map and family grouping, derived from the central
        # registry (op_registry.py) rather than duplicated literals.
        self.op_map = {
            name: partial(build_op, name, input_dim, latent_dim, seq_length)
            for name in OP_REGISTRY
        }
        self.operation_groups = {
            family: list(ops) for family, ops in FAMILY_TO_OPS.items()
        }

        # Initialize operations
        self.available_ops = self._validate_ops(available_ops)

        if use_hierarchical:
            self._init_hierarchical_search()
        else:
            self._init_flat_search()

        # Operation efficiency scores (for regularization) — static priors
        # from the registry, used as-is or as a fallback until/unless
        # ``_profile_flops`` replaces them with measured FLOPs.
        self.op_efficiency = {
            name: spec.efficiency for name, spec in OP_REGISTRY.items()
        }

        # Adaptive sampling weights
        if adaptive_sampling:
            # These values are persistent runtime statistics, not optimizable
            # model parameters.  Buffers still follow the module across
            # devices and remain part of the state dict without leaking into
            # parameter discovery or optimizer construction.
            self.register_buffer(
                "performance_tracker", torch.zeros(len(self.available_ops))
            )
            self.register_buffer("usage_counter", torch.zeros(len(self.available_ops)))
            self.register_buffer("importance_observations", torch.zeros(len(self.available_ops)))

        # Fallback operation
        self.fallback_idx = (
            self.available_ops.index("Identity")
            if "Identity" in self.available_ops
            else 0
        )

        # Output projection for dimension mismatch — pre-allocated so it is
        # registered as a proper parameter group and trained by the optimizer.
        self.output_proj: nn.Module = (
            nn.Linear(self.input_dim, self.latent_dim, bias=False)
            if self.input_dim != self.latent_dim
            else nn.Identity()
        )
        self._flops_profiled = False
        self._dynamic_efficiency_profiled = False
        self._profile_flops()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys,
        unexpected_keys, error_msgs,
    ):
        self._importance_countdowns.clear()
        if self.adaptive_sampling and prefix + "importance_observations" not in state_dict:
            # Earlier checkpoints tracked inverse activation energy.
            state_dict[prefix + "importance_observations"] = torch.zeros_like(
                self.importance_observations
            )
            if prefix + "performance_tracker" in state_dict:
                state_dict[prefix + "performance_tracker"] = torch.zeros_like(
                    self.performance_tracker
                )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs,
        )

    def _efficiency_cache_key(self) -> Any:
        return (
            tuple(self.available_ops),
            int(self.input_dim),
            int(self.latent_dim),
            int(self.seq_length),
        )

    def _profile_flops(self):
        """Profile operation FLOPs and convert them to normalized efficiency scores."""
        if self._flops_profiled:
            return

        self._apply_static_efficiency_priors()
        if not _default_enable_flops():
            return

        cache_key = self._efficiency_cache_key()
        if cache_key in MixedOp._efficiency_cache:
            self.op_efficiency.update(
                copy.deepcopy(MixedOp._efficiency_cache[cache_key])
            )
            self._dynamic_efficiency_profiled = True
            self._flops_profiled = True
            return

        try:
            from fvcore.nn import FlopCountAnalysis
        except Exception:
            return

        ref_param = next(self.parameters(), None)
        device = ref_param.device if ref_param is not None else torch.device("cpu")
        dtype = ref_param.dtype if ref_param is not None else torch.float32
        dummy = torch.zeros(
            2, self.seq_length, self.input_dim, device=device, dtype=dtype
        )

        inverse_scores: dict[str, float] = {}
        for op_name, op in zip(self.available_ops, self.ops):
            modes = [(module, module.training) for module in op.modules()]
            try:
                op.eval()
                flops = float(FlopCountAnalysis(op, dummy).total())
                if math.isfinite(flops) and flops > 0:
                    inverse_scores[op_name] = 1.0 / (flops / 1e9 + 1e-6)
            except Exception:
                continue
            finally:
                for module, training in modes:
                    module.training = training

        if inverse_scores:
            vals = list(inverse_scores.values())
            lo, hi = min(vals), max(vals)
            if hi - lo > 1e-12:
                profiled_eff = {
                    name: float((score - lo) / (hi - lo))
                    for name, score in inverse_scores.items()
                }
            else:
                profiled_eff = dict.fromkeys(inverse_scores, 1.0)

            self.op_efficiency.update(profiled_eff)
            MixedOp._efficiency_cache[cache_key] = copy.deepcopy(profiled_eff)
            self._dynamic_efficiency_profiled = True

        self._flops_profiled = True

    def _apply_static_efficiency_priors(self):
        """Reset efficiency scores to the registry's static priors.

        Used when FLOPs profiling is disabled or unavailable; higher means
        cheaper. See ``op_registry.OP_REGISTRY`` for the canonical values.
        """
        for op_name in self.available_ops:
            spec = OP_REGISTRY.get(op_name)
            self.op_efficiency[op_name] = spec.efficiency if spec else 0.5
        self._dynamic_efficiency_profiled = False
        self._flops_profiled = True

    def _validate_ops(self, ops):
        """Validate and filter available operations"""
        if not ops:
            return ["Identity", "DLinear", "TimeConv", "ResidualMLP", "TCN"]

        # Filter valid operations
        valid_ops = list(dict.fromkeys(op for op in ops if op in self.op_map))

        # Ensure minimum operations
        if not valid_ops or valid_ops == ["Identity"]:
            return ["Identity", "TimeConv"]
        if len(valid_ops) == 1:
            return ["Identity", valid_ops[0]]

        return valid_ops

    @torch.no_grad()
    def set_candidate_operations(self, names: list[str]) -> None:
        """Carry trained candidates, architecture logits and statistics into a new stage."""
        names = self._validate_ops(names)
        old_names = self.available_ops
        if names == old_names or (self.use_hierarchical and set(names) == set(old_names)):
            return
        modules = dict(zip(old_names, self.ops))
        reference = next(self.parameters())

        def remap(values, previous, current, initial):
            if previous == current:
                return values
            result = initial.to(values)
            if isinstance(values, nn.Parameter):
                result = nn.Parameter(result, requires_grad=values.requires_grad)
            for i, name in enumerate(current):
                if name in previous:
                    result[i] = values[previous.index(name)]
            return result

        self.available_ops = names
        if self.use_hierarchical:
            groups, logits, op_logits = (
                self.active_groups,
                self.group_alphas,
                self.op_alphas,
            )
            self._init_hierarchical_search(modules)
            self.group_alphas = remap(
                logits, list(groups), self.group_names, self.group_alphas
            )
            for group, ops in self.active_groups.items():
                if group in groups:
                    self.op_alphas[group] = remap(
                        op_logits[group], groups[group], ops, self.op_alphas[group]
                    )
        else:
            logits = self._alphas
            self._init_flat_search(modules)
            self._alphas = remap(logits, old_names, names, self._alphas)

        if self.adaptive_sampling:
            for attr in (
                "usage_counter",
                "performance_tracker",
                "importance_observations",
            ):
                values = getattr(self, attr)
                setattr(
                    self,
                    attr,
                    remap(
                        values,
                        old_names,
                        self.available_ops,
                        values.new_zeros(len(self.available_ops)),
                    ),
                )
        for name, op in zip(self.available_ops, self.ops):
            if name not in modules:
                op.to(reference).train(self.training)
        if self.use_hierarchical:
            self.op_alphas.to(reference)
        self.fallback_idx = (
            self.available_ops.index("Identity")
            if "Identity" in self.available_ops
            else 0
        )
        self._profile_flops()

    def _init_hierarchical_search(self, modules=None):
        """Initialize hierarchical search with group and operation level alphas"""
        self._fair_op_queue.clear()
        self._importance_countdowns.clear()
        # Group level parameters
        active_groups = {}
        for group_name, group_ops in self.operation_groups.items():
            group_valid_ops = [op for op in group_ops if op in self.available_ops]
            if group_valid_ops:
                active_groups[group_name] = group_valid_ops

        self.active_groups = active_groups
        self.group_names = list(active_groups.keys())

        # Group selection parameters
        self.group_alphas = nn.Parameter(torch.randn(len(self.group_names)) * 0.1)

        # Operation modules and parameters for each group
        self.op_alphas = nn.ParameterDict()

        self.op_to_group = {}  # Map operation to group index
        self.group_op_indices = {}  # Map group to operation indices

        self.ops = nn.ModuleList()
        all_ops = []
        for group_idx, (group_name, group_ops) in enumerate(active_groups.items()):
            # Create alpha parameters for this group
            self.op_alphas[group_name] = nn.Parameter(torch.randn(len(group_ops)) * 0.1)

            # Track mappings
            start_idx = len(all_ops)
            for local_idx, op in enumerate(group_ops):
                global_idx = start_idx + local_idx
                self.op_to_group[global_idx] = (group_idx, local_idx)
                self.ops.append(
                    modules[op] if modules and op in modules else self.op_map[op]()
                )
                all_ops.append(op)

            self.group_op_indices[group_name] = list(
                range(start_idx, start_idx + len(group_ops))
            )

        self.available_ops = all_ops
        self._flops_profiled = False
        if (
            modules is None
            and self.adaptive_sampling
            and hasattr(self, "performance_tracker")
        ):
            for attr in (
                "performance_tracker",
                "importance_observations",
                "usage_counter",
            ):
                values = getattr(self, attr)
                if values.numel() != len(all_ops):
                    setattr(self, attr, values.new_zeros(len(all_ops)))

    def _init_flat_search(self, modules=None):
        self._fair_op_queue.clear()
        self._importance_countdowns.clear()
        """Initialize flat search space"""
        self.ops = nn.ModuleList(modules[op] if modules and op in modules else self.op_map[op]()
                                 for op in self.available_ops)
        self._alphas = nn.Parameter(
            torch.randn(len(self.ops)) * 0.1
        )  # Use _alphas internally
        self._flops_profiled = False

    def _get_weights(self, top_k: int | None = None):
        """Get operation weights with optional top-k selection"""
        if self.use_hierarchical:
            return self._get_hierarchical_weights(top_k)
        else:
            return self._get_flat_weights(top_k)

    def _get_hierarchical_weights(self, top_k: int | None = None):
        """Get weights for hierarchical search"""
        # Keep group routing smoother than op-level routing to reduce early collapse.
        group_weights = F.softmax(routing_logits(self.group_alphas) / self.group_temperature, dim=0)
        if self.group_min_prob > 0:
            group_weights = group_weights.clamp_min(self.group_min_prob)
            group_weights = group_weights / group_weights.sum()

        group_scores = []
        selected_ops = []
        for group_name, group_weight in zip(self.group_names, group_weights):
            op_logits = self.op_alphas[group_name]
            if self.adaptive_sampling and self.training:
                op_indices = self.group_op_indices[group_name]
                perf_bias = (
                    torch.tanh(self.performance_tracker[op_indices])
                    * self.adaptive_bias_scale
                )
                op_logits = op_logits + perf_bias

            if self.use_fair_darts_hierarchical:
                # Fair mode: independent gates, then global normalization across all ops.
                op_scores = self._sample_op_weights(
                    op_logits,
                    independent_sigmoid=True,
                    normalize=False,
                )
                op_scores = op_scores / max(op_scores.numel(), 1)
            else:
                op_scores = self._sample_op_weights(
                    op_logits, independent_sigmoid=False
                )
                op_scores = op_scores.pow(self.competition_power)
                op_scores = op_scores / op_scores.sum().clamp_min(1e-8)

            selected_ops.extend(self.group_op_indices[group_name])
            group_scores.append(group_weight * op_scores)

        if not group_scores:
            return []

        weight_tensor = torch.cat(group_scores).clamp_min(1e-8)

        if top_k is not None and len(selected_ops) > top_k:
            top_vals, top_idx = torch.topk(weight_tensor, top_k)
            selected_ops = [selected_ops[i] for i in top_idx.tolist()]
            weight_tensor = top_vals

        weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-8)
        return list(zip(selected_ops, weight_tensor))

    def _get_flat_weights(self, top_k: int | None = None):
        """Get weights for flat search"""
        logits = self._alphas
        if self.adaptive_sampling and self.training:
            logits = (
                logits + torch.tanh(self.performance_tracker) * self.adaptive_bias_scale
            )

        weights = self._sample_op_weights(logits)

        weights = weights.pow(self.competition_power)
        weights = weights / weights.sum().clamp_min(1e-8)

        selected_ops = list(range(weights.numel()))
        if top_k is not None and len(selected_ops) > top_k:
            top_values, top_indices = torch.topk(weights, top_k)
            selected_ops = top_indices.tolist()
            weights = top_values / top_values.sum().clamp_min(1e-8)

        return list(zip(selected_ops, weights))

    def _sample_op_weights(
        self,
        logits: torch.Tensor,
        independent_sigmoid: bool = False,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Sample architecture weights with DrNAS Dirichlet or fallback soft relaxation."""
        logits = routing_logits(logits)
        if independent_sigmoid:
            if self.training and self.use_gumbel:
                u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
                logistic_noise = torch.log(u) - torch.log1p(-u)
                probs = torch.sigmoid((logits + logistic_noise) / self.op_temperature)
            else:
                probs = torch.sigmoid(logits / self.op_temperature)
            probs = probs.clamp_min(1e-8)
            if normalize:
                probs = probs / probs.sum().clamp_min(1e-8)
            return probs

        probs = F.softmax(logits / self.op_temperature, dim=0)
        probs = probs.clamp_min(1e-8)
        probs = probs / probs.sum().clamp_min(1e-8)
        if self.training and self.use_drnas:
            concentration = probs * self.drnas_concentration
            concentration = concentration.clamp_min(1e-4)
            dist = torch.distributions.Dirichlet(concentration, validate_args=False)
            return dist.rsample()

        if self.use_gumbel and self.training:
            return F.gumbel_softmax(logits, tau=self.op_temperature, hard=False)

        return probs

    def _ensure_output_dim(self, x: torch.Tensor) -> torch.Tensor:
        """Project to latent_dim if needed."""
        if x.shape[-1] != self.latent_dim:
            x = self.output_proj(x)
        return x

    def _fair_weight_forward(self, x: torch.Tensor) -> torch.Tensor:
        # Every full cycle covers the entire edge pool. Sampling on the host
        # permits Python module dispatch without reading a CUDA scalar.
        if not self._fair_op_queue:
            self._fair_op_queue = torch.randperm(len(self.ops), device="cpu").tolist()
        index = self._fair_op_queue.pop()
        output = self._ensure_output_dim(self.ops[index](x))
        return self._track_contribution(index, output)

    def sample_gdas_probabilities(self) -> torch.Tensor:
        logits = self.operation_probabilities().float().clamp_min(1e-30).log()

        tau = max(self.op_temperature, 1e-3)
        return F.gumbel_softmax(logits, tau=tau, hard=False, dim=0)

    def _gdas_forward(
        self, x: torch.Tensor, selection: tuple[torch.Tensor, int] | None = None
    ) -> torch.Tensor:
        if selection is None:
            soft = self.sample_gdas_probabilities()
            sampled_pos = int(soft.detach().argmax().item())
        else:
            soft, sampled_pos = selection
        op_global_idx = sampled_pos
        out = self.ops[op_global_idx](x)
        out = self._ensure_output_dim(out)

        # Straight-through scale: 1.0 in the forward pass, but the expression
        # carries a gradient w.r.t. soft[sampled_pos] (and thus the logits)
        # in the backward pass.  Divide by candidate count so total gradient
        # magnitude stays stable regardless of search-space size.
        n_candidates = soft.numel()
        probability = soft[sampled_pos]
        scale = 1 + (probability - probability.detach()) / (
            probability.detach() * n_candidates
        )
        return self._track_contribution(op_global_idx, out * scale)

    def forward(
        self, x: torch.Tensor, top_k: int | None = None, *,
        gdas_selection: tuple[torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """Enhanced forward with better operation selection"""
        if self.op_gdas and self.training:
            if self.fair_weight_sampling:
                return self._fair_weight_forward(x)
            return self._gdas_forward(x, gdas_selection)

        op_weights = self._get_weights(top_k)

        if not op_weights:
            # Fallback to identity or first operation
            fallback_out = self.ops[self.fallback_idx](x)
            return self._ensure_output_dim(fallback_out)

        outputs = []
        total_weight: torch.Tensor | None = None

        # PC-DARTS must compare every candidate on the same sampled channels.
        # The previous per-operation sampling introduced avoidable ranking noise
        # and accidentally affected every dense DARTS variant.
        channel_mask: torch.Tensor | None = None
        if (
            self.pc_darts_enabled
            and self.training
            and 0.0 < self.pc_ratio < 1.0
            and x.size(-1) > 1
            and self.input_dim == self.latent_dim == x.size(-1)
        ):
            channels = int(x.size(-1))
            active_channels = max(1, int(round(channels * self.pc_ratio)))
            if active_channels < channels:
                indices = torch.randperm(channels, device=x.device)[:active_channels]
                channel_mask = torch.zeros(channels, device=x.device, dtype=torch.bool)
                channel_mask[indices] = True

        # Precompute DropPath keep/drop decisions on the host in one shot so the
        # per-op loop below never issues a GPU→CPU ``.item()`` sync (each sync
        # stalls the CUDA pipeline). Drawing on CPU is equivalent in
        # distribution to the previous per-op ``torch.rand(...).item()`` call.
        if self.training and self.drop_prob > 0.0:
            drop_mask = (torch.rand(len(op_weights)) < self.drop_prob).tolist()
        else:
            drop_mask = [False] * len(op_weights)

        sampled_input = None
        if channel_mask is not None and self.narrow_candidate_execution:
            sampled_input = x.index_select(-1, indices)
        masked_input = None
        def run_candidate(op_idx):
            nonlocal masked_input
            op = self.ops[op_idx]
            if sampled_input is not None and getattr(op, "supports_partial_channels", False):
                return op(sampled_input, channels=indices).to(x.dtype)
            if channel_mask is None:
                return self._ensure_output_dim(op(x))
            if masked_input is None:
                masked_input = x.masked_fill(~channel_mask, 0)
            out = self._ensure_output_dim(op(masked_input))
            return out.index_select(-1, indices).to(torch.promote_types(out.dtype, x.dtype))

        for path_idx, (op_idx, weight) in enumerate(op_weights):
            if drop_mask[path_idx]:
                continue
            try:
                out = run_candidate(op_idx)
            except Exception as e:
                op_name = self.available_ops[op_idx]
                raise RuntimeError(
                    f"MixedOp forward failed for operation '{op_name}' (index={op_idx})"
                ) from e

            outputs.append(self._track_contribution(op_idx, out * weight))
            # Accumulate the normaliser as a tensor; dividing once at the end
            # avoids a per-op ``.item()`` sync (see DropPath note above).
            total_weight = weight if total_weight is None else total_weight + weight

        if outputs and total_weight is not None:
            result = sum(outputs) / total_weight.clamp_min(1e-6)
        else:
            result = run_candidate(self.fallback_idx)
        if channel_mask is not None:
            return x.to(result.dtype).index_copy(-1, indices, result)
        return result

    def _track_contribution(self, op_idx: int, contribution: torch.Tensor) -> torch.Tensor:
        if self.adaptive_sampling and self.training and self.record_search_statistics:
            self.usage_counter[op_idx].add_(1)
            if contribution.requires_grad:
                value = contribution.detach()
                contribution.register_hook(
                    lambda grad: self._update_performance_tracker(op_idx, value, grad)
                )
        return contribution

    @torch.no_grad()
    def _update_performance_tracker(
        self, op_idx: int, contribution: torch.Tensor, grad: torch.Tensor,
    ) -> None:
        """Track the normalized first-order loss increase from removing an op."""
        if self.importance_tracking_interval > 1:
            remaining = self._importance_countdowns.get(op_idx, 0)
            if remaining:
                self._importance_countdowns[op_idx] = remaining - 1
                return
            self._importance_countdowns[op_idx] = self.importance_tracking_interval - 1
        value = contribution.reshape(-1).float()
        gradient = grad.reshape(-1).float()
        # Negative alignment means removing the contribution would raise loss.
        # Normalization makes the score insensitive to positive AMP loss scales.
        score = -F.cosine_similarity(value, gradient, dim=0)
        valid = torch.isfinite(score)
        previous = self.performance_tracker[op_idx]
        estimate = previous.lerp(score.to(previous), 1.0 - self.performance_ema_decay)
        previous.copy_(torch.where(valid, estimate, previous))
        self.importance_observations[op_idx].add_(valid)

    def _hierarchical_probability_vector(
        self, temperature: float = 1.0
    ) -> torch.Tensor:
        group_temp = max(self.group_temperature * temperature, 1e-6)
        op_temp = max(self.op_temperature * temperature, 1e-6)

        group_weights = F.softmax(routing_logits(self.group_alphas) / group_temp, dim=0)
        if self.group_min_prob > 0:
            group_weights = group_weights.clamp_min(self.group_min_prob)
            group_weights = group_weights / group_weights.sum().clamp_min(1e-8)

        scores = []
        for group_name, group_weight in zip(self.group_names, group_weights):
            logits = routing_logits(self.op_alphas[group_name]) / op_temp
            if self.use_fair_darts_hierarchical:
                op_scores = torch.sigmoid(logits)
                op_scores = op_scores.clamp_min(1e-8)
                op_scores = op_scores / max(op_scores.numel(), 1)
            else:
                op_scores = F.softmax(logits, dim=0).clamp_min(1e-8)
                op_scores = op_scores.pow(self.competition_power)
                op_scores = op_scores / op_scores.sum().clamp_min(1e-8)
            scores.append(group_weight * op_scores)

        if not scores:
            return torch.zeros(0, device=self.group_alphas.device)

        out = torch.cat(scores, dim=0).clamp_min(1e-8)
        return out / out.sum().clamp_min(1e-8)

    def operation_probabilities(self, temperature: float = 1.0) -> torch.Tensor:
        """Differentiable deterministic routing weights in candidate order."""
        if self.use_hierarchical:
            return self._hierarchical_probability_vector(temperature)
        temp = max(self.op_temperature * temperature, 1e-6)
        weights = F.softmax(routing_logits(self._alphas) / temp, dim=0).clamp_min(1e-8)
        weights = weights.pow(self.competition_power)
        return weights / weights.sum().clamp_min(1e-8)

    def get_alphas(self, temperature=1.0, detach=True):
        weights = self.operation_probabilities(float(temperature))
        return weights.detach() if detach else weights

    def get_entropy_loss(self) -> torch.Tensor:
        """Get entropy loss for exploration"""
        if self.use_hierarchical:
            probs = self._hierarchical_probability_vector(temperature=1.0)
            total_entropy = -(probs * torch.log(probs + 1e-8)).sum()
            # Mild sparsity pressure inside groups to reduce vote dispersion.
            l1_term = sum(routing_logits(alpha).abs().mean() for alpha in self.op_alphas.values())
            return -0.01 * total_entropy + 1e-4 * l1_term

        probs = self.operation_probabilities()
        total_entropy = -(probs * torch.log(probs + 1e-8)).sum()
        return -0.01 * total_entropy  # Encourage exploration

    def set_temperature(self, temp: float):
        """Set temperature for Gumbel softmax"""
        self.temperature = max(temp, 0.1)  # Prevent too low temperature
        self.op_temperature = max(temp, self.min_op_temperature)
        self.group_temperature = max(
            temp * self.group_temperature_mult, self.min_group_temperature
        )

    def set_drnas_concentration(self, concentration: float) -> None:
        """Update the DrNAS Dirichlet concentration parameter."""
        self.drnas_concentration = max(float(concentration), 1e-3)

    def get_operation_statistics(self) -> dict[str, Any]:
        """Get statistics about operation usage and performance"""
        stats = {}

        if self.adaptive_sampling:
            rows = torch.stack((self.usage_counter, self.performance_tracker)).T.cpu().tolist()
            for op_name, (usage, performance) in zip(self.available_ops, rows):
                stats[op_name] = {
                    "usage_count": usage,
                    "avg_performance": performance,
                    "efficiency": self.op_efficiency.get(op_name, 0.5),
                }

        return stats

    def describe(self, top_k: int = 3) -> dict[str, float]:
        """Return top-k operations and their weights for inspection"""
        alphas = self.get_alphas().cpu()
        topk_vals, topk_idx = torch.topk(alphas, min(top_k, len(alphas)))
        return {
            self.available_ops[i]: round(w, 4)
            for i, w in zip(topk_idx.tolist(), topk_vals.tolist())
        }

    def get_raw_alphas(self):
        """Get raw alpha parameters for debugging/analysis"""
        if self.use_hierarchical:
            return {
                "group_alphas": self.group_alphas.detach(),
                "op_alphas": {
                    name: alpha.detach() for name, alpha in self.op_alphas.items()
                },
            }
        else:
            return {"alphas": self._alphas.detach()}
