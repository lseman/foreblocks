"""Configuration and trust-region state for the TPE sampler."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# -----------------------------------------------------------------------------
# Sampler Options (quick reference)
# -----------------------------------------------------------------------------
# Core: gamma (callable or float), gamma_strategy, dual_gamma, gamma_exploit,
#       gamma_explore, exploit_candidate_frac, n_startup_trials, n_ei_candidates
# Bandwidth: bandwidth_factor, min_bandwidth, min_bandwidth_factor,
#            bandwidth_exponent, consider_magic_clip, covariance_shrinkage
# Priors: prior_weight, prior_mix_weight, consider_prior
# Categorical: categorical_bw, categorical_kernel, categorical_distance,
#              categorical_embedding_dim, categorical_embedding_min_obs,
#              categorical_graphs, categorical_distance_func,
#              combinatorial_mode, combinatorial_min_obs,
#              combinatorial_keep_frac, combinatorial_min_keep,
#              combinatorial_sharpen_max
# Ints: int_discrete_threshold
# Budgets: max_budget, split_budget_correction, weight_power, weights_func,
#          time_weight_decay
# Joint: joint_conditional, multivariate, group_multivariate
#        joint_per_component_bandwidth, joint_component_bw_rule,
#        joint_component_bw_neighbors
# Constraints: hard_constraints, soft_constraints, soft_penalty_weight,
#              constraint_max_attempts, ctpe_constraints,
#              constraint_repair_attempts, constraint_rejection_max,
#              constraint_violation_penalty, constraint_logging
# Batch: batch_strategy, penalization_power, acq_cache_size, constant_liar,
#        liar_strategy, liar_quantile, liar_adaptive, liar_adaptive_threshold,
#        liar_adaptive_strategy_small
#        use_qlogei, use_qnei, q_fantasies, q_fantasy_noise, q_fantasy_weight
# Other: consider_endpoints, seed, verbose, local_bandwidth, local_bandwidth_k,
#        multi_scale, recent_frac, exploit_frac, explore_frac, copula_joint,
#        max_bandwidth_factor, kde_cache_size, smooth_startup, use_ei, ei_k,
#        use_ucb, ucb_kappa, gp_ucb_max_obs, acq_log_space, acq_softplus,
#        quasi_random_startup,
#        quasi_random_method, hybrid_local_search, local_search_top_k,
#        local_search_steps, blocking_unblock_after, blocking_min_obs


@dataclass
class _ParamInfo:
    name: str
    typ: str  # 'float' | 'int' | 'choice'
    rng: Any
    transform: str | None = None
    log_range: tuple[float, float] | None = None
    condition_parent: str | None = None
    condition_values: set | None = None
    joint_group: str | None = None
    embedding: dict[Any, np.ndarray] | None = None


@dataclass
class TrustRegion:
    """
    Trust region for TuRBO-style optimization.

    Supports both global (single scalar) and per-parameter trust regions.
    Per-parameter mode (TuRBO 2.0 style) maintains individual lengths
    for each continuous parameter, shrinking only the "hard" parameters
    that are not contributing to improvement.
    """

    center: np.ndarray
    lengths: np.ndarray  # Per-parameter lengths (one per continuous param)
    success_count: int = 0
    failure_count: int = 0
    success_tolerance: int = 3
    failure_tolerance: int = 5
    min_length: float = 0.01
    expand_factor: float = 2.0
    shrink_factor: float = 0.5
    param_names: list[str] = field(default_factory=list)  # Names of continuous params
    per_param_shrink: bool = True  # TuRBO 2.0: shrink per-param independently

    @classmethod
    def create(
        cls,
        param_names: list[str],
        length: float = 1.0,
        min_length: float = 0.01,
        per_param_shrink: bool = True,
    ) -> TrustRegion:
        """
        Create a trust region with per-parameter lengths.

        Args:
            param_names: Names of the continuous (float/int) params.
            length: Initial length as fraction of domain.
            min_length: Minimum length per param.
            per_param_shrink: If True, use TuRBO 2.0 style per-param shrink.
                              If False, use global scalar shrink (TuRBO 1.0).
        """
        n = len(param_names)
        lengths = np.full(n, length, dtype=float)
        return cls(
            center=np.zeros(n, dtype=float),
            lengths=lengths,
            min_length=min_length,
            param_names=param_names,
            per_param_shrink=per_param_shrink,
        )

    @property
    def effective_length(self) -> float:
        """Geometric mean of per-parameter lengths (scalar summary)."""
        if self.per_param_shrink:
            return float(np.exp(np.mean(np.log(np.maximum(self.lengths, 1e-12)))))
        return float(self.lengths[0]) if self.lengths.size > 0 else 0.5

    def update(self, improved: bool) -> None:
        """
        Update trust region based on whether the new config improved.

        For per-parameter mode, call `update_per_param` instead.
        """
        if improved:
            self.success_count += 1
            self.failure_count = 0
            if self.success_count >= self.success_tolerance:
                self.lengths = np.minimum(self.lengths * self.expand_factor, 1.0)
                self.success_count = 0
        else:
            self.failure_count += 1
            self.success_count = 0
            if self.failure_count >= self.failure_tolerance:
                # Uniform shrink for global mode
                self.lengths = np.maximum(
                    self.lengths * self.shrink_factor, self.min_length
                )
                self.failure_count = 0

    def update_per_param(
        self,
        improved: bool,
        config: dict[str, Any],
        param_info_map: dict[str, Any],
        numeric_bounds_fn: Callable[[str], tuple[float, float]],
    ) -> None:
        """
        TuRBO 2.0 style per-parameter trust region update.

        Args:
            improved: Whether the new config improved over previous best.
            config: The new configuration.
            param_info_map: Dict mapping param name to _ParamInfo.
            numeric_bounds_fn: Function(param) -> (lo, hi) in model space.
        """
        if improved:
            self.success_count += 1
            self.failure_count = 0
            if self.success_count >= self.success_tolerance:
                self.lengths = np.minimum(self.lengths * self.expand_factor, 1.0)
                self.success_count = 0
        else:
            self.failure_count += 1
            self.success_count = 0
            if self.failure_count >= self.failure_tolerance:
                # Per-parameter shrink: only shrink params where
                # the candidate was explored but didn't help
                for i, param in enumerate(self.param_names):
                    if param not in config:
                        continue

                    info = param_info_map.get(param)
                    if info is None:
                        continue

                    lo, hi = numeric_bounds_fn(param)
                    span = max(hi - lo, 1e-12)
                    center_val = float(self.center[i])
                    config_val = float(config[param])

                    # TuRBO 2.0 logic: shrink params where the candidate
                    # is farther from center than half the trust region,
                    # indicating unproductive exploration in that direction
                    dist_from_center = abs(config_val - center_val)
                    half_length = 0.5 * float(self.lengths[i]) * span

                    if dist_from_center > 0.5 * half_length:
                        self.lengths[i] = max(
                            float(self.lengths[i] * self.shrink_factor), self.min_length
                        )
                self.failure_count = 0


@dataclass
class TPEConf:
    """
    Single config container for TPE.
    Use with `TPE.from_config(config_space, conf)`.
    """

    gamma: dict[str, Any] = field(
        default_factory=lambda: {
            "gamma": 0.15,
            "gamma_strategy": "sqrt",
            "dual_gamma": False,
            "gamma_exploit": 0.10,
            "gamma_explore": 0.30,
            "exploit_candidate_frac": 0.7,
        }
    )
    bandwidth: dict[str, Any] = field(
        default_factory=lambda: {
            "bandwidth_factor": 0.8,
            "min_bandwidth": 1e-3,
            "min_bandwidth_factor": 0.05,
            "bandwidth_exponent": 0.7,
            "consider_magic_clip": True,
            "covariance_shrinkage": "none",
            "max_bandwidth_factor": None,
            "bandwidth_cv_enabled": False,
            "bandwidth_cv_min_obs": 15,
            "bandwidth_cv_n_candidates": 20,
            "bandwidth_cv_cache_size": 50,
            "local_bandwidth": False,
            "local_bandwidth_k": 7,
        }
    )
    prior: dict[str, Any] = field(
        default_factory=lambda: {
            "prior_weight": 0.1,
            "prior_mix_weight": 0.15,
            "prior_mix_min": 0.01,
            "prior_mix_decay": 25.0,
            "consider_prior": True,
        }
    )
    constraints: dict[str, Any] = field(
        default_factory=lambda: {
            "hard_constraints": None,
            "soft_constraints": None,
            "soft_penalty_weight": 1.0,
            "constraint_max_attempts": 30,
            "ctpe_constraints": False,
            "constraint_repair_attempts": 30,
            "constraint_rejection_max": 120,
            "constraint_violation_penalty": None,
            "constraint_logging": False,
        }
    )
    batch: dict[str, Any] = field(
        default_factory=lambda: {
            "batch_strategy": "diversity",
            "penalization_power": 2.0,
            "acq_cache_size": 0,
            "constant_liar": False,
            "liar_strategy": "mean",
            "liar_quantile": 0.8,
            "liar_adaptive": True,
            "liar_adaptive_threshold": 10,
            "liar_adaptive_strategy_small": "worst",
            "use_qlogei": False,
            "use_qnei": False,
            "q_fantasies": 16,
            "q_fantasy_noise": 1e-6,
            "q_fantasy_weight": 1.0,
        }
    )
    trust_region: dict[str, Any] = field(
        default_factory=lambda: {
            "trust_region_enabled": True,
            "trust_region_init_length": 1.0,
            "trust_region_min_length": 0.01,
            "trust_region_success_tolerance": 3,
            "trust_region_failure_tolerance": 5,
            "trust_region_expand_factor": 2.0,
            "trust_region_shrink_factor": 0.5,
            "trust_region_restart_on_min_length": True,
            "trust_region_restart_center": "best",
        }
    )
    gp_surrogate: dict[str, Any] = field(
        default_factory=lambda: {
            "use_gp": False,
            "gp_ensemble_size": 3,
            "gp_subsample_frac": 0.8,
            "gp_kernel": "rbf",
            "gp_alpha": 1e-6,
            "gp_ei_xi": 0.0,
            "gp_min_observations": 5,
        }
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def to_kwargs(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out.update(dict(self.gamma))
        out.update(dict(self.bandwidth))
        out.update(dict(self.prior))
        out.update(dict(self.constraints))
        out.update(dict(self.batch))
        out.update(dict(self.trust_region))
        out.update(dict(self.gp_surrogate))
        out.update(dict(self.extra))
        return out


# Backward compatibility alias
TPEConfig = TPEConf
