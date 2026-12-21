"""
Configuration dataclasses for DARTS Neural Architecture Search.

Centralises all hyperparameters so callers can build, override, and pass a
single object instead of long keyword-argument lists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import torch

from .architecture.ops.registry import DEFAULT_OP_NAMES, FAMILY_TO_OPS


class DARTSVariant(str, Enum):
    """DARTS algorithm variant.

    Each variant addresses a different flaw in the original DARTS bilevel
    optimisation.  The same MixedOp / cell / training loop can be switched
    between variants simply by changing this enum value — no code changes
    are needed in downstream callers.

    | Variant       | Key Improvement                                           | Default |
    |---------------|-----------------------------------------------------------|---------|
    | ``DARTS``     | Baseline bilevel optimisation (Gumbel-Softmax + Adam)     |         |
    | ``GD_DARTS``  | Straight-through softmax; no Gumbel noise                 |         |
    | ``R_DARTS``   | AdamW + gradient-norm balancing for arch params           | ✓       |
    | ``PC_DARTS``  | Permutation-consistent weight sharing across edges        |         |
    | ``BI_DARTS``  | Bidirectional (forward + backward) cell training          |         |
    | ``AUTO``      | Pick best default for your dataset size (see below)       |         |

    AUTO resolution:

    | Dataset samples | Selected variant |
    |-----------------|------------------|
    | < 10 000        | R_DARTS (small data → needs stable arch gradients) |
    | 10 000 – 100k   | PC_DARTS (medium data → needs fair weight sharing) |
    | > 100 000       | R_DARTS (large data → AdamW + norm balancing wins) |
    """

    DARTS = "darts"
    GD_DARTS = "gd_darts"
    R_DARTS = "r_darts"
    PC_DARTS = "pc_darts"
    BI_DARTS = "bi_darts"
    AUTO = "auto"

    @classmethod
    def resolve_auto(cls, n_samples: int = 0) -> DARTSVariant:
        """Resolve AUTO to a concrete variant based on dataset size."""
        if n_samples < 10_000:
            return cls.R_DARTS
        if n_samples < 100_000:
            return cls.PC_DARTS
        return cls.R_DARTS


# ---------------------------------------------------------------------------
# DARTS Engine variant hyperparameters
# ---------------------------------------------------------------------------


@dataclass
class GD_DARTSEngineConfig:
    """Configuration for GD-DARTS (gradient-descent DARTS)."""

    # Replace Gumbel-Softmax with pure straight-through softmax.
    # No temperature annealing needed — the softmax is the sampling distribution.
    replace_gumbel_softmax: bool = True
    # Use a fixed, low temperature during the commitment phase.
    commitment_temperature: float = 0.1


@dataclass
class R_DARTSEngineConfig:
    """Configuration for R-DARTS (reweighted DARTS)."""

    # Use AdamW (decoupled weight decay) for architecture params.
    use_adamw_arch: bool = True
    # Balance arch and weight gradient norms before each update.
    balance_gradient_norms: bool = True
    # Scaling factor applied to arch-gradient norm before the update.
    # 1.0 = full arch gradient, <1.0 = scaled down.
    arch_grad_scale: float = 1.0
    # Warmup epochs where arch-gradient balancing is disabled (model weights
    # are too unstable to give a useful reference signal).
    norm_balance_warmup: int = 2


@dataclass
class PC_DARTSEngineConfig:
    """Configuration for partial-channel PC-DARTS."""

    enable_partial_channels: bool = True
    enable_edge_normalization: bool = True
    narrow_candidate_execution: bool = False


@dataclass
class BI_DARTSEngineConfig:
    """Configuration for Bi-DARTS (bidirectional DARTS)."""

    # Train both forward and backward through the cell.
    bidirectional_training: bool = True
    # Weight given to the backward-pass loss relative to the forward pass.
    backward_loss_weight: float = 0.5
    # Number of backward passes through the cell (usually 1 is enough).
    backward_passes: int = 1


@dataclass
class DARTSEngineConfig:
    """Variant-specific configuration for the DARTS engine.

    All variant configs can be enabled simultaneously; the engine picks
    the relevant fields based on ``variant``.  Fields from *other* variants
    are silently ignored.

    Example::

        cfg = DARTSEngineConfig(
            variant=DARTSVariant.R_DARTS,
            r_darts=R_DARTSEngineConfig(balance_gradient_norms=True),
        )
    """

    variant: DARTSVariant = DARTSVariant.R_DARTS
    # Dataset size hint (used when variant=AUTO)
    n_samples: int = 0
    # GD-DARTS settings
    gd_darts: GD_DARTSEngineConfig = field(default_factory=GD_DARTSEngineConfig)
    # R-DARTS settings
    r_darts: R_DARTSEngineConfig = field(default_factory=R_DARTSEngineConfig)
    # PC-DARTS settings
    pc_darts: PC_DARTSEngineConfig = field(default_factory=PC_DARTSEngineConfig)
    # Bi-DARTS settings
    bi_darts: BI_DARTSEngineConfig = field(default_factory=BI_DARTSEngineConfig)

    def resolve_variant(self) -> DARTSVariant:
        if self.variant == DARTSVariant.AUTO:
            return DARTSVariant.resolve_auto(self.n_samples)
        return self.variant



# ---------------------------------------------------------------------------
# Architecture / Search-space
# ---------------------------------------------------------------------------

DEFAULT_ARCH_MODES: list[str] = [
    "encoder_decoder",
    "encoder_only",
    "decoder_only",
]

# Derived from the central operation registry (architecture/op_registry.py)
# so this search-space default can never drift out of sync with the actual
# operations MixedOp knows how to build — see op_registry.py's docstring for
# the drift this previously caused (SwiGLU/GeGLU/GatedGELU were reachable
# through MixedOp but invisible here).
DEFAULT_OPS: list[str] = list(DEFAULT_OP_NAMES)

# "Identity" is always available via `require_identity` rather than through
# family sampling, so it is excluded from every family here (matching
# MixedOp's own hierarchical grouping, which additionally places Identity in
# the "mlp" group only for hierarchical-search alpha bookkeeping).
DEFAULT_OP_FAMILIES: dict[str, list[str]] = {
    family: [op for op in ops if op != "Identity"]
    for family, ops in FAMILY_TO_OPS.items()
    if [op for op in ops if op != "Identity"]
}

DEFAULT_ATTENTION_VARIANTS: list[str] = ["auto"]
DEFAULT_FFN_VARIANTS: list[str] = ["auto"]


@dataclass
class DARTSSearchSpaceConfig:
    """Defines the operation/cell/node search space."""

    all_ops: list[str] = field(default_factory=lambda: list(DEFAULT_OPS))
    arch_modes: list[str] = field(default_factory=lambda: list(DEFAULT_ARCH_MODES))
    op_families: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in DEFAULT_OP_FAMILIES.items()}
    )
    hidden_dims: list[int] = field(default_factory=lambda: [32, 64, 128])
    cell_range: tuple[int, int] = (1, 2)
    node_range: tuple[int, int] = (2, 4)
    family_range: tuple[int, int] = (1, 3)
    min_ops: int = 2
    max_ops: int | None = None
    require_identity: bool = True
    edge_to_op_target: float = 1.0
    edge_to_op_max_ratio: float = 1.8
    attention_variants: list[str] = field(
        default_factory=lambda: list(DEFAULT_ATTENTION_VARIANTS)
    )
    ffn_variants: list[str] = field(default_factory=lambda: list(DEFAULT_FFN_VARIANTS))


# ---------------------------------------------------------------------------
# DARTS Bilevel Training
# ---------------------------------------------------------------------------


@dataclass
class DARTSTrainConfig:
    """Hyperparameters for the DARTS bilevel training phase.

    This is the single source of truth for all bilevel-DARTS knobs. Use it as
    the configuration argument to ``trainer.train_darts_model()``.

    Grouped by concern for readability.  See each field for defaults.
    """

    # ── Epochs / schedule ─────────────────────────────────────────────────
    epochs: int = 50
    warmup_epochs: int = 2
    patience: int = 10
    loss_type: str = "huber"
    verbose: bool = True
    use_amp: bool = True
    use_swa: bool = False

    # ── Learning rates ────────────────────────────────────────────────────
    arch_learning_rate: float = 1e-2
    model_learning_rate: float = 1e-3
    arch_weight_decay: float = 1e-3
    model_weight_decay: float = 1e-4

    # ── Optimisation ──────────────────────────────────────────────────────
    use_bilevel_optimization: bool = True
    bilevel_split_seed: int = 42
    gradient_accumulation_steps: int = 1
    architecture_update_freq: int = 3
    diversity_check_freq: int = 1

    # ── Temperature / sampling ────────────────────────────────────────────
    temperature_schedule: str = "cosine"

    # ── Progressive shrinking & pruning ───────────────────────────────────
    progressive_shrinking: bool = True
    hybrid_pruning_start_epoch: int = 20
    hybrid_pruning_interval: int = 10
    hybrid_pruning_base_threshold: float = 0.15
    hybrid_pruning_strategy: str = "performance"
    hybrid_pruning_freeze_logit: float = -20.0

    # ── Architecture regularisation ───────────────────────────────────────
    regularization_types: list[str] | None = None  # defaults to ["kl_divergence", "efficiency"]
    regularization_weights: list[float] | None = None  # defaults to [0.05, 0.01]
    beta_darts_weight: float = 0.0  # L2 on raw arch logits
    state_mix_ortho_reg_weight: float = 1e-3
    moe_balance_weight: float = 5e-3
    transformer_exploration_weight: float = 1e-2
    arch_grad_ema_beta: float = 0.0  # EMA on arch gradients [0.7, 0.9] recommended for noisy bilevel

    # ── Edge-level regularisation ─────────────────────────────────────────
    edge_diversity_weight: float = 0.03
    edge_usage_balance_weight: float = 0.04
    edge_identity_cap: float = 0.45
    edge_identity_cap_weight: float = 0.02
    edge_sharpening_max_weight: float = 0.03
    edge_sharpening_start_frac: float = 0.35

    # ── Hessian / second-order ────────────────────────────────────────────
    hessian_penalty_weight: float = 0.0
    hessian_fd_eps: float = 1e-2
    hessian_update_freq: int = 1

    # Optional perturbation and concentration schedules.
    use_darts_pt: bool = False
    darts_pt_xi: float = 0.01
    initial_drnas_concentration: float = 10.0
    final_drnas_concentration: float = 2.0

    # ── GDAS / DrNAS ──────────────────────────────────────────────────────
    # ``None`` lets the selected engine variant choose its sampling strategy;
    # an explicit bool remains a low-level override.
    op_gdas: bool | None = None
    hardware_latency_weight: float = 0.0  # architecture loss per millisecond
    hardware_memory_weight: float = 0.0  # architecture loss per MiB
    hardware_profile_batch_size: int = 1
    hardware_profile_repeats: int = 5
    fair_weight_sampling: bool = False  # balanced GDAS paths for weight updates
    variant_gdas: bool | None = None  # mirrors op_gdas unless explicitly set

    # ── DARTS engine variant ──────────────────────────────────────────────
    engine: DARTSEngineConfig = field(
        default_factory=lambda: DARTSEngineConfig(
            variant=DARTSVariant.R_DARTS,
        )
    )  # DARTS algorithm variant (R_DARTS, PC_DARTS, GD_DARTS, BI_DARTS)

    # ── Batching overrides ────────────────────────────────────────────────
    max_train_batches: int | None = None
    max_val_batches: int | None = None

    bilevel_window_stride: int = 1
    bilevel_forecast_horizon: int | None = None  # Defaults to the model horizon.

    importance_tracking_interval: int = 1  # observe every Nth backward per candidate

    def resolve_device(self) -> str:
        """Resolve to a concrete device string (used when wrapping in DARTSConfig)."""
        return "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Final Model Training
# ---------------------------------------------------------------------------


@dataclass
class FinalTrainConfig:
    """Hyperparameters for the fixed-architecture final training phase."""

    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 50
    loss_type: str = "huber"
    use_onecycle: bool = True
    swa_start_ratio: float = 0.33
    grad_clip_norm: float = 1.0
    use_amp: bool = True


# ---------------------------------------------------------------------------
# Multi-Fidelity Search
# ---------------------------------------------------------------------------


@dataclass
class MultiFidelitySearchConfig:
    """Hyperparameters for the multi-fidelity NAS search pipeline."""

    num_candidates: int = 10
    search_epochs: int = 10
    final_epochs: int = 100
    max_samples: int = 32
    top_k: int = 5
    max_workers: int | None = None
    collect_stats: bool = False
    parallelism_levels: list[int] | None = None
    est_overhead_per_task: float = 0.0
    est_fixed_overhead_phase1: float = 0.0
    est_fixed_overhead_phase3: float = 0.0
    benchmark_phase1_workers: list[int] | None = None
    benchmark_phase1_candidates: int | None = None
    stats_dir: str = "search_stats"
    run_name: str | None = None
    retrain_final_from_scratch: bool = True
    discrete_arch_threshold: float = 0.3
    phase1_rescore_mode: str = "pool"
    screening_refinement_batches: int = 3  # 1 disables zero-cost cutoff refinement
    screening_fixed_trial_batches: int = 0  # positive values use a fixed-model trial instead
    screening_fixed_trial_val_batches: int = 4
    screening_refinement_margin: float = 0.1  # fraction of first-pass score range
    screening_refinement_max_per_side: int = 3
    phase3_reduction_factor: int = 2
    phase3_min_epoch_budget: int = 2
    phase3_rung_epochs: list[int] | None = None
    hardware_latency_weight: float = 0.0
    hardware_memory_weight: float = 0.0
    hardware_profile_batch_size: int = 1
    hardware_profile_repeats: int = 5
    fair_weight_sampling: bool = True
    phase3_train_max_batches: int | None = None
    phase3_val_max_batches: int | None = None
    # Per-candidate wall-clock budget (seconds) for phase-1 zero-cost
    # evaluation. Previously a hardcoded constant in orchestrator.py/
    # trainer.py with no way to tune it for a larger search space or epoch
    # budget; the outer timeout is ``candidate_timeout * num_candidates``.
    candidate_timeout: float = 120.0


# ---------------------------------------------------------------------------
# Ablation / Zero-Cost Search
# ---------------------------------------------------------------------------


@dataclass
class AblationSearchConfig:
    """Hyperparameters for the zero-cost weight-scheme ablation search."""

    num_candidates: int = 20
    max_samples: int = 32
    num_batches: int = 1
    top_k: int = 5
    max_workers: int | None = None
    n_random: int = 50
    random_sigma: float = 0.25
    seed: int = 0
    save_dir: str = "."
    save_prefix: str = "zc_weight_ablation"


# ---------------------------------------------------------------------------
# Robust Pool Search
# ---------------------------------------------------------------------------


@dataclass
class RobustPoolSearchConfig:
    """Hyperparameters for robust initial-pool search over op-pool perturbations."""

    n_pools: int = 25
    pool_size_range: tuple[int, int] = (4, 10)
    pool_seed: int = 0
    num_candidates: int = 50
    top_k: int = 10
    max_samples: int = 32
    num_batches: int = 1
    max_workers: int | None = None
    seed: int = 0
    use_weight_schemes: bool = False
    n_random: int = 0
    random_sigma: float = 0.25
    # Must be one of "topk_freq" | "avg_rank" | "worst_rank" (see
    # search/robust_pool.py, which raises ValueError otherwise). Matches
    # trainer.py's DARTSTrainer.robust_pool_search default.
    robustness_mode: str = "topk_freq"
    topk_ref: int | None = None
    min_ops: int = 2
    max_ops: int | None = None
    cell_range: tuple[int, int] = (1, 2)
    node_range: tuple[int, int] = (2, 4)
    hidden_dim_choices: list[int] | None = None
    require_identity: bool = True


# ---------------------------------------------------------------------------
# Composite top-level config
# ---------------------------------------------------------------------------


@dataclass
class DARTSConfig:
    """
    Master configuration for the entire DARTS pipeline.

    Compose individual configs or override individual fields.

    Example::

        cfg = DARTSConfig(input_dim=5, forecast_horizon=12)
        cfg.train.epochs = 30
        cfg.search.num_candidates = 50
    """

    # Model / runner identity
    input_dim: int = 3
    forecast_horizon: int = 6
    seq_length: int = 12
    device: str = "auto"  # "auto" resolves to cuda if available

    # Nested sub-configs
    space: DARTSSearchSpaceConfig = field(default_factory=DARTSSearchSpaceConfig)
    train: DARTSTrainConfig = field(default_factory=DARTSTrainConfig)
    final: FinalTrainConfig = field(default_factory=FinalTrainConfig)
    search: MultiFidelitySearchConfig = field(
        default_factory=MultiFidelitySearchConfig
    )
    ablation: AblationSearchConfig = field(default_factory=AblationSearchConfig)
    robust_pool: RobustPoolSearchConfig = field(default_factory=RobustPoolSearchConfig)

    def resolve_device(self) -> str:
        """Return concrete device string, resolving 'auto'."""
        if self.device == "auto":
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device
