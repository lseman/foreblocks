"""Auxiliary routing, multi-token prediction and adaptive-K policy losses.

Parameters and running baseline buffers remain on MoEFeedForwardDMoE."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class _MoELosses:
    def _reshape_mtp_targets(
        self, mtp_targets: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        if mtp_targets.dim() == 3:
            # [N, H, D]
            tgt = mtp_targets
        elif mtp_targets.dim() == 4:
            # [B, T, H, D] -> [B*T, H, D]
            tgt = mtp_targets.reshape(-1, mtp_targets.size(-2), mtp_targets.size(-1))
        else:
            raise ValueError(
                f"mtp_targets must be [N,H,D] or [B,T,H,D], got {tuple(mtp_targets.shape)}"
            )

        if tgt.size(0) != num_tokens:
            raise ValueError(
                f"mtp_targets token count {tgt.size(0)} does not match routed tokens {num_tokens}"
            )
        if tgt.size(-1) != self.d_model:
            raise ValueError(
                f"mtp_targets feature dim {tgt.size(-1)} does not match d_model {self.d_model}"
            )
        return tgt

    def _compute_mtp_loss(
        self,
        out_flat: torch.Tensor,
        mtp_targets: torch.Tensor | None,
        token_shape: torch.Size,
        valid_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            (not self.training)
            or self.mtp_heads is None
            or self.mtp_loss_weight <= 0
            or mtp_targets is None
        ):
            return out_flat.new_zeros(())

        if mtp_targets.dim() == 4:
            if len(token_shape) == 2 and mtp_targets.shape[:2] != token_shape:
                raise ValueError("mtp_targets batch and length must match the input")
            mtp_targets = mtp_targets.flatten(0, 1)
        if (
            valid_indices is not None
            and mtp_targets.dim() == 3
            and mtp_targets.size(0) == token_shape.numel()
        ):
            mtp_targets = mtp_targets.index_select(
                0, valid_indices.to(mtp_targets.device)
            )

        mtp_preds = self.mtp_heads(out_flat)  # [N, H, D]
        if mtp_preds.size(1) == 0:
            return out_flat.new_zeros(())

        target = self._reshape_mtp_targets(mtp_targets, out_flat.size(0))
        if target.size(1) < mtp_preds.size(1):
            raise ValueError(
                f"mtp_targets horizon {target.size(1)} < mtp_num_heads {mtp_preds.size(1)}"
            )
        target = target[:, : mtp_preds.size(1), :]
        dtype = torch.promote_types(mtp_preds.dtype, torch.float32)
        if target.is_floating_point():
            dtype = torch.promote_types(dtype, target.dtype)
        return self.mtp_loss_weight * F.mse_loss(
            mtp_preds.to(dtype), target.to(device=mtp_preds.device, dtype=dtype)
        )

    # ---------- Aux losses ----------
    def _compute_aux_loss(
        self,
        logits: torch.Tensor,
        num_tokens: int,
        experts_seq: torch.Tensor,
        num_assignments: int | None = None,
        routing_indices: torch.Tensor | None = None,
        routing_weights: torch.Tensor | None = None,
    ):
        aux = logits.new_zeros(())
        num_routed = self.num_routed_experts

        work = logits.to(torch.promote_types(logits.dtype, torch.float32))
        # ── 1. Z-loss (Qwen2.5 / DeepSeek style) ────────────────────────
        if self.z_loss_weight > 0:
            log_z = torch.logsumexp(work.reshape(-1, num_routed), dim=-1)
            aux = aux + self.z_loss_weight * 0.5 * (log_z**2).mean()

        # ── 2. Standard load-balancing auxiliary loss (GShard / Mixtral) ─
        if self.moe_aux_loss_weight > 0 or self.moe_entropy_reg_weight > 0:
            gate_probs = F.softmax(work, dim=-1)
        if self.moe_aux_loss_weight > 0:
            # Fraction of tokens routed to each expert (from top-k assignments)
            expert_freq = torch.zeros(
                num_routed, device=logits.device, dtype=gate_probs.dtype
            )
            decisions = experts_seq if routing_indices is None else routing_indices
            counts = (
                torch.ones_like(decisions, dtype=expert_freq.dtype)
                if routing_weights is None or routing_indices is None
                else (routing_weights > 0).to(expert_freq.dtype)
            )
            expert_freq.scatter_add_(0, decisions.reshape(-1), counts.reshape(-1))
            expert_freq = expert_freq / expert_freq.sum().clamp_min(1)
            # Average gate probability per expert: [E]
            avg_gate = gate_probs.mean(dim=0)  # [E]
            if self.moe_num_groups > 1:
                # Group-wise: balance within each group
                group_size = num_routed // self.moe_num_groups
                freq_g = expert_freq.reshape(self.moe_num_groups, group_size)
                gate_g = avg_gate.reshape_as(freq_g)
                freq_g = freq_g / freq_g.sum(-1, keepdim=True).clamp_min(1e-12)
                gate_g = gate_g / gate_g.sum(-1, keepdim=True).clamp_min(1e-12)
                group_aux = group_size * (freq_g * gate_g).sum(-1).mean()
                aux = aux + self.moe_aux_loss_weight * group_aux
            else:
                # Standard (global) load-balancing loss
                aux = (
                    aux
                    + self.moe_aux_loss_weight
                    * num_routed
                    * (expert_freq * avg_gate).sum()
                )

        # ── 3. Router entropy regularization (encourages diverse routing) ─
        if self.moe_entropy_reg_weight > 0:
            log_probs = F.log_softmax(work, dim=-1)
            token_entropy = -(gate_probs * log_probs).sum(dim=-1).mean()  # scalar
            max_entropy = math.log(num_routed)
            # Encourage high entropy: penalty = max_entropy - actual_entropy
            aux = aux + self.moe_entropy_reg_weight * (max_entropy - token_entropy)

        return aux

    def _align_policy_reward(self, reward: torch.Tensor) -> torch.Tensor:
        """Accept a scalar, a reward per routed token, or a reward per input token."""
        if reward.numel() == 1:
            return reward.reshape(())
        flat = reward.reshape(-1)
        if flat.numel() == self.last_log_prob_k.numel():
            return flat
        if (
            self._policy_valid_indices is not None
            and flat.numel() == self._policy_token_count
        ):
            return flat.index_select(0, self._policy_valid_indices)
        raise ValueError(
            "Adaptive routing expects a scalar or one reward per input or routed token"
        )

    def compute_adaptive_k_reinforce_loss(
        self, reward: torch.Tensor, detach_reward: bool = True
    ) -> torch.Tensor:
        if self.last_log_prob_k is None or self.last_log_prob_k.numel() == 0:
            return reward.new_zeros(())
        reward = self._align_policy_reward(reward)
        if detach_reward:
            reward_t = reward.detach()
        else:
            reward_t = reward
        baseline = self.adaptive_k_baseline.clone()
        # Update baseline with mean reward
        with torch.no_grad():
            r_mean = reward_t.mean()
            self.adaptive_k_baseline.mul_(self.adaptive_k_baseline_momentum).add_(
                r_mean, alpha=1.0 - self.adaptive_k_baseline_momentum
            )
        advantage = reward_t - baseline
        # If reward is scalar, broadcast over tokens
        if advantage.dim() == 0:
            advantage = advantage.expand_as(self.last_log_prob_k)
        return -(advantage * self.last_log_prob_k).mean()
