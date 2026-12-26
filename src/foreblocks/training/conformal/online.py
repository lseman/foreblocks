"""Online conformal updates, including sequential and batch adaptation."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from .scores import (
    _conformal_quantile_level,
    _ensure_3d_pred,
    _ensure_3d_y,
    _exact_quantile_higher,
    _exact_quantile_higher_np,
    _pairwise_attention_weights,
    _rolling_clip,
    _softmax_if_logits,
    _to_tensor,
    weighted_quantile,
)


class _OnlineUpdates:
    """Adapt calibrated state on the owning prediction engine."""

    @torch.no_grad()
    def update(
        self,
        model: nn.Module,
        X_new: np.ndarray | torch.Tensor,
        y_new: np.ndarray | torch.Tensor,
        device: str = "cpu",
        batch_size: int = 256,
        sequential: bool | None = None,
        enbpi_member_models: Sequence[nn.Module] | None = None,
        state_model: Callable | None = None,
        feature_extractor: nn.Module | None = None,
    ):
        supported = ["rolling", "agaci", "enbpi", "cptc", "afocp", "local", "tsp"]
        if self.method not in supported:
            warnings.warn(f"Online update not supported for '{self.method}'.")
            return

        if self.radii is None:
            raise RuntimeError("Engine must be calibrated before calling update().")

        # Auto-enable sequential mode for ACI methods
        if sequential is None:
            sequential = self.method in ("rolling", "agaci")

        X_t = _to_tensor(X_new, device=device)
        y_t = _to_tensor(y_new, device=device)

        preds_raw = self._forward(model, X_t, device=device, batch_size=batch_size)
        preds = _ensure_3d_pred(preds_raw)
        y3 = _ensure_3d_y(y_t.cpu(), preds)
        new_residuals = (preds - y3).abs()

        B, H, D = new_residuals.shape

        # Sequential ACI update for rolling/agaci
        if sequential and self.method in ("rolling", "agaci"):
            for i in range(B):
                self._update_single_aci(
                    model=model,
                    X_single=X_t[i : i + 1],
                    y_single=y3[i : i + 1],
                    residual_single=new_residuals[i : i + 1],
                    device=device,
                    batch_size=1,
                )
            return

        # Batch update for non-ACI methods or when sequential=False
        self._update_batch(
            model=model,
            X_t=X_t,
            y3=y3,
            new_residuals=new_residuals,
            device=device,
            batch_size=batch_size,
            enbpi_member_models=enbpi_member_models,
            state_model=state_model,
            feature_extractor=feature_extractor,
        )

    def _update_single_aci(
        self,
        model: nn.Module,
        X_single: torch.Tensor,
        y_single: torch.Tensor,
        residual_single: torch.Tensor,
        device: str,
        batch_size: int,
    ):
        # Get interval with CURRENT alpha
        _, lower, upper = self.predict(
            model, X_single.cpu().numpy(), device, batch_size
        )
        y_np = y_single.numpy()

        # Check coverage (any dimension/horizon miss counts as a miss)
        missed = float(np.any((y_np < lower) | (y_np > upper)))

        self._update_adaptive_radii(residual_single, missed)

    def _update_adaptive_radii(self, residuals: torch.Tensor, miss_rate: float) -> None:
        """Update rolling or expert radii using the fixed target miscoverage."""
        correction = (1.0 - self.q) - miss_rate

        def advance(buffer, alpha, gamma):
            alpha = float(np.clip(alpha + gamma * correction, 0.01, 0.99))
            if buffer is None:
                buffer = residuals.clone()
            else:
                buffer = torch.cat([buffer, residuals], dim=0)
            buffer = _rolling_clip(buffer, maxlen=5000)
            level = _conformal_quantile_level(buffer.shape[0], alpha)
            radius = _exact_quantile_higher(buffer, level, dim=0).numpy()
            return buffer, alpha, radius

        if self.method == "rolling":
            self.residuals_buffer, self.alpha, self.radii = advance(
                self.residuals_buffer, self.alpha, self.aci_gamma
            )
            return
        if self.agaci_experts is None:
            raise RuntimeError("AGACI not calibrated.")
        radii = []
        for expert in self.agaci_experts:
            expert["buffer"], expert["alpha"], radius = advance(
                expert["buffer"], expert["alpha"], expert["gamma"]
            )
            radii.append(radius)
        self.radii = np.mean(radii, axis=0)

    def _update_batch(
        self,
        model: nn.Module,
        X_t: torch.Tensor,
        y3: torch.Tensor,
        new_residuals: torch.Tensor,
        device: str,
        batch_size: int,
        enbpi_member_models: Sequence[nn.Module] | None = None,
        state_model: Callable | None = None,
        feature_extractor: Callable | None = None,
    ):
        B, H, D = new_residuals.shape

        # Coverage tracking for batch ACI (approximate)
        if self.method in ("rolling", "agaci"):
            _, current_lower, current_upper = self.predict(
                model, X_t.cpu().numpy(), device=device, batch_size=batch_size
            )
            y_np = y3.numpy()
            miss_mask = (y_np < current_lower) | (y_np > current_upper)
            miscoverage_rate = float(np.mean(np.any(miss_mask, axis=(1, 2))))
            self._update_adaptive_radii(new_residuals, miscoverage_rate)
            return

        if self.method == "local":
            if self.cal_X_feat is None or self.local_residuals is None:
                raise RuntimeError("Local method not calibrated.")
            new_feat = X_t.reshape(B, -1).cpu().numpy()
            self.cal_X_feat = np.concatenate([self.cal_X_feat, new_feat], axis=0)
            self.local_residuals = np.concatenate(
                [self.local_residuals, new_residuals.numpy()], axis=0
            )

            if len(self.cal_X_feat) > self.local_window:
                self.cal_X_feat = self.cal_X_feat[-self.local_window :]
                self.local_residuals = self.local_residuals[-self.local_window :]

            q_level = _conformal_quantile_level(len(self.local_residuals), self.alpha)
            self.radii = _exact_quantile_higher_np(
                self.local_residuals, q_level, axis=0
            )

        elif self.method == "tsp":
            if self.tsp_residuals is None:
                self.tsp_residuals = new_residuals.clone()
            else:
                self.tsp_residuals = torch.cat(
                    [self.tsp_residuals, new_residuals], dim=0
                )
            self.tsp_residuals = _rolling_clip(self.tsp_residuals, self.tsp_window)

            N = self.tsp_residuals.shape[0]
            time_indices = torch.arange(N, dtype=torch.float32)
            self.tsp_weights = torch.exp(self.tsp_lambda * (time_indices - (N - 1)))
            self.tsp_weights = self.tsp_weights / self.tsp_weights.sum()

            q_level = _conformal_quantile_level(N, self.alpha)
            radii = torch.zeros(H, D)
            for h in range(H):
                for d in range(D):
                    vals = self.tsp_residuals[:, h, d]
                    radii[h, d] = weighted_quantile(
                        vals, q_level, self.tsp_weights, dim=0
                    )
            self.radii = radii.numpy()

        elif self.method == "enbpi":
            members = enbpi_member_models or self._enbpi_member_models
            if members is None:
                warnings.warn(
                    "EnbPI update without member models is inconsistent with OOB calibration; "
                    "updating using base-model residuals as an approximation."
                )
                oob_like = new_residuals
            else:
                member_preds = []
                for m in members:
                    pr = self._forward(m, X_t, device=device, batch_size=batch_size)
                    member_preds.append(_ensure_3d_pred(pr))
                member_preds = torch.stack(member_preds, dim=0)
                mean_pred = member_preds.mean(dim=0)
                oob_like = (mean_pred - y3).abs()

            if self.enbpi_oob_residuals is None:
                self.enbpi_oob_residuals = oob_like.clone()
            else:
                self.enbpi_oob_residuals = torch.cat(
                    [self.enbpi_oob_residuals, oob_like], dim=0
                )
            self.enbpi_oob_residuals = _rolling_clip(
                self.enbpi_oob_residuals, self.enbpi_window
            )

            q_level = _conformal_quantile_level(
                self.enbpi_oob_residuals.shape[0], self.alpha
            )
            self.radii = _exact_quantile_higher(
                self.enbpi_oob_residuals, q_level, dim=0
            ).numpy()

        elif self.method == "cptc":
            sm = state_model or self.cptc_state_model
            if sm is None:
                raise RuntimeError("CPTC not calibrated (missing state_model).")

            z = sm(X_t.to(device))
            if isinstance(z, tuple):
                z = z[0]
            z = z.detach().cpu()
            z = _softmax_if_logits(z) if z.shape[1] <= 256 else z

            if self.cptc_states_buffer is None or self.cptc_residuals_buffer is None:
                raise RuntimeError("CPTC not calibrated (missing buffers).")

            self.cptc_states_buffer = torch.cat([self.cptc_states_buffer, z], dim=0)
            self.cptc_residuals_buffer = torch.cat(
                [self.cptc_residuals_buffer, new_residuals], dim=0
            )
            self.cptc_states_buffer = _rolling_clip(
                self.cptc_states_buffer, self.cptc_window
            )
            self.cptc_residuals_buffer = _rolling_clip(
                self.cptc_residuals_buffer, self.cptc_window
            )

            q_level = _conformal_quantile_level(
                self.cptc_residuals_buffer.shape[0], self.alpha
            )
            self.radii = _exact_quantile_higher(
                self.cptc_residuals_buffer, q_level, dim=0
            ).numpy()

        elif self.method == "afocp":
            fe = feature_extractor or self.afocp_feature_extractor
            if fe is None:
                raise RuntimeError("AFOCP not calibrated (missing feature extractor).")

            z = fe(X_t.to(device))
            if isinstance(z, tuple):
                z = z[0]
            z = z.detach().cpu()

            if self.afocp_feats_buffer is None or self.afocp_residuals_buffer is None:
                raise RuntimeError("AFOCP not calibrated (missing buffers).")

            self.afocp_feats_buffer = torch.cat([self.afocp_feats_buffer, z], dim=0)
            self.afocp_residuals_buffer = torch.cat(
                [self.afocp_residuals_buffer, new_residuals], dim=0
            )
            self.afocp_feats_buffer = _rolling_clip(
                self.afocp_feats_buffer, self.afocp_window
            )
            self.afocp_residuals_buffer = _rolling_clip(
                self.afocp_residuals_buffer, self.afocp_window
            )

            q_level = _conformal_quantile_level(
                self.afocp_residuals_buffer.shape[0], self.alpha
            )
            self.radii = _exact_quantile_higher(
                self.afocp_residuals_buffer, q_level, dim=0
            ).numpy()

            if self._afocp_opt is not None and self.afocp_online_steps > 0:
                self._afocp_online_train_step(X_t, y3, new_residuals, device)

    def _afocp_online_train_step(
        self,
        X_batch: torch.Tensor,
        y_batch_3d: torch.Tensor,
        actual_residuals: torch.Tensor,
        device: str,
    ):
        B = X_batch.shape[0]
        if self.afocp_feats_buffer is None or self.afocp_residuals_buffer is None:
            return
        if self.afocp_feats_buffer.shape[0] <= B + 8:
            return

        cal_z = self.afocp_feats_buffer[:-B].to(device)
        cal_res = self.afocp_residuals_buffer[:-B].to(device)
        if cal_z.shape[0] < 8:
            return

        self.afocp_attn.train()
        self.afocp_feature_extractor.train()

        actual_res = actual_residuals.to(device)
        q_level = 1.0 - self.alpha

        with torch.enable_grad():
            for _ in range(self.afocp_online_steps):
                self._afocp_opt.zero_grad(set_to_none=True)
                zt = self.afocp_feature_extractor(X_batch.to(device))
                w = _pairwise_attention_weights(
                    self.afocp_attn, zt, cal_z, tau=self.afocp_tau
                )

                vals = cal_res.unsqueeze(0).expand(B, -1, -1, -1)
                ww = w[:, :, None, None].expand_as(vals)
                r = weighted_quantile(vals, q=q_level, weights=ww, dim=1)

                diff = actual_res - r
                loss = torch.where(
                    diff > 0, q_level * diff, (1 - q_level) * (-diff)
                ).mean()
                loss.backward()
                self._afocp_opt.step()

        self.afocp_attn.eval()
        self.afocp_feature_extractor.eval()
