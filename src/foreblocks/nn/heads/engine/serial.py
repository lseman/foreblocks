"""Serial head execution and reversible merge records for HeadComposer.

Projection lookup and mixing parameters stay on the composer and are shared
with the parallel execution path."""

from __future__ import annotations

from typing import Any

import torch

from foreblocks.nn.heads.core.contracts import HeadOutput
from foreblocks.nn.heads.core.types import (
    ActiveHead,
    BaseRunState,
    HeadSpec,
    RunStateList,
    SerialAddState,
    SerialInvertState,
    SerialNoneState,
)


class _SerialExecution:
    def _serial_none_target_dim(self, cur: torch.Tensor) -> int:
        if self.serial_none_project_dim is not None:
            return int(self.serial_none_project_dim)
        return int(cur.size(-1))

    def _merge_serial_none(
        self,
        *,
        cur: torch.Tensor,
        y: torch.Tensor,
        head_name: str,
        rec: SerialNoneState,
        spec: HeadSpec,
    ) -> torch.Tensor:
        mode = self.serial_none_merge
        if spec.combine == "lora_residual":
            mode = "lora_residual"
        rec.serial_none_merge = mode

        if mode == "replace":
            if self.serial_none_project or self.serial_none_project_dim is not None:
                target_dim = self._serial_none_target_dim(cur)
                proj = self._get_or_build_projection(
                    category="stage_proj",
                    name=f"serial_none_replace__{head_name}",
                    in_dim=int(y.size(-1)),
                    out_dim=target_dim,
                    device=cur.device,
                    dtype=cur.dtype,
                    allow_identity=True,
                )
                y = proj(y)
                rec.serial_none_project_dim = target_dim
            return y

        if y.size(0) != cur.size(0):
            raise RuntimeError(
                f"[{head_name}] serial_none_merge='{mode}' requires same batch size, "
                f"got y={tuple(y.shape)} vs cur={tuple(cur.shape)}"
            )

        if y.size(1) != cur.size(1):
            y = self._align_time(y, cur.size(1))
            rec.serial_none_time_aligned = True

        if mode == "add":
            if self.serial_none_project or self.serial_none_project_dim is not None:
                target_dim = self._serial_none_target_dim(cur)
                proj_y = self._get_or_build_projection(
                    category="stage_proj",
                    name=f"serial_none_add_head__{head_name}",
                    in_dim=int(y.size(-1)),
                    out_dim=target_dim,
                    device=cur.device,
                    dtype=cur.dtype,
                    allow_identity=True,
                )
                y = proj_y(y)
                if cur.size(-1) != target_dim:
                    proj_cur = self._get_or_build_projection(
                        category="stage_proj",
                        name=f"serial_none_add_skip__{head_name}",
                        in_dim=int(cur.size(-1)),
                        out_dim=target_dim,
                        device=cur.device,
                        dtype=cur.dtype,
                        allow_identity=True,
                    )
                    cur = proj_cur(cur)
                rec.serial_none_project_dim = target_dim
            else:
                self._ensure_same_shape_for_mixing(
                    head_name, y, cur, context="serial_none_merge='add'"
                )
            return cur + y

        if mode == "concat":
            merged = torch.cat([cur, y], dim=-1)
            if self.serial_none_project or self.serial_none_project_dim is not None:
                target_dim = self._serial_none_target_dim(cur)
                proj = self._get_or_build_projection(
                    category="stage_proj",
                    name=f"serial_none_concat__{head_name}",
                    in_dim=int(merged.size(-1)),
                    out_dim=target_dim,
                    device=cur.device,
                    dtype=cur.dtype,
                    allow_identity=True,
                )
                merged = proj(merged)
                rec.serial_none_project_dim = target_dim
            return merged

        if mode == "lora_residual":
            if spec.lora_rank is None:
                raise ValueError(
                    f"[{head_name}] serial_none_merge='lora_residual' requires spec.lora_rank"
                )
            delta = y - cur
            adapter = self._get_or_build_projection(
                category="lora_adapter",
                name=f"lora_residual_{head_name}",
                in_dim=int(delta.size(-1)),
                out_dim=int(delta.size(-1)),
                device=cur.device,
                dtype=cur.dtype,
                proj_type="lora_adapter",
                rank=int(spec.lora_rank),
            )
            return cur + adapter(delta)

        raise ValueError(f"Unknown serial_none_merge mode: {mode}")

    # ──────────────────────────────────────────────────────────────────────────
    # Serial stage (reversible)
    # ──────────────────────────────────────────────────────────────────────────
    def _forward_serial_stage_impl(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, RunStateList]:
        run_state: RunStateList = []
        cur = x

        for active_head in self.serial_active_heads:
            cur, rec = self._apply_serial_head(cur, active_head)
            run_state.append(rec)

        return cur, run_state

    def _apply_serial_head(
        self, cur: torch.Tensor, active_head: ActiveHead
    ) -> tuple[torch.Tensor, BaseRunState]:
        spec = active_head.spec
        if not active_head.enabled:
            return (
                cur,
                BaseRunState(
                    kind="disabled",
                    name=active_head.name,
                    stage="serial",
                ),
            )

        out = spec.head(cur)
        w_head, w_skip = self._alpha_weights_for_head(active_head)
        handlers = {
            "invert": self._apply_serial_invert,
            "add": self._apply_serial_add,
            "none": self._apply_serial_none,
            "lora_residual": self._apply_serial_none,
        }
        try:
            handler = handlers[spec.combine]
        except KeyError as exc:
            raise ValueError(f"Unknown combine mode: '{spec.combine}'") from exc

        return handler(
            cur=cur,
            out=out,
            spec=spec,
            w_head=w_head,
            w_skip=w_skip,
            hardened=active_head.hardened,
            name=active_head.name,
        )

    def _apply_serial_invert(
        self,
        *,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        w_skip: torch.Tensor | None,
        hardened: bool | None,
        name: str,
    ) -> tuple[torch.Tensor, SerialInvertState]:
        del w_skip
        rec = SerialInvertState(
            name=name,
            stage="serial",
            base_dim=self._last_base_dim,
        )
        return self._apply_invert(cur, out, spec, w_head, hardened, rec)

    def _apply_serial_add(
        self,
        *,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        w_skip: torch.Tensor | None,
        hardened: bool | None,
        name: str,
    ) -> tuple[torch.Tensor, SerialAddState]:
        rec = SerialAddState(
            name=name,
            stage="serial",
            base_dim=self._last_base_dim,
        )
        return self._apply_add(cur, out, spec, w_head, w_skip, hardened, rec)

    def _apply_serial_none(
        self,
        *,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        w_skip: torch.Tensor | None,
        hardened: bool | None,
        name: str,
    ) -> tuple[torch.Tensor, SerialNoneState]:
        rec = SerialNoneState(
            name=name,
            stage="serial",
            base_dim=self._last_base_dim,
        )
        return self._apply_none(cur, out, spec, w_head, w_skip, hardened, rec)

    def _apply_invert(
        self,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        hardened: bool | None,
        rec: SerialInvertState,
    ) -> tuple[torch.Tensor, SerialInvertState]:
        if isinstance(out, HeadOutput):
            y, state = out.value, out.inverse_state
        elif self._is_2tuple(out) and isinstance(out[0], torch.Tensor):
            y, state = out[0], out[1]
        else:
            raise RuntimeError(
                f"[{spec.name}] expected (y: Tensor, state: Any) for 'invert', got {type(out).__name__}"
            )

        if w_head is None:
            rec.state = state
            rec.head_ref = spec.head
            rec.gate_on = True
            return y, rec

        if spec.alpha_mode == "soft":
            raise ValueError(
                f"[{spec.name}] alpha_mode='soft' invalid for combine='invert' "
                "(use 'gate' or 'off')."
            )

        cur2, eff_head = self._mix_with_alpha(
            spec=spec,
            head_out=y,
            skip=cur,
            w_head=w_head,
            w_skip=None,
            hardened=hardened,
            device=cur.device,
            dtype=cur.dtype,
            context="invert gating",
        )
        if eff_head is None:
            raise RuntimeError(f"[{spec.name}] invert gate unexpectedly missing.")

        rec.state = state
        rec.head_ref = spec.head
        rec.gate_on = bool((eff_head > 0.5).item())
        rec.gate_value = float(w_head.item()) if torch.is_tensor(w_head) else None
        return cur2, rec

    def _apply_add(
        self,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        w_skip: torch.Tensor | None,
        hardened: bool | None,
        rec: SerialAddState,
    ) -> tuple[torch.Tensor, SerialAddState]:
        if isinstance(out, HeadOutput) and out.residual is not None:
            main, carry = out.value, out.residual
        elif self._both_tensors(out):
            main, carry = out
        else:
            raise RuntimeError(
                f"[{spec.name}] expected (main: Tensor, carry: Tensor) for 'add', got {type(out).__name__}"
            )
        rec.add_project = bool(spec.add_project)

        if self.stop_gradient_on_carry:
            carry = carry.detach()

        rec.carry_shape = tuple(carry.shape)

        # Build projection NOW (best-effort), not inside inverse.
        if spec.add_project:
            target_dim = (
                int(self.fixed_output_dim)
                if self.fixed_output_dim is not None
                else int(rec.base_dim)
            )
            _ = self._get_or_build_projection(
                category="add_carry",
                name=spec.name,
                in_dim=int(carry.size(-1)),
                out_dim=target_dim,
                device=cur.device,
                dtype=cur.dtype,
                allow_identity=True,
                registered_category="add_carry_custom",
            )

        if w_head is None:
            rec.carry = carry
            rec.mix_w_head = None
            return main, rec

        cur2, eff_head = self._mix_with_alpha(
            spec=spec,
            head_out=main,
            skip=cur,
            w_head=w_head,
            w_skip=w_skip,
            hardened=hardened,
            device=cur.device,
            dtype=cur.dtype,
            context="add alpha mixing",
        )
        if eff_head is None:
            raise RuntimeError(f"[{spec.name}] add gate unexpectedly missing.")
        scale_carry = eff_head if spec.weight_carry else torch.ones_like(eff_head)

        rec.carry = carry * scale_carry
        rec.mix_w_head = float(eff_head.item())
        return cur2, rec

    def _apply_none(
        self,
        cur: torch.Tensor,
        out: Any,
        spec: HeadSpec,
        w_head: torch.Tensor | None,
        w_skip: torch.Tensor | None,
        hardened: bool | None,
        rec: SerialNoneState,
    ) -> tuple[torch.Tensor, SerialNoneState]:
        if isinstance(out, HeadOutput):
            out = out.value
        if not isinstance(out, torch.Tensor):
            raise RuntimeError(
                f"[{spec.name}] expected single Tensor for 'none', got {type(out).__name__}"
            )
        y = out

        if w_head is None:
            rec.mix_w_head = None
            y_eff = y
        else:
            y_eff, eff_head = self._mix_with_alpha(
                spec=spec,
                head_out=y,
                skip=cur,
                w_head=w_head,
                w_skip=w_skip,
                hardened=hardened,
                device=cur.device,
                dtype=cur.dtype,
                context="none alpha mixing",
            )
            if eff_head is None:
                raise RuntimeError(f"[{spec.name}] none gate unexpectedly missing.")
            rec.mix_w_head = float(eff_head.item())

        cur2 = self._merge_serial_none(
            cur=cur,
            y=y_eff,
            head_name=spec.name,
            rec=rec,
            spec=spec,
        )
        return cur2, rec
