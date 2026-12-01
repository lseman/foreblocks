"""Preconditioned Gated DeltaNet (ATK, arXiv:2604.21100, Eq. 9).

The read key remains unchanged; a bounded diagonal preconditioner modifies
only the write key. Chunk execution solves triangular systems for both the
key statistic and the delta updates, without inverse cumulative decays.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foreblocks.kernels.attention.pgdn import HAS_TRITON, pgdn_step
from foreblocks.nn.attention.algorithms.linear.base import (
    RoPEMixin,
    mask_padded_tokens,
    validate_key_padding_mask,
    validate_linear_attention_mask,
)
from foreblocks.nn.attention.algorithms.linear.gated_delta import GatedDeltaNetBackend
from foreblocks.nn.attention.config import AttentionPositionConfig

PGDNState = tuple[torch.Tensor, torch.Tensor]


class PreconditionedGatedDeltaNetBackend(RoPEMixin, nn.Module):
    """Causal self-attention with independently gated ATK statistics.

    Uses Foreblocks' GDN projections, short convolutions and output gate, with
    the PGDN recurrence from the paper. ``layer_state['pgdn_state']`` contains
    ``(memory [B,H,Dk,Dv], statistic [B,H,Dk])``. Both accumulate in at least
    FP32 and retain their autograd history. Short-sequence CUDA inference can fuse both state
    updates and the readout into one Triton kernel.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        *,
        d_key: int | None = None,
        d_val: int | None = None,
        chunk_size: int = 64,
        use_short_conv: bool = True,
        conv_kernel: int = 4,
        eps: float = 1e-6,
        squash_x: float = 1.5,
        squash_eps: float = 1e-6,
        log_atk_scale_init: float = -0.2,
        pos_encoding_type: str = "sinusoidal",
        position_config: AttentionPositionConfig | None = None,
        cross_attention: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError(
                "d_model and n_heads must be positive; n_heads must divide d_model"
            )
        if any(dim is not None and dim <= 0 for dim in (d_key, d_val)):
            raise ValueError("d_key and d_val must be positive")
        if chunk_size < 0 or conv_kernel <= 0:
            raise ValueError("chunk_size must be nonnegative and conv_kernel positive")
        if not 1 <= squash_x <= 2:
            raise ValueError("squash_x must be in [1, 2] for bounded stable updates")
        if (
            not math.isfinite(squash_eps)
            or squash_eps <= 0
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps and squash_eps must be finite and positive")
        if not math.isfinite(log_atk_scale_init):
            raise ValueError("log_atk_scale_init must be finite")
        if cross_attention:
            raise ValueError("PGDN supports causal self-attention only")
        if position_config is not None:
            pos_encoding_type = position_config.encoding
        if pos_encoding_type not in {"none", "sinusoidal", "rope"}:
            raise ValueError("PGDN position encoding must be none, sinusoidal, or rope")
        self.core = GatedDeltaNetBackend(
            d_model,
            n_heads,
            dropout,
            d_key=d_key,
            d_val=d_val,
            chunk_size=chunk_size,
            use_short_conv=use_short_conv,
            conv_kernel=conv_kernel,
            eps=eps,
            pos_encoding_type=pos_encoding_type,
        )
        self.h, self.dk, self.dv = self.core.h, self.core.dk, self.core.dv
        self.d_model = d_model
        self.d_head = self.dk
        self.pos_encoding_type = pos_encoding_type
        self._init_pos_encoding(position_config)
        self.chunk_size = chunk_size
        self.squash_x = float(squash_x)
        self.squash_eps = float(squash_eps)
        self.a_atk_proj = nn.Linear(d_model, n_heads, bias=False)
        self.b_atk_proj = nn.Linear(d_model, n_heads, bias=False)
        self.A_log_atk = nn.Parameter(torch.empty(n_heads).uniform_(1, 16).log())
        dt = torch.empty(n_heads).uniform_(math.log(1e-3), math.log(1e-1)).exp()
        self.dt_bias_atk = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.log_atk_scale = nn.Parameter(torch.full((n_heads,), log_atk_scale_init))
        for parameter in (self.A_log_atk, self.dt_bias_atk, self.log_atk_scale):
            parameter._no_weight_decay = True

    def _write_key(self, key: torch.Tensor, statistic: torch.Tensor) -> torch.Tensor:
        center = self.log_atk_scale.to(key.dtype).view(1, self.h, 1, 1)
        residual = (statistic + self.squash_eps).log() - center
        multiplier = (-math.log(self.squash_x) * residual / (1 + residual.abs())).exp()
        return key * multiplier

    def _scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        g_atk: torch.Tensor,
        beta_atk: torch.Tensor,
        state: PGDNState,
    ) -> tuple[torch.Tensor, PGDNState]:
        """Consume normalized [B,H,T,D] tensors and scalar [B,H,T] gates."""
        memory, statistic = state
        length = q.size(2)
        if (
            1 <= length <= 16
            and HAS_TRITON
            and q.is_cuda
            and q.size(0) > 0
            and self.dk <= 128
            and not torch.is_grad_enabled()
            and q.dtype == torch.float32
            and self.log_atk_scale.is_contiguous()
            and memory.is_contiguous()
            and statistic.is_contiguous()
        ):
            return pgdn_step(
                q,
                k,
                v,
                g,
                beta,
                g_atk,
                beta_atk,
                memory,
                statistic,
                self.log_atk_scale,
                self.squash_eps,
                self.squash_x,
            )
        outputs = []
        chunk = self.chunk_size if self.chunk_size > 1 else 1
        for start in range(0, length, chunk):
            end = min(start + chunk, length)
            qc, kc, vc = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
            gc, bc = g[:, :, start:end], beta[:, :, start:end]
            ac = g_atk[:, :, start:end].exp()
            writes = beta_atk[:, :, start:end, None] * kc.square()
            size = end - start
            if size == 1:
                statistic = ac[..., 0, None] * statistic + writes[..., 0, :]
                write_key = self._write_key(kc, statistic.unsqueeze(2)).squeeze(2)
                decayed = gc[..., 0, None, None].exp() * memory
                error = vc[..., 0, :] - (kc[..., 0, :, None] * decayed).sum(-2)
                memory = decayed + write_key.unsqueeze(-1) * (
                    bc[..., 0, None] * error
                ).unsqueeze(-2)
                outputs.append((qc[..., 0, :, None] * memory).sum(-2).unsqueeze(2))
                continue

            # A_t - alpha^P_t A_{t-1} = beta^P_t k_t^2. This bidiagonal
            # solve is exact even when alpha underflows to zero or is 1 (padding).
            identity = torch.eye(size, device=q.device, dtype=q.dtype)
            system = identity - torch.diag_embed(ac[..., 1:], offset=-1)
            initial = F.pad(
                (ac[..., 0, None] * statistic).unsqueeze(-2), (0, 0, 0, size - 1)
            )
            statistics = torch.linalg.solve_triangular(
                system, writes + initial, upper=False, unitriangular=True
            )
            write_keys = self._write_key(kc, statistics)
            statistic = statistics[..., -1, :]

            # U_t = beta_t (v_t - k_t^T alpha_t S_{t-1}); interactions
            # use read k_t against earlier WRITE keys, never k_t against k_j.
            prefix = gc.cumsum(-1)
            ratios = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).tril().exp()
            decay = prefix.exp()
            interactions = kc @ write_keys.transpose(-1, -2)
            system = identity + (bc.unsqueeze(-1) * ratios * interactions).tril(-1)
            rhs = bc.unsqueeze(-1) * (vc - decay.unsqueeze(-1) * (kc @ memory))
            updates = torch.linalg.solve_triangular(
                system, rhs, upper=False, unitriangular=True
            )
            outputs.append(
                decay.unsqueeze(-1) * (qc @ memory)
                + (ratios * (qc @ write_keys.transpose(-1, -2))).tril() @ updates
            )
            carry = (prefix[..., -1:] - prefix).exp()
            memory = (
                decay[..., -1, None, None] * memory
                + (write_keys * carry.unsqueeze(-1)).transpose(-1, -2) @ updates
            )

        output = (
            torch.cat(outputs, dim=2)
            if outputs
            else v.new_empty((*v.shape[:2], 0, self.dv))
        )
        return output, (memory, statistic)

    def _forward(
        self,
        x: torch.Tensor,
        state: PGDNState | None,
        conv_cache: dict | None,
        padding_mask: torch.Tensor | None,
        offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, PGDNState]:
        if x.ndim != 3 or x.size(-1) != self.d_model or not x.is_floating_point():
            raise ValueError("PGDN input must be floating [B,T,d_model]")
        batch, length, _ = x.shape
        validate_key_padding_mask(padding_mask, batch, length, x.device)
        x = mask_padded_tokens(x, padding_mask)
        work = torch.float64 if x.dtype == torch.float64 else torch.float32
        if state is None:
            state = (
                torch.zeros(
                    batch, self.h, self.dk, self.dv, device=x.device, dtype=work
                ),
                torch.zeros(batch, self.h, self.dk, device=x.device, dtype=work),
            )
        else:
            if not isinstance(state, tuple) or len(state) != 2:
                raise ValueError("pgdn_state must be a (memory, statistic) tuple")
            expected = ((batch, self.h, self.dk, self.dv), (batch, self.h, self.dk))
            if any(
                not isinstance(t, torch.Tensor)
                or not t.is_floating_point()
                or t.shape != shape
                or t.device != x.device
                for t, shape in zip(state, expected)
            ):
                raise ValueError("pgdn_state shapes or devices do not match the input")
            state = (state[0].to(work), state[1].to(work))
        if length == 0:
            return x, state
        q, k, v = self.core._project(x, conv_cache, padding_mask)
        q, k, v = (
            t.view(batch, length, self.h, dim).transpose(1, 2).to(work)
            for t, dim in ((q, self.dk), (k, self.dk), (v, self.dv))
        )
        q, k = self._apply_rope(q, k, offset, padding_mask)
        q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
        g = -self.core.A_log.to(work).exp() * F.softplus(
            self.core.gk_proj(x).to(work) + self.core.dt_bias.to(work)
        )
        g_atk = -self.A_log_atk.to(work).exp() * F.softplus(
            self.a_atk_proj(x).to(work) + self.dt_bias_atk.to(work)
        )
        beta = self.core.beta_proj(x).to(work).sigmoid().transpose(1, 2)
        beta_atk = self.b_atk_proj(x).to(work).sigmoid().transpose(1, 2)
        g, g_atk = g.transpose(1, 2), g_atk.transpose(1, 2)
        if padding_mask is not None:
            pad = padding_mask[:, None, :]
            g, g_atk, beta, beta_atk = (
                t.masked_fill(pad, 0) for t in (g, g_atk, beta, beta_atk)
            )
        # Disable autocast for the recurrence so all matmuls and state carries
        # retain work precision, including the triangular solves.
        with torch.autocast(device_type=x.device.type, enabled=False):
            output, state = self._scan(q, k, v, g, beta, g_atk, beta_atk, state)
        output = self.core.h_rms(output).to(v.dtype)
        output = output * self.core._output_gate(x).sigmoid()
        output = output.transpose(1, 2).reshape(batch, length, self.h * self.dv)
        output = self.core.drop(self.core.o_proj(output.to(x.dtype)))
        return mask_padded_tokens(output, padding_mask), state

    def forward_standalone(
        self,
        x: torch.Tensor,
        state: PGDNState | None = None,
        key_padding_mask: torch.Tensor | None = None,
        *,
        position_offset: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, PGDNState]:
        """Continue from recurrent state at the given RoPE position.

        Pass the number of valid prefix tokens per batch row as
        ``position_offset``. Use ``forward`` with ``layer_state`` for automatic
        position tracking and streaming short convolutions.
        """
        return self._forward(x, state, None, key_padding_mask, position_offset)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        layer_state: dict | None = None,
    ) -> tuple[torch.Tensor, None, dict | None]:
        # Equal-valued clones are still distinct streams: do not silently ignore
        # supplied encoder tensors or partially shared Q/K/V views.
        if any(t is not None and t is not query for t in (key, value)):
            raise ValueError(
                "PGDN supports self-attention only; key and value must be query"
            )
        validate_linear_attention_mask(attn_mask, query, query, True)
        state = layer_state.get("pgdn_state") if layer_state is not None else None
        conv = (
            layer_state.setdefault("pgdn_conv", {}) if layer_state is not None else None
        )
        offset = layer_state.get("pgdn_position", 0) if layer_state is not None else 0
        output, state = self._forward(query, state, conv, key_padding_mask, offset)
        if layer_state is not None:
            layer_state["pgdn_state"] = state
            if self.pos_encoding_type == "rope":
                layer_state["pgdn_position"] = offset + (
                    query.size(1)
                    if key_padding_mask is None
                    else (~key_padding_mask).sum(-1)
                )
        return output, None, layer_state
