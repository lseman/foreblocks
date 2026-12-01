"""Previous DeltaNet WY implementation, retained only as a benchmark baseline."""

from math import ceil

import torch
import torch.nn.functional as F


def legacy_chunk_forward(self, q, k, v, S, beta):
    B, H, L, D = q.shape
    n_chunks = ceil(L / self.chunk_size)
    last_size = L % self.chunk_size if L % self.chunk_size > 0 else self.chunk_size

    padding = self.chunk_size - last_size if last_size > 0 else 0
    # Right-pad the sequence dim (not d_head): real tokens stay at [:L] so
    # causal alignment is preserved and the trailing pad is cropped away.
    q_p, k_p, v_p, beta_p = (F.pad(x, (0, 0, 0, padding)) for x in (q, k, v, beta))

    S = S.clone()
    L_padded = L + padding
    o = torch.zeros(B, H, L_padded, D, device=q.device, dtype=q.dtype)

    for idx in range(n_chunks):
        s = idx * self.chunk_size
        e = min(s + self.chunk_size, L_padded)
        C = e - s

        Q = q_p[:, :, s:e]
        K = k_p[:, :, s:e]
        V = v_p[:, :, s:e]
        B_t = beta_p[:, :, s:e]

        K_b = K * B_t  # β·k   [B, H, C, D]
        S_swapped = S.transpose(-1, -2)  # Sᵀ = [k, v]   [B, H, D, D]

        # WY representation of this chunk's delta updates.
        #   T = (I + tril(β·K·Kᵀ, -1))⁻¹
        #   u = T · (β·V - β·K·Sᵀ)   ("pseudo-values", β folded in)
        I_C = (
            torch.eye(C, device=Q.device, dtype=Q.dtype)
            .unsqueeze(0)
            .unsqueeze(0)
            .repeat(B, H, 1, 1)
        )
        A_mat = I_C + torch.tril(K_b @ K.transpose(-1, -2), -1)
        T = torch.linalg.solve_triangular(A_mat.float(), I_C.float(), upper=False).to(
            Q.dtype
        )
        U = T @ (B_t * V - K_b @ S_swapped)  # [B, H, C, D]  pseudo-values

        # Output: inter-chunk readout from the old state + causal intra-chunk
        # contribution of this chunk's own pseudo-values. Diagonal is included
        # since token t reads the state *after* writing its own update.
        Q_scaled = Q / self.d_head**0.5
        M = (
            torch.tril(torch.ones(C, C, device=Q.device, dtype=Q.dtype))
            .unsqueeze(0)
            .unsqueeze(0)
        )
        A_intra = (Q_scaled @ K.transpose(-1, -2)) * M
        out = Q_scaled @ S_swapped + A_intra @ U  # [B, H, C, D]

        o[:, :, s:e] = out

        # State carry: S += Σ_t u_t ⊗ k_t   (S is [v, k])
        S = S + U.transpose(-1, -2) @ K

    # Crop to original sequence length
    o = o[:, :, :L]
    return o, S
