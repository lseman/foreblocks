"""Previous padded GLA chunk implementation for benchmark comparisons."""

from math import ceil

import torch
import torch.nn.functional as F


def legacy_chunk_forward(
    self,
    q: torch.Tensor,  # [B, H, L, D]
    k: torch.Tensor,  # [B, H, L, D]
    v: torch.Tensor,  # [B, H, L, D]
    gk: torch.Tensor,  # [B, H, L, D]  (log-decay)
    S: torch.Tensor,  # [B, H, D, D]
) -> torch.Tensor:
    B, H, L, D = q.shape
    n_chunks = ceil(L / self.chunk_size)
    last_size = L % self.chunk_size if L % self.chunk_size > 0 else self.chunk_size

    padding = self.chunk_size - last_size if last_size > 0 else 0
    # Right-pad the sequence dim (not head_dim): real tokens stay at [:L] so
    # chunk indices align with real positions; trailing pad is cropped away.
    q_p, k_p, v_p, gk_p = (
        F.pad(x, (0, 0, 0, padding)) for x in (q, k, v, gk)
    )  # each [B, H, L+pad, D]

    # Local cumulative sum of gk within each chunk
    gk_cumsum = gk_p.reshape(B, H, n_chunks, self.chunk_size, D).cumsum(3)
    gk_cumsum = gk_cumsum.reshape(B, H, L + padding, D)

    L_padded = L + padding
    o = torch.zeros(B, H, L_padded, D, device=q.device, dtype=q.dtype)
    S = S.clone()

    for idx in range(n_chunks):
        s = idx * self.chunk_size
        e = s + self.chunk_size  # full chunk; trailing pad cropped at the end
        C = e - s  # actual chunk size

        Q = q_p[:, :, s:e]
        K = k_p[:, :, s:e]
        V = v_p[:, :, s:e]
        G = gk_cumsum[:, :, s:e]

        # Inter-chunk: (Q*scale)*exp(G) @ S
        qg = (Q * self.scale) * torch.exp(G)
        o_inter = torch.einsum("bhlk,bhkv->bhlv", qg, S)

        # Intra-chunk: A = Q_hat @ K_hat^T
        G_base = gk_cumsum[:, :, idx * self.chunk_size]  # [B, H, D]
        Q_hat = Q * torch.exp(G - G_base.unsqueeze(2)) * self.scale
        K_hat = K * torch.exp(G_base.unsqueeze(2) - G)
        A = torch.matmul(Q_hat, K_hat.transpose(-1, -2))  # [B, H, C, C]
        A_mask = torch.tril(torch.ones(1, 1, C, C, device=q.device, dtype=torch.bool))
        A = A.masked_fill(~A_mask, 0.0)
        o_intra = torch.einsum("bhls,bhsv->bhlv", A, V)

        o[:, :, s:e] = o_inter + o_intra

        # State carry
        gk_last = G[:, :, -1]
        S = S * torch.exp(gk_last).unsqueeze(-1)

        w = torch.exp(gk_last.unsqueeze(2) - G)
        K_scaled = K * w
        S = S + torch.einsum("bhlk,bhlv->bhkv", K_scaled, V)

    return o[:, :, :L], S  # crop trailing padding
