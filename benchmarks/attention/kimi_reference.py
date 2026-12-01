"""Previous two-outer-product KDA recurrence for benchmark comparisons."""

import torch


def legacy_kda_seq_step(
    S: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    q_t: torch.Tensor,
    alpha_t: torch.Tensor,
    beta_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Step 1: Decay  Diag(α_t) S_{t-1}
    S = alpha_t.unsqueeze(-1) * S  # [BH, Dk, Dv]

    # Step 2: Forget  S − β_t · k_t (k_t^T S)
    kTS = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)  # [BH, Dv]
    S = S - beta_t.unsqueeze(-1) * torch.bmm(
        k_t.unsqueeze(-1), kTS.unsqueeze(1)
    ).squeeze(1)  # [BH, Dk, Dv]

    # Step 3: Write  S + β_t · k_t · v_t^T
    S = S + beta_t.unsqueeze(-1) * torch.bmm(
        k_t.unsqueeze(-1), v_t.unsqueeze(1)
    )  # [BH, Dk, Dv]

    # Output: o_t = S_t^T q_t
    o_t = torch.bmm(S.transpose(1, 2), q_t.unsqueeze(-1)).squeeze(-1)  # [BH, Dv]

    return o_t, S


# ─────────────────────────────────────────────────────────────────────────────
# KDA Chunk-Parallel — verified sequential within chunk
# ─────────────────────────────────────────────────────────────────────────────
def legacy_kda_chunk_parallel(
    S: torch.Tensor,
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    alpha: torch.Tensor,  # [BH, T, Dk] per-step decay in (0, 1]
    beta: torch.Tensor,  # [BH, T, 1] already sigmoid'd
    out: torch.Tensor,
    C: int,
) -> torch.Tensor:
    B, H, T, Dk = Q.shape[:4]
    Dv = V.shape[-1]
    BH = B * H

    # Flatten to [BH, T, D*]
    Qf = Q.view(BH, T, Dk)
    Kf = K.view(BH, T, Dk)
    Vf = V.view(BH, T, Dv)

    for s in range(0, T, C):
        e = min(s + C, T)
        L = e - s

        for step_idx in range(L):
            idx = s + step_idx
            k_t = Kf[:, idx, :]  # [BH, Dk]
            v_t = Vf[:, idx, :]  # [BH, Dv]
            q_t = Qf[:, idx, :]  # [BH, Dk]
            a_t = alpha[:, idx, :]  # [BH, Dk]
            b_t = beta[:, idx, :]  # [BH, 1]

            # Sequential KDA step
            # 1) Decay
            S = a_t.unsqueeze(-1) * S
            # 2) Forget (rank-1 update)
            kTS = torch.bmm(k_t.unsqueeze(1), S).squeeze(1)  # [BH, Dv]
            S = S - b_t.unsqueeze(-1) * torch.bmm(
                k_t.unsqueeze(-1), kTS.unsqueeze(1)
            ).squeeze(1)
            # 3) Write
            S = S + b_t.unsqueeze(-1) * torch.bmm(k_t.unsqueeze(-1), v_t.unsqueeze(1))
            # 4) Output
            out[:, idx, :] = torch.bmm(S.transpose(1, 2), q_t.unsqueeze(-1)).squeeze(-1)

    return S
