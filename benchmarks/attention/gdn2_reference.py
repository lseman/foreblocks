"""Previous inverse-cumulative-decay GDN2 chunk fallback for benchmarking."""

import torch


def legacy_gdn2_chunk(
    self,
    S0: torch.Tensor,  # [BH, Dk, Dv]  incoming state
    Q: torch.Tensor,  # [BH, T, Dk]   normalised query
    K: torch.Tensor,  # [BH, T, Dk]   normalised key
    V: torch.Tensor,  # [BH, T, Dv]   value
    b: torch.Tensor,  # [BH, T, dk, 1]  erase gate
    w: torch.Tensor,  # [BH, T, dv, 1]  write gate
    alpha: torch.Tensor,  # [BH, T, dk, 1]  channel-wise decay
    out: torch.Tensor,  # [BH, T, Dv]  output buffer
    C: int,
) -> torch.Tensor:
    T = Q.shape[1]
    dtype = S0.dtype
    work = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    # Promote to working precision and squeeze gate trailing dims.
    # Gates arrive as [BH, T, dk|dv, 1]; squeeze the trailing singleton.
    Qf, Kf, Vf = Q.to(work), K.to(work), V.to(work)
    bf = b.to(work).squeeze(-1)  # [BH, T, dk]  erase gate
    wf = w.to(work).squeeze(-1)  # [BH, T, dv]  write gate
    af = alpha.to(work).squeeze(-1)  # [BH, T, dk]  channel-wise decay

    S0f = S0.to(work)
    eye_cache = torch.eye(C, device=Qf.device, dtype=work)

    for s in range(0, T, C):
        e = min(s + C, T)
        L = e - s
        Qc, Kc, Vc = Qf[:, s:e], Kf[:, s:e], Vf[:, s:e]  # [BH, L, dk|dv]
        bc, wc = bf[:, s:e], wf[:, s:e]  # [BH, L, dk|dv]
        ac = af[:, s:e]  # [BH, L, dk]

        # ── 1. Cumulative within-chunk decay γ_r = ∏_{i≤r} α_i ─────────
        # log-space cumsum for stability; γ is the decay from chunk start
        # (exclusive of the token's own step is handled by indexing below).
        log_alpha = ac.clamp_min(1e-12).log()  # [BH, L, dk]
        log_gamma = torch.cumsum(log_alpha, dim=1)  # [BH, L, dk]  (inclusive)
        gamma = log_gamma.exp()  # [BH, L, dk]

        # Gated erase/write directions.
        e_dir = bc * Kc  # e_r = b_r ⊙ k_r   [BH, L, dk]
        z_tgt = wc * Vc  # z_r = w_r ⊙ v_r   [BH, L, dv]

        # ── 2. Decay-normalised vectors (Mamba2 / KDA trick) ───────────
        # Pull all decay onto a common frame so cross-token interactions
        # use bounded ratios γ_r/γ_j ∈ (0,1] for r ≥ j.
        #   k̄_j = γ_j^{-1} ⊙ k_j ,  ē_r = γ_r ⊙ e_r ,  q̄_r = γ_r ⊙ q_r
        inv_gamma = (-log_gamma).exp()  # γ^{-1}            [BH, L, dk]
        K_bar = Kc * inv_gamma  # [BH, L, dk]
        E_bar = e_dir * gamma  # [BH, L, dk]
        Q_bar = Qc * gamma  # [BH, L, dk]

        # ── 3. WY transform: A = (I + tril(Ē K̄ᵀ, -1))⁻¹ ───────────────
        # The within-chunk delta interactions (token r erases content
        # written by earlier tokens j<r along direction e_r).
        EK = torch.einsum("bik,bjk->bij", E_bar, K_bar)  # [BH, L, L]
        Tmat = torch.tril(EK, diagonal=-1)
        I_L = eye_cache[:L, :L]
        A_mat = I_L + Tmat  # lower-tri, unit diag

        # Pseudo-write U = A·Z and pseudo-erase Y = A·(Ē·S0-readout coeff).
        #   For each token r: w-update is z_r minus what e_r reads from S0
        #   and from earlier in-chunk writes. Solve the triangular systems.
        # Readout of S0 along the (decayed) erase direction:
        E_S0 = torch.einsum("bik,bkd->bid", E_bar, S0f)  # [BH, L, dv]
        rhs = z_tgt - E_S0  # [BH, L, dv]
        U = torch.linalg.solve_triangular(A_mat, rhs, upper=False)  # [BH, L, dv]

        # ── 4. Output O_r = q_r·S_r ───────────────────────────────────
        # Inter-chunk part: q̄_r · S0  (decayed readout of incoming state)
        O_inter = torch.einsum("bik,bkd->bid", Q_bar, S0f)  # [BH, L, dv]
        # Intra-chunk part: causal attention over this chunk's pseudo-writes,
        #   coeff_{rj} = 1_{r≥j} · (q̄_r · k̄_j)   (bounded decay ratios)
        QK = torch.einsum("bik,bjk->bij", Q_bar, K_bar)  # [BH, L, L]
        QK = torch.tril(QK, diagonal=0)
        O_intra = torch.einsum("bij,bjd->bid", QK, U)  # [BH, L, dv]
        out[:, s:e] = (O_inter + O_intra).to(dtype)

        # ── 5. State carry S_C = Diag(γ_L)·S0 + Σ_j (γ_L/γ_j ⊙ k_j) uⱼᵀ ─
        gamma_end = gamma[:, -1:, :]  # [BH, 1, dk]  γ at chunk end
        K_tail = Kc * (gamma_end * inv_gamma)  # (γ_L/γ_j) ⊙ k_j  [BH, L, dk]
        Kt_U = torch.einsum("bjk,bjd->bkd", K_tail, U)  # [BH, dk, dv]
        S0f = gamma_end.transpose(1, 2) * S0f + Kt_U  # [BH, dk, dv]

    return S0f.to(dtype)
