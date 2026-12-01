"""foreblocks.kernels.attention.paged_decode.

Triton kernel for paged KV-cache autoregressive decode.

Implements causal attention over a block-based KV cache with a per-sequence block
table, supporting grouped query attention (GQA) via kv_repeat. Computes
softmax(q·K^T)·V while respecting causal masking and variable sequence lengths.
Use when running autoregressive decode with paged KV cache allocation.

Core API:
- triton_paged_decode: single-kernel paged decode for [B, H, T, D] query tensors

"""

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _paged_decode_kernel(
        Q,
        K_storage,
        V_storage,
        Positions,
        Beta,
        Slopes,
        Temperature,
        BlockTable,
        SeqLen,
        QStart,
        OutPartial,  # [B, Hq, Tq, NS, D] fp32, unnormalized acc
        Stats,
        scale,
        Tq: tl.constexpr,
        D: tl.constexpr,
        BS: tl.constexpr,
        BLOCKS_PER_SPLIT: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        kv_repeat: tl.constexpr,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kblock,
        stride_kbs,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vblock,
        stride_vbs,
        stride_vd,
        stride_beta_h,
        ALIBI: tl.constexpr,
        LEARNED_TEMP: tl.constexpr,
        SOFTCAP: tl.constexpr,
        stride_bt_b,
        stride_bt_s,
    ):
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_ts = tl.program_id(2)
        pid_tq = pid_ts // NUM_SPLITS
        split = pid_ts % NUM_SPLITS

        pid_hkv = pid_hq // kv_repeat
        seq_len = tl.load(SeqLen + pid_b)
        q_start = tl.load(QStart + pid_b)

        d_offs = tl.arange(0, D)
        bs_offs = tl.arange(0, BS)

        q_ptr = Q + pid_b * stride_qb + pid_hq * stride_qh + pid_tq * stride_qt
        q = tl.load(q_ptr + d_offs * stride_qd).to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        q_abs = q_start + pid_tq

        for i in range(BLOCKS_PER_SPLIT):
            blk_idx = split * BLOCKS_PER_SPLIT + i
            active_blk = blk_idx * BS < seq_len
            phys_blk = tl.load(
                BlockTable + pid_b * stride_bt_b + blk_idx * stride_bt_s,
                mask=active_blk,
                other=0,
            )

            blk_start = blk_idx * BS
            blen = tl.minimum(BS, tl.maximum(seq_len - blk_start, 0))
            bs_mask = bs_offs < blen
            slot = phys_blk.to(tl.int64) * BS + bs_offs
            positions = tl.load(Positions + slot, mask=active_blk & bs_mask, other=0)
            kv_mask = active_blk & bs_mask & (positions <= q_abs)

            k_base = (
                K_storage
                + pid_b * stride_kb
                + pid_hkv * stride_kh
                + phys_blk.to(tl.int64) * stride_kblock
            )
            k_block = tl.load(
                k_base + bs_offs[:, None] * stride_kbs + d_offs[None, :] * stride_kd,
                mask=kv_mask[:, None],
                other=0.0,
            )

            scores = tl.sum(q[None, :] * k_block.to(tl.float32), axis=1) * scale
            if LEARNED_TEMP:
                scores *= tl.load(Temperature + pid_hq).to(tl.float32)
            if SOFTCAP is not None:
                scores = libdevice.tanh(scores / SOFTCAP) * SOFTCAP
            scores += tl.load(Beta + pid_hkv * stride_beta_h + slot, kv_mask, 0).to(
                tl.float32
            )
            if ALIBI:
                scores -= tl.load(Slopes + pid_hq).to(tl.float32) * (
                    q_abs - positions
                ).to(tl.float32)
            scores = tl.where(kv_mask, scores, -float("inf"))

            m_new = tl.maximum(m_i, tl.max(scores))
            shift = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp(m_i - shift)
            scores_exp = tl.exp(scores - shift)

            l_i = alpha * l_i + tl.sum(scores_exp)
            acc = alpha * acc

            v_base = (
                V_storage
                + pid_b * stride_vb
                + pid_hkv * stride_vh
                + phys_blk.to(tl.int64) * stride_vblock
            )
            v_block = tl.load(
                v_base + bs_offs[:, None] * stride_vbs + d_offs[None, :] * stride_vd,
                mask=kv_mask[:, None],
                other=0.0,
            )

            acc += tl.sum(scores_exp[:, None] * v_block, axis=0)
            m_i = m_new

        row = (
            (pid_b.to(tl.int64) * tl.num_programs(1) + pid_hq) * Tq + pid_tq
        ) * NUM_SPLITS + split
        if NUM_SPLITS == 1:
            tl.store(OutPartial + row * D + d_offs, acc / tl.where(l_i == 0, 1.0, l_i))
        else:
            tl.store(OutPartial + row * D + d_offs, acc)
            tl.store(Stats + row * 2, m_i)
            tl.store(Stats + row * 2 + 1, l_i)


def triton_paged_decode(
    q: torch.Tensor,
    cache,
    kv_repeat: int,
    scale: float,
    q_start_pos: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    softcap: float | None = None,
) -> torch.Tensor:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available")
    if not q.is_cuda:
        raise RuntimeError("Triton paged decode requires CUDA tensors")
    if getattr(cache, "use_latent_cache", False):
        raise RuntimeError("Triton paged decode currently supports dense KV cache only")

    B, Hq, Tq, D = q.shape
    if B != cache.B or D != cache.D or kv_repeat <= 0 or Hq != cache.Hkv * kv_repeat:
        raise ValueError("query shape and kv_repeat must match the paged cache")
    if q.device != cache.seq_len.device:
        raise ValueError("query and cache must share a device")
    if (
        q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or cache.dtype != q.dtype
    ):
        raise ValueError("paged decode needs matching FP16, BF16, or FP32 inputs")
    if Tq == 0:
        return torch.empty_like(q)
    if D <= 0:
        raise ValueError("Invalid head dimension")
    if D & (D - 1) != 0 or cache.block_size & (cache.block_size - 1) != 0:
        # tl.arange needs power-of-2 extents; fail fast before kernel compile
        raise RuntimeError(
            "Triton paged decode requires power-of-2 head_dim and block_size"
        )

    bt_tensor = cache.device_block_table()
    max_seq_blocks = bt_tensor.size(1)
    if max_seq_blocks == 0:
        return torch.zeros_like(q)

    if q_start_pos is None:
        q_start = torch.zeros(B, dtype=torch.int32, device=q.device)
    else:
        q_start = q_start_pos.to(device=q.device).contiguous()
        if q_start.ndim != 1 or q_start.shape[0] != B:
            raise ValueError("q_start_pos must be shape [B]")

    # ── Flash-decoding split-K ──────────────────────────────────────────
    # A (B, Hq, Tq) grid alone can leave most SMs idle during decode
    # (e.g. B=1, H=8, Tq=1 → 8 programs). When the grid is small and the
    # context long, split the KV blocks across programs and merge the
    # partial softmaxes in a second GPU kernel.
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    n_programs = B * Hq * Tq
    if n_programs < 2 * sm_count and max_seq_blocks > 24:
        num_splits = min(
            max_seq_blocks, max(2, min(32, (2 * sm_count) // max(n_programs, 1)))
        )
    else:
        num_splits = 1

    if alibi_slopes is not None:
        if alibi_slopes.numel() != Hq or alibi_slopes.device != q.device:
            raise ValueError(
                "ALiBi requires one slope per query head on the query device"
            )
        slopes = alibi_slopes.contiguous()
    else:
        slopes = q_start
    if temperature is not None and (
        temperature.numel() != Hq or temperature.device != q.device
    ):
        raise ValueError(
            "temperature must supply one value per query head on the query device"
        )
    key, value = cache.storage_k, cache.storage_v
    position, beta = cache.storage_pos, cache.storage_beta
    common_strides = dict(
        stride_qb=q.stride(0),
        stride_qh=q.stride(1),
        stride_qt=q.stride(2),
        stride_qd=q.stride(3),
        stride_kb=key.stride(0),
        stride_kh=key.stride(1),
        stride_kblock=key.stride(2),
        stride_kbs=key.stride(3),
        stride_kd=key.stride(4),
        stride_vb=value.stride(0),
        stride_vh=value.stride(1),
        stride_vblock=value.stride(2),
        stride_vbs=value.stride(3),
        stride_vd=value.stride(4),
        stride_beta_h=beta.stride(1),
        ALIBI=alibi_slopes is not None,
        stride_bt_b=bt_tensor.stride(0),
        stride_bt_s=bt_tensor.stride(1),
    )

    out = q.new_empty(q.shape)
    if num_splits > 1:
        shape = (B, Hq, Tq, num_splits)
        partial = q.new_empty((*shape, D), dtype=torch.float32)
        stats = q.new_empty((*shape, 2), dtype=torch.float32)
    else:
        partial, stats = out, out
    _paged_decode_kernel[(B, Hq, Tq * num_splits)](
        q,
        key,
        value,
        position,
        beta,
        slopes,
        temperature.contiguous() if temperature is not None else q_start,
        bt_tensor,
        cache.seq_len,
        q_start,
        partial,
        stats,
        scale,
        Tq=Tq,
        D=D,
        BS=cache.block_size,
        kv_repeat=kv_repeat,
        BLOCKS_PER_SPLIT=triton.cdiv(max_seq_blocks, num_splits),
        NUM_SPLITS=num_splits,
        LEARNED_TEMP=temperature is not None,
        SOFTCAP=softcap,
        **common_strides,
    )
    if num_splits > 1:
        from foreblocks.kernels.attention.causal_decode import merge_softmax_partials

        merge_softmax_partials(partial, stats, out)
    return out
