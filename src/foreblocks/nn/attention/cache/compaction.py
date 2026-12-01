"""Attention-aware KV-cache compaction policies.

Experimental KV cache compaction via attention matching.

Retains a subset of KV slots ranked by attention key mass, aggregates nearby
values into retained slots, and stores a learned log-bias (beta) per retained
slot so decode can approximate the removed attention mass. Use when KV cache
size has grown past a trigger threshold and you want to reduce memory without
full truncation.

Parameters are read directly from ``AttentionCacheConfig.matching_*`` — see
that dataclass for the single source of truth on defaults and docs.

Core API:
- AttentionMatchingCompactor: batch compaction over a PagedKVCache

"""

import torch

from foreblocks.nn.attention.cache.paged import PagedKVCache


class AttentionMatchingCompactor:
    def __init__(
        self,
        *,
        keep_ratio: float = 0.25,
        trigger_len: int = 512,
        min_keep: int = 64,
        query_budget: int = 64,
        force_single_step: bool = False,
    ):
        self.keep_ratio = keep_ratio
        self.trigger_len = trigger_len
        self.min_keep = min_keep
        self.query_budget = query_budget
        self.force_single_step = force_single_step

    def should_compact(
        self,
        cache: PagedKVCache,
        batch_idx: int,
        t_new: int,
    ) -> bool:
        physical_len = cache.get_seq_len(batch_idx)
        if physical_len <= max(self.trigger_len, self.min_keep):
            return False
        if t_new <= 0:
            return False
        if self.force_single_step and t_new != 1:
            return False
        target_keep = self._target_keep(physical_len)
        return target_keep < physical_len

    def compact_batch(
        self,
        cache: PagedKVCache,
        q_bhtd: torch.Tensor,
        q_start_pos: torch.Tensor,
        kv_repeat: int,
        scale: float,
        t_new: int,
        update_mask: torch.Tensor | None = None,
        transform_scores=None,
    ) -> None:
        if cache.use_latent_cache:
            raise RuntimeError(
                "Attention-matching compaction currently supports dense KV cache only."
            )
        if kv_repeat <= 0:
            raise ValueError(f"kv_repeat must be > 0, got {kv_repeat}")

        rows = (
            range(cache.B)
            if update_mask is None
            else update_mask.bool().nonzero(as_tuple=True)[0].tolist()
        )
        for b in rows:
            if not self.should_compact(cache, b, t_new=t_new):
                continue
            compacted = self._compact_sequence(
                cache=cache,
                batch_idx=b,
                transform_scores=transform_scores,
                q_bhtd=q_bhtd[b],
                q_start=int(q_start_pos[b].item()),
                kv_repeat=kv_repeat,
                scale=scale,
            )
            if compacted is None:
                continue
            k_comp, v_comp, pos_comp, beta_comp, logical_len = compacted
            cache.rewrite_seq_dense(
                b,
                k_comp,
                v_comp,
                pos_comp,
                beta_ht=beta_comp,
                logical_seq_len=logical_len,
            )

    def _target_keep(self, seq_len: int) -> int:
        keep = int(round(seq_len * float(self.keep_ratio)))
        keep = max(int(self.min_keep), keep)
        return min(seq_len, max(1, keep))

    def _compact_sequence(
        self,
        cache: PagedKVCache,
        batch_idx: int,
        q_bhtd: torch.Tensor,
        transform_scores,
        q_start: int,
        kv_repeat: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        k_full, v_full = cache.gather_kv_for_seq(batch_idx)
        pos_full = cache.gather_positions_for_seq(batch_idx)
        seq_len = int(k_full.size(1))
        if seq_len == 0:
            return None

        target_keep = self._target_keep(seq_len)
        if target_keep >= seq_len:
            return None

        q_ref = self._select_query_budget(q_bhtd, self.query_budget)
        q_pos = (
            q_start
            + q_bhtd.size(1)
            - q_ref.size(1)
            + torch.arange(q_ref.size(1), device=q_ref.device)
        )

        # Accumulate probabilities in at least FP32 across each KV head's query group.
        dtype = torch.promote_types(k_full.dtype, torch.float32)
        keys = k_full.to(dtype)
        beta = cache.gather_beta_for_seq(batch_idx).to(dtype)
        grouped_q = q_ref.to(dtype).reshape(cache.Hkv, kv_repeat * q_ref.size(1), -1)
        with torch.autocast(keys.device.type, enabled=False):
            scores = grouped_q @ keys.transpose(1, 2) * scale
        if transform_scores is not None:
            per_head = scores.reshape(q_ref.size(0), q_ref.size(1), seq_len)
            scores = transform_scores(per_head, batch_idx, pos_full).reshape_as(scores)
        scores = scores + beta[:, None, :]
        future = pos_full[None, :] > q_pos.repeat(kv_repeat)[:, None]
        probabilities = scores.masked_fill(future, -torch.inf).softmax(-1)
        mass = probabilities.nan_to_num().sum(1)
        kept_indices = mass.sum(0).topk(target_keep, sorted=False).indices.sort().values

        k_comp = k_full.index_select(1, kept_indices)
        anchors = keys.index_select(1, kept_indices)
        cluster = (keys @ anchors.transpose(1, 2)).argmax(-1)
        # A retained token represents itself even when keys coincide.
        cluster[:, kept_indices] = torch.arange(target_keep, device=keys.device)
        mass = mass.clamp_min(1e-9)
        cluster_mass = mass.new_zeros(cache.Hkv, target_keep).scatter_add_(
            1, cluster, mass
        )
        weights = mass / cluster_mass.gather(1, cluster)
        values = v_full.to(dtype) * weights.unsqueeze(-1)
        v_comp = values.new_zeros(cache.Hkv, target_keep, values.size(-1))
        v_comp.scatter_add_(1, cluster.unsqueeze(-1).expand_as(values), values)
        v_comp = v_comp.to(v_full.dtype)
        beta_comp = (
            beta[:, kept_indices] + cluster_mass.log() - mass[:, kept_indices].log()
        )
        pos_comp = pos_full.index_select(0, kept_indices)
        logical_len = cache.get_logical_seq_len(batch_idx)
        return k_comp, v_comp, pos_comp, beta_comp, logical_len

    def _select_query_budget(
        self,
        q_bhtd: torch.Tensor,
        query_budget: int,
    ) -> torch.Tensor:
        if q_bhtd.size(1) <= query_budget:
            return q_bhtd
        return q_bhtd[:, -query_budget:, :]
