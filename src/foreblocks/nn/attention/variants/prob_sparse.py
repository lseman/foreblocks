"""foreblocks.nn.attention.variants.prob_sparse.

ProbSparse self-attention via query sparsity sampling (arXiv:2012.07436).

https://arxiv.org/abs/2012.07436

Only a small number of queries dominate the attention distribution. ProbSparse
identifies "active" queries via a cheap max-mean sparsity measure against a
sample of keys, computes full attention only for top-u queries, and fills the
rest with the mean of visible values. Causal and query-specific masks use exact
attention since global query ranking can reveal information across those masks.

Core API:
- ProbSparseAttentionImpl: ProbSparse variant from Informer

"""

import math

import torch
import torch.nn.functional as F

from foreblocks.nn.attention.preparation.masking import align_dense_cache_masks
from foreblocks.nn.attention.variants.base import AttentionOwner


class ProbSparseAttentionImpl:
    def __init__(self, context: AttentionOwner):
        self.context = context

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        layer_state=None,
        **_,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        B, T_q, _ = query.shape
        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
        )
        attn_mask, key_padding_mask = align_dense_cache_masks(
            layer_state, q, k, q_start_pos, attn_mask, key_padding_mask
        )
        out, weights = self._prob_sparse_attention(
            q,
            k,
            v,
            attn_mask,
            key_padding_mask,
            is_causal,
            need_weights,
            q_start_pos,
        )
        return self.context._finalize_projected_output(out, B, T_q, query=query), weights, layer_state

    def _prob_sparse_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        is_causal: bool,
        need_weights: bool,
        q_start_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, H, T_q, D = q.shape
        T_k = k.size(2)

        u = max(1, min(T_q, int(5 * math.log(max(T_q, 2)))))
        sample_k = max(1, min(T_k, int(math.ceil(5 * math.log(max(T_k, 2))))))

        if (
            u >= T_q or sample_k >= T_k or attn_mask is not None
            or (is_causal and not self.context.cross_attention)
            or self.context.use_alibi or self.context.use_learned_temp
            or self.context.use_multiscale_mask or self.context.logit_softcap is not None
        ):
            return self.context._compute_attention(
                q,
                k,
                v,
                attn_mask,
                key_padding_mask,
                is_causal,
                need_weights,
                q_start_pos=q_start_pos,
            )

        k = self.context._repeat_kv(k)
        v = self.context._repeat_kv(v)
        stride = max(1, T_k // sample_k)
        k_sample = k[:, :, ::stride, :][:, :, :sample_k, :]
        scores_sample = torch.matmul(q, k_sample.transpose(-2, -1)) * self.context.scale
        if key_padding_mask is None:
            sparsity = scores_sample.amax(-1) - scores_sample.mean(-1)
        else:
            blocked = key_padding_mask.bool()[:, None, None, :]
            sampled_mask = blocked[..., ::stride][..., :sample_k]
            count = (~sampled_mask).sum(-1)
            mean = scores_sample.masked_fill(sampled_mask, 0).sum(-1) / count.clamp_min(1)
            peak = scores_sample.masked_fill(sampled_mask, float("-inf")).amax(-1)
            sparsity = (peak - mean).masked_fill(count == 0, 0)

        _, top_idx = torch.topk(sparsity, k=u, dim=-1)
        top_q = torch.gather(
            q,
            2,
            top_idx.unsqueeze(-1).expand(-1, -1, -1, D),
        )

        scores = torch.matmul(top_q, k.transpose(-2, -1)) * self.context.scale

        if key_padding_mask is not None:
            scores = scores.masked_fill(blocked, float("-inf"))
        empty = torch.isneginf(scores).all(-1, keepdim=True)
        weights = F.softmax(scores.masked_fill(empty, 0), dim=-1).masked_fill(empty, 0)
        weights = self.context._dropout_weights(weights)

        top_out = torch.matmul(weights, v)

        if key_padding_mask is None:
            mean_value = v.mean(dim=2, keepdim=True)
        else:
            valid = ~blocked.transpose(-1, -2)
            count = valid.sum(2, keepdim=True).clamp_min(1)
            acc_dtype = torch.float32 if v.dtype in (torch.float16, torch.bfloat16) else v.dtype
            total = v.masked_fill(~valid, 0).sum(2, keepdim=True, dtype=acc_dtype)
            mean_value = (total / count).to(v.dtype)
        output = mean_value.expand(B, H, T_q, D).clone()
        output.scatter_(
            2,
            top_idx.unsqueeze(-1).expand(-1, -1, -1, D),
            top_out,
        )

        full_weights = None
        if need_weights:
            if key_padding_mask is None:
                full_weights = weights.new_full((B, H, T_q, T_k), 1 / T_k)
            else:
                uniform = (~blocked).to(weights.dtype) / (~blocked).sum(-1, keepdim=True).clamp_min(1)
                full_weights = uniform.expand(B, H, T_q, T_k).clone()
            full_weights.scatter_(
                2,
                top_idx.unsqueeze(-1).expand(-1, -1, -1, T_k),
                weights,
            )

        output = self.context._apply_subquery_norm(output)
        return self.context._apply_gated_attention(output), full_weights
