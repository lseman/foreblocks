"""foreblocks.nn.attention.variants.softpick.

Attention with rectified softmax — eliminates attention sinks via unnormalized weights.

Softpick replaces the standard softmax normalization with a rectified variant whose
weights need not sum to one, removing the forced probability-mass allocation that
produces attention sinks and massive activations. Use when attention sink behavior
is degrading model quality on long sequences.

Core API:
- SoftpickAttentionImpl: Triton-backed or fallback Softpick attention

"""

import warnings

import torch

from foreblocks.nn.attention.variants.base import AttentionOwner


class SoftpickAttentionImpl:
    def __init__(self, context: AttentionOwner):
        self.context = context

    def forward(
        self,
        query,
        key,
        value,
        attn_mask,
        key_padding_mask,
        is_causal,
        need_weights,
        layer_state=None,
        cu_seqlens=None,
        **_,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict | None]:
        if not self.context.backends.get("softpick"):
            warnings.warn(
                "[MultiAttention] SoftPick unavailable, falling back to standard."
            )
            return self.context._fallback_standard.forward(
                query,
                key,
                value,
                attn_mask,
                key_padding_mask,
                is_causal,
                need_weights,
                layer_state=layer_state,
                cu_seqlens=cu_seqlens,
            )

        try:
            from foreblocks.integrations.softpick import (
                load_parallel_softpick_attention,
            )

            parallel_softpick_attn = load_parallel_softpick_attention()

        except Exception as e:
            warnings.warn(
                f"[MultiAttention] SoftPick failed ({e}), falling back to standard."
            )
            return self.context._fallback_standard.forward(
                query,
                key,
                value,
                attn_mask,
                key_padding_mask,
                is_causal,
                need_weights,
                layer_state=layer_state,
                cu_seqlens=cu_seqlens,
            )

        B, T_q, _ = query.shape
        q, k, v, q_start_pos = self.context._prepare_qkv_attention(
            query, key, value, layer_state
        )
        # The kernel uses one time extent for Q, K, and V and always applies
        # a causal mask. Cached continuations can have a longer key sequence.
        if (
            is_causal and not need_weights and attn_mask is None
            and key_padding_mask is None and q.shape[2] == k.shape[2]
            and (layer_state is None or not ("dynamic_lengths" in layer_state or "static_cache" in layer_state))
        ):
            try:
                if cu_seqlens is None:
                    out = parallel_softpick_attn(
                        q, k, v, scale=self.context.scale, head_first=True,
                    )
                else:
                    def pack(tensor):
                        return tensor.transpose(1, 2).flatten(0, 1).unsqueeze(0)

                    out = parallel_softpick_attn(
                        pack(q), pack(k), pack(v), scale=self.context.scale,
                        cu_seqlens=cu_seqlens, head_first=False,
                    )
                    out = out.reshape(B, T_q, q.size(1), -1).transpose(1, 2)
            except Exception as e:
                warnings.warn(
                    f"[MultiAttention] SoftPick failed ({e}), falling back to standard."
                )
            else:
                return (
                    self.context._finalize_projected_output(out, B, T_q, query=query),
                    None,
                    layer_state,
                )

        return self.context._fallback_standard.forward_prepared(
            query, q, k, v, q_start_pos, attn_mask, key_padding_mask,
            is_causal, need_weights, layer_state, cu_seqlens,
        )
