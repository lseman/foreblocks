"""Previous row-wise masked short convolution for benchmark comparisons."""

import torch
import torch.nn as nn

from foreblocks.nn.attention.algorithms.linear.base import (
    mask_padded_tokens,
    validate_key_padding_mask,
)


def legacy_streaming_causal_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
    cache: dict | None = None,
    key: str = "history",
    *,
    activation: str | None = None,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convolve [B,T,D], retaining raw inputs needed by the next chunk."""
    from foreblocks.kernels.attention.short_conv import streaming_short_conv

    history = cache.get(key) if cache is not None else None
    if padding_mask is None:
        output, next_history = streaming_short_conv(
            x, conv.weight.squeeze(1), conv.bias, history, activation=activation
        )
    else:
        validate_key_padding_mask(padding_mask, x.size(0), x.size(1), x.device)
        clean = mask_padded_tokens(x, padding_mask)
        if history is None:
            history = x.new_zeros(x.size(0), x.size(2), conv.kernel_size[0] - 1)
        outputs, histories = [], []
        for b in range(x.size(0)):
            valid = (~padding_mask[b]).nonzero().flatten()
            # Preserve zero gradients for an entirely padded convolution.
            row = clean[b : b + 1] * 0 + conv.weight.sum() * 0
            if conv.bias is not None:
                row = row + conv.bias.sum() * 0
            next_row_history = history[b : b + 1]
            if valid.numel():
                values, next_row_history = streaming_short_conv(
                    clean[b : b + 1].index_select(1, valid),
                    conv.weight.squeeze(1),
                    conv.bias,
                    next_row_history,
                    activation=activation,
                )
                row = row.index_copy(1, valid, values)
            outputs.append(row)
            histories.append(next_row_history)
        output, next_history = torch.cat(outputs), torch.cat(histories)
    if cache is not None:
        cache[key] = next_history
    return output
