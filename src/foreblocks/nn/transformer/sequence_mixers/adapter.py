"""Run encoder mixers through the transformer self-attention interface."""

from __future__ import annotations

import torch
from torch import nn


class SequenceMixerAdapter(nn.Module):
    """Adapt a causal sequence mixer to the existing self-attention interface.

    Bidirectional mode averages shared-weight forward and reversed scans.
    Padding masks use the transformer's True-is-padding convention: valid
    tokens are compacted before scanning, then restored to their positions.
    Arbitrary pairwise masks and incremental state are deliberately unsupported.
    """

    _batch_directions = False

    def __init__(self, mixer: nn.Module, *, bidirectional: bool = True):
        super().__init__()
        self.mixer = mixer
        self.bidirectional = bidirectional

    def _scan(self, x: torch.Tensor) -> torch.Tensor:
        out = self.mixer(x)
        if isinstance(out, tuple):
            out = out[0]
        if not isinstance(out, torch.Tensor) or out.shape != x.shape:
            raise ValueError("sequence mixer must return a tensor of shape [B, T, D]")
        return out

    def _mix(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 0:
            return x
        if not self.bidirectional:
            return self._scan(x)
        # Amortize CUDA launches for small independent Mamba scans. Bound
        # the doubled workspace using padded length and projected width.
        if (
            self._batch_directions
            and x.is_cuda
            and not self.training
            and not torch.is_grad_enabled()
        ):
            chunk = self.mixer.chunk_size or x.size(1)
            padded = ((x.size(1) + chunk - 1) // chunk) * chunk
            width = self.mixer.d_inner + 2 * self.mixer.num_heads * self.mixer.d_state
            if x.size(0) * padded * width <= 3 * 1024**2:
                paired = torch.cat((x, x.flip(1)), dim=0)
                forward, reverse = self._scan(paired).chunk(2, dim=0)
                return (forward + reverse.flip(1)) * 0.5
        forward = self._scan(x)
        backward = self._scan(x.flip(1).contiguous()).flip(1)
        return (forward + backward) * 0.5

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None, None]:
        if key is not query or value is not query:
            raise ValueError("sequence mixers support self-attention only")
        if attn_mask is not None:
            raise ValueError("sequence mixers do not support pairwise attention masks")
        if key_padding_mask is None:
            return self._mix(query), None, None
        if (
            key_padding_mask.dtype != torch.bool
            or key_padding_mask.shape != query.shape[:2]
        ):
            raise ValueError("sequence mixer padding mask must be boolean [B, T]")
        padding = key_padding_mask.to(device=query.device)
        if not padding.any():
            return self._mix(query), None, None
        # Use actual valid lengths: injecting zeros into a recurrent scan
        # still advances its state, and is not equivalent to omitting padding.
        rows = []
        for x, invalid in zip(query, padding):
            indices = (~invalid).nonzero(as_tuple=True)[0]
            compact = x.index_select(0, indices).unsqueeze(0)
            out = self._mix(compact).squeeze(0)
            rows.append(torch.zeros_like(x).index_copy(0, indices, out))
        return torch.stack(rows), None, None
