"""Working precision for architecture routing and regularization."""

import torch


def routing_logits(logits: torch.Tensor) -> torch.Tensor:
    """Keep temperature scaling, sampling and probability floors in FP32 or FP64."""
    if logits.dtype in (torch.float16, torch.bfloat16):
        return logits.float()
    return logits
