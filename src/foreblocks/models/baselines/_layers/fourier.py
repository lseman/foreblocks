"""Vectorized Fourier operators adapted from THUML layers/FourierCorrelation.py.

Store sampled modes alongside learned weights so restoring a checkpoint never
silently changes its spectral basis.
"""

import numpy as np
import torch
from torch import nn


def _indices(length, count, method):
    indices = list(range(length // 2))
    if method == "random":
        np.random.shuffle(indices)
    return torch.tensor(sorted(indices[:count]), dtype=torch.long)


class _Spectral(nn.Module):
    def __init__(self, width, heads, length, modes, method):
        super().__init__()
        self.register_buffer("query_modes", _indices(length, modes, method))
        size = width // heads
        shape = (heads, size, size, len(self.query_modes))
        self.scale = 1 / (width * width)
        self.weights1 = nn.Parameter(torch.rand(shape) * self.scale)
        self.weights2 = nn.Parameter(torch.rand(shape) * self.scale)

    def transform(self, coefficients):
        weights = torch.complex(self.weights1, self.weights2)
        return torch.einsum("bhex,heox->bhox", coefficients, weights)

    @staticmethod
    def spectrum(x):
        return torch.fft.rfft(x.permute(0, 2, 3, 1), dim=-1)


class FourierBlock(_Spectral):
    def __init__(
        self, in_channels, out_channels, n_heads, seq_len, modes, mode_select_method
    ):
        super().__init__(in_channels, n_heads, seq_len, modes, mode_select_method)

    def forward(self, q, k, v, mask):
        spectrum = self.spectrum(q)
        mixed = self.transform(spectrum.index_select(-1, self.query_modes))
        # THUML packs selected frequencies into the first output slots.
        output = torch.zeros_like(spectrum)
        output[..., : mixed.size(-1)] = mixed
        return torch.fft.irfft(output, n=q.size(1)).contiguous(), None


class FourierCrossAttention(_Spectral):
    def __init__(
        self,
        in_channels,
        out_channels,
        seq_len_q,
        seq_len_kv,
        modes,
        mode_select_method,
        num_heads,
    ):
        super().__init__(in_channels, num_heads, seq_len_q, modes, mode_select_method)
        self.register_buffer(
            "key_modes", _indices(seq_len_kv, modes, mode_select_method)
        )

    def forward(self, q, k, v, mask):
        spectrum = self.spectrum(q)
        queries = spectrum.index_select(-1, self.query_modes)
        keys = self.spectrum(k).index_select(-1, self.key_modes)
        affinity = torch.einsum("bhex,bhey->bhxy", queries, keys)
        gates = torch.complex(affinity.real.tanh(), affinity.imag.tanh())
        # The reference uses the key spectrum for both correlation and retrieval.
        values = torch.einsum("bhxy,bhey->bhex", gates, keys)
        mixed = self.transform(values)
        output = torch.zeros_like(spectrum).index_copy(-1, self.query_modes, mixed)
        return torch.fft.irfft(output * self.scale, n=q.size(1)).contiguous(), None
