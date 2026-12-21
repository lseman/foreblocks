"""foreblocks.nn.attention.layer.

Flexible multi-method attention implementation with modern backend support.

Provides the AttentionLayer class with support for full MHA/GQA/MQA, multiscale
(dilated), ProbSparse (Informer-style), linear attention, sliding window, and
LSH (Reformer-style) attention methods. Backends include torch (SDPA), xformers,
and flash-attn for optimized execution.

Core API:
- AttentionLayer: enhanced multi-method attention layer with safe SDPA + modern backend support

"""

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Optional dependencies
try:
    import xformers.ops as xops

    HAS_XFORMERS = True
except ImportError:
    HAS_XFORMERS = False

try:
    from flash_attn import flash_attn_func

    HAS_FLASH_ATTN = True
except ImportError:
    flash_attn_func = None
    HAS_FLASH_ATTN = False


class AttentionLayer(nn.Module):
    _VALID_METHODS = frozenset(
        {
            "dot",
            "mha",
            "multiscale",
            "probsparse",
            "linear",
            "sliding_window",
            "lsh",
        }
    )
    _VALID_BACKENDS = frozenset({"torch", "xformers", "flash"})

    def __init__(
        self,
        decoder_hidden_size: int,
        encoder_hidden_size: int | None = None,
        method: str = "mha",
        attention_backend: str = "torch",
        nhead: int = 8,
        n_kv_heads: int | None = None,
        dropout: float = 0.1,
        num_scales: int = 3,
        use_residual_ln: bool = True,
        use_swiglu: bool = True,
        # Method-specific
        sampling_factor: int = 5,
        top_k: int | None = None,
        window_size: int = 512,
        n_hashes: int = 4,
        bucket_size: int = 64,
        # Safety / performance
        force_math_if_exotic_head: bool = True,
        large_batch_limit: int = 65536,
        compile_if_possible: bool = False,
        verbose: bool = False,
    ) -> None:
        super().__init__()

        self._validate(method, attention_backend, decoder_hidden_size, nhead)

        self.decoder_hidden_size = decoder_hidden_size
        self.encoder_hidden_size = encoder_hidden_size or decoder_hidden_size
        self.method = method.lower()
        self.backend = attention_backend.lower()
        self.nhead = nhead
        self.head_dim = decoder_hidden_size // nhead
        self.scale_factor = 1.0 / math.sqrt(self.head_dim)

        # GQA / MQA
        self.n_kv_heads = n_kv_heads or nhead
        assert self.nhead % self.n_kv_heads == 0
        self.n_rep = self.nhead // self.n_kv_heads
        self.kv_dim = self.n_kv_heads * self.head_dim

        # Method params
        self.sampling_factor = sampling_factor
        self.top_k = top_k
        self.window_size = window_size
        self.n_hashes = n_hashes
        self.bucket_size = bucket_size

        self.dropout_p = dropout
        self.dropout = nn.Dropout(dropout)

        self.large_batch_limit = large_batch_limit
        self.force_math_if_exotic_head = force_math_if_exotic_head

        # Build layers
        self._build_projections(use_swiglu)
        self._build_method_specific(num_scales)

        if use_residual_ln:
            self.post_ln = nn.LayerNorm(decoder_hidden_size)

        if verbose:
            self._print_config()

        # Optional torch.compile
        if compile_if_possible and torch.compile is not None:
            try:
                self.forward = torch.compile(
                    self.forward, mode="reduce-overhead", fullgraph=True, dynamic=True
                )
                if verbose:
                    print("[AttentionLayer] torch.compile applied")
            except Exception as e:
                print(f"[AttentionLayer] torch.compile failed: {e}")

    def _validate(self, method: str, backend: str, hidden: int, nhead: int):
        if method not in self._VALID_METHODS:
            raise ValueError(f"Invalid method: {method}")
        if backend not in self._VALID_BACKENDS:
            raise ValueError(f"Invalid backend: {backend}")
        if hidden % nhead != 0:
            raise ValueError(
                f"decoder_hidden_size {hidden} must be divisible by nhead {nhead}"
            )
        if backend == "flash" and not HAS_FLASH_ATTN:
            raise ImportError("flash-attn not installed")
        if backend == "xformers" and not HAS_XFORMERS:
            raise ImportError("xformers not installed")

    def _build_projections(self, use_swiglu: bool) -> None:
        if use_swiglu:
            self.combined_layer = nn.Sequential(
                nn.Linear(
                    self.decoder_hidden_size * 2,
                    self.decoder_hidden_size * 4,
                    bias=False,
                ),
                nn.SiLU(),
                nn.Linear(
                    self.decoder_hidden_size * 4, self.decoder_hidden_size, bias=False
                ),
            )
        else:
            self.combined_layer = nn.Linear(
                self.decoder_hidden_size * 2, self.decoder_hidden_size
            )

        self.encoder_projection = (
            nn.Identity()
            if self.decoder_hidden_size == self.encoder_hidden_size
            else nn.Linear(
                self.encoder_hidden_size, self.decoder_hidden_size, bias=False
            )
        )

        if self.method in {
            "mha",
            "multiscale",
            "probsparse",
            "sliding_window",
            "lsh",
            "dot",
            "linear",
        }:
            self.q_proj = nn.Linear(
                self.decoder_hidden_size, self.decoder_hidden_size, bias=False
            )
            self.k_proj = nn.Linear(self.decoder_hidden_size, self.kv_dim, bias=False)
            self.v_proj = nn.Linear(self.decoder_hidden_size, self.kv_dim, bias=False)

        if self.backend in {"flash", "xformers"} or self.method in {"linear", "lsh"}:
            self.out_proj = nn.Linear(
                self.decoder_hidden_size, self.decoder_hidden_size, bias=False
            )

    def _build_method_specific(self, num_scales: int) -> None:
        if self.method == "multiscale":
            self.scale_projections = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "k": nn.Linear(
                                self.decoder_hidden_size, self.kv_dim, bias=False
                            ),
                            "v": nn.Linear(
                                self.decoder_hidden_size, self.kv_dim, bias=False
                            ),
                        }
                    )
                    for _ in range(num_scales)
                ]
            )
            self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)
            self.dilations = tuple(2**i for i in range(num_scales))
        elif self.method == "linear":
            self.feature_map = nn.Sequential(
                nn.Linear(self.head_dim, self.head_dim), nn.ReLU()
            )
        elif self.method == "lsh":
            self.register_buffer(
                "random_rotations",
                torch.randn(self.n_hashes, self.head_dim, self.head_dim // 2),
            )

    def _print_config(self) -> None:
        gqa = f"GQA ({self.nhead}q / {self.n_kv_heads}kv)" if self.n_rep > 1 else "MHA"
        print(f"[AttentionLayer] {gqa} | method={self.method} | backend={self.backend}")
        print(f"  head_dim={self.head_dim} | dropout={self.dropout_p:.2f}")

    # ────────────────────────────────────────────────────────────────
    #   Backend Helpers
    # ────────────────────────────────────────────────────────────────

    def _safe_sdpa_context(self, q: torch.Tensor):
        if not q.is_cuda:
            return nullcontext()

        B, nh = q.shape[:2]
        eff_batch = B * nh

        preferred = []
        if q.dtype in (torch.float16, torch.bfloat16):
            preferred.append(SDPBackend.FLASH_ATTENTION)
        preferred += [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

        if (
            self.force_math_if_exotic_head
            and self.head_dim not in (8, 16, 32, 64, 128, 256)
        ) or eff_batch > self.large_batch_limit:
            preferred = [SDPBackend.MATH]

        return sdpa_kernel(backends=preferred)

    @staticmethod
    def _blocked_keys(attn_mask, key_padding_mask):
        blocked = attn_mask
        if blocked is not None and blocked.ndim not in (2, 4):
            raise ValueError("attn_mask must have shape [Q, K] or [B, H, Q, K]")
        if key_padding_mask is not None:
            padding = key_padding_mask[:, None, None, :]
            blocked = padding if blocked is None else blocked | padding
        return blocked

    def _torch_sdpa(self, q, k, v, attn_mask=None, key_padding_mask=None):
        B, H, Tq, _ = q.shape
        blocked = self._blocked_keys(attn_mask, key_padding_mask)
        use_gqa = (H != k.size(1) and q.is_cuda and blocked is None
                   and q.dtype in (torch.float16, torch.bfloat16))
        # SDPA boolean masks use True for positions that may participate.
        combined_mask = None if blocked is None else (~blocked).expand(B, H, Tq, k.size(2))
        original_shape = q.shape
        if H != k.size(1) and not use_gqa:
            # A KV head can attend to all of its query heads as a single row
            # sequence. Fold the same axes in the mask to preserve visibility.
            q = q.reshape(B, k.size(1), self.n_rep * Tq, q.size(-1))
            if combined_mask is not None:
                combined_mask = combined_mask.reshape(B, k.size(1), self.n_rep * Tq, k.size(2))
        out = self._run_sdpa(q, k, v, combined_mask, use_gqa)
        return out.reshape(original_shape)

    def _run_sdpa(self, q, k, v, combined_mask, use_gqa):
        B, H = q.shape[:2]
        drop_p = self.dropout_p if self.training else 0.0

        eff_batch = B * H
        if eff_batch > self.large_batch_limit:
            chunk_b = max(1, self.large_batch_limit // H)
            outs = []
            for s in range(0, B, chunk_b):
                e = min(s + chunk_b, B)
                chunk_mask = combined_mask[s:e] if combined_mask is not None else None
                out_chunk = F.scaled_dot_product_attention(
                    q[s:e],
                    k[s:e],
                    v[s:e],
                    attn_mask=chunk_mask,
                    dropout_p=drop_p,
                    enable_gqa=use_gqa,
                )
                outs.append(out_chunk)
            return torch.cat(outs, dim=0)

        try:
            with self._safe_sdpa_context(q):
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=combined_mask, dropout_p=drop_p, enable_gqa=use_gqa
                )
        except RuntimeError as e:
            if "batch size" in str(e).lower() or "seed" in str(e).lower():
                with sdpa_kernel([SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(
                        q, k, v, combined_mask, drop_p, enable_gqa=use_gqa
                    )
            raise

    def _flash(self, q, k, v):
        output_dtype = q.dtype
        dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.float16
        q = q.transpose(1, 2).contiguous().to(dtype)
        k = k.transpose(1, 2).contiguous().to(dtype)
        v = v.transpose(1, 2).contiguous().to(dtype)
        drop = self.dropout_p if self.training else 0.0
        out = flash_attn_func(q, k, v, dropout_p=drop, causal=False)
        return out.transpose(1, 2).to(output_dtype)

    def _xformers(self, q, k, v):
        q = q.transpose(1, 2).contiguous()
        k = self._repeat_kv(k).transpose(1, 2).contiguous()
        v = self._repeat_kv(v).transpose(1, 2).contiguous()
        drop = self.dropout_p if self.training else 0.0
        out = xops.memory_efficient_attention(q, k, v, p=drop)
        return out.transpose(1, 2)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        B, nh_kv, T, D = x.shape
        x = x[:, :, None].expand(-1, -1, self.n_rep, -1, -1)
        return x.reshape(B, nh_kv * self.n_rep, T, D)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, D = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, H * D)

    # ────────────────────────────────────────────────────────────────
    #   Forward
    # ────────────────────────────────────────────────────────────────

    def forward(
        self,
        decoder_hidden: torch.Tensor | tuple[torch.Tensor, ...],
        encoder_outputs: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(decoder_hidden, tuple):
            dec_h = decoder_hidden[0][-1]
        else:
            dec_h = (
                decoder_hidden[:, -1] if decoder_hidden.dim() == 3 else decoder_hidden
            )

        if self.method == "sliding_window":
            start = max(0, encoder_outputs.size(1) - self.window_size)
            encoder_outputs = encoder_outputs[:, start:]
            if attn_mask is not None and attn_mask.size(-1) != 1:
                attn_mask = attn_mask[..., start:]
            if key_padding_mask is not None:
                key_padding_mask = key_padding_mask[:, start:]
        if key_padding_mask is not None:
            # Remove padding before linear projections: zero attention weights
            # cannot cancel a NaN value or its contribution to weight gradients.
            encoder_outputs = encoder_outputs.masked_fill(key_padding_mask.unsqueeze(-1), 0)
        enc = self.encoder_projection(encoder_outputs)

        method_fn = {
            "dot": self._dot_attention,
            "mha": self._mha_attention,
            "multiscale": self._multiscale_attention,
            "probsparse": self._single_query_attention,
            "linear": self._linear_attention,
            "sliding_window": self._single_query_attention,
            "lsh": self._lsh_attention,
        }[self.method]

        ctx, weights = method_fn(dec_h, enc, attn_mask, key_padding_mask)

        combined = torch.cat([ctx, dec_h], dim=-1)
        out = self.combined_layer(combined)

        if hasattr(self, "post_ln"):
            out = self.post_ln(out + dec_h)

        return torch.tanh(out), weights

    # ────────────────────────────────────────────────────────────────
    #   Method implementations
    # ────────────────────────────────────────────────────────────────

    def _project_qkv(self, query: torch.Tensor, enc: torch.Tensor):
        B, T, _ = enc.shape
        q = self.q_proj(query).view(B, -1, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(enc).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(enc).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def _decoder_sdpa(self, q, k, v, attn_mask, key_padding_mask):
        if attn_mask is None and key_padding_mask is None:
            if self.backend == "flash":
                return self._flash(q, k, v)
            if self.backend == "xformers":
                return self._xformers(q, k, v)
        return self._torch_sdpa(q, k, v, attn_mask, key_padding_mask)

    def _decoder_scores(self, q, k):
        # Each KV head serves consecutive query heads. Treat those
        # single-token queries as rows of the same matrix product.
        grouped_q = q.reshape(q.size(0), k.size(1), self.n_rep, q.size(-1))
        scores = grouped_q @ k.transpose(-1, -2)
        return scores.reshape(q.size(0), self.nhead, 1, k.size(2))

    def _dot_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q, k, v = self._project_qkv(q1, enc)

        out = self._decoder_sdpa(q, k, v, attn_mask, key_padding_mask)

        ctx = self._combine_heads(out)[:, 0]
        if hasattr(self, "out_proj"):
            ctx = self.out_proj(ctx)

        weights = None
        if not self.training:
            blocked = self._blocked_keys(attn_mask, key_padding_mask)
            dtype = torch.promote_types(q.dtype, torch.float32)
            with torch.autocast(device_type=q.device.type, enabled=False):
                scores = self._decoder_scores(q.to(dtype) * self.scale_factor, k.to(dtype))
                if blocked is not None:
                    scores = scores.masked_fill(blocked, -torch.inf)
                    scores = scores.masked_fill(blocked.all(dim=-1, keepdim=True), 0)
                probabilities = scores.softmax(dim=-1)
                if blocked is not None:
                    probabilities = probabilities.masked_fill(blocked, 0)
                weights = probabilities.mean(dim=1)[:, 0].to(q.dtype)

        return ctx, weights

    def _mha_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q, k, v = self._project_qkv(q1, enc)

        out = self._decoder_sdpa(q, k, v, attn_mask, key_padding_mask)

        ctx = self._combine_heads(out)[:, 0]
        if hasattr(self, "out_proj"):
            ctx = self.out_proj(ctx)

        return ctx, None

    def _multiscale_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q = (
            self.q_proj(q1)
            .view(-1, 1, self.nhead, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        outs = []
        for i, dilation in enumerate(self.dilations):
            if dilation > 1:
                e = enc[:, ::dilation, :]
                kpm = (
                    key_padding_mask[:, ::dilation]
                    if key_padding_mask is not None
                    else None
                )
            else:
                e = enc
                kpm = key_padding_mask

            B, T, _ = e.shape
            k_i = (
                self.scale_projections[i]["k"](e)
                .view(B, T, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v_i = (
                self.scale_projections[i]["v"](e)
                .view(B, T, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )

            scale_mask = attn_mask[..., ::dilation] if attn_mask is not None else None
            if self.backend == "xformers" and scale_mask is None and kpm is None:
                o = self._xformers(q, k_i, v_i)
            else:
                o = self._torch_sdpa(q, k_i, v_i, scale_mask, kpm)

            outs.append(self._combine_heads(o))

        S = torch.stack(outs, dim=0)
        w = F.softmax(self.scale_weights, dim=0).view(-1, 1, 1, 1)
        combined = (S * w).sum(dim=0)
        ctx = combined[:, 0]

        return ctx, None

    def _single_query_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q, k, v = self._project_qkv(q1, enc)
        # ProbSparse selects the highest-scoring queries. Decoder attention
        # supplies exactly one query, so selection always retains it.
        out = self._torch_sdpa(q, k, v, attn_mask, key_padding_mask)
        ctx = self._combine_heads(out)[:, 0]
        return ctx, None

    def _linear_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q, k, v = self._project_qkv(q1, enc)
        # This layer decodes one query. Reducing over keys directly also
        # supports per-head masks without allocating a feature outer product.
        dtype = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(device_type=q.device.type, enabled=False):
            q = F.elu(q.to(dtype)) + 1
            k = F.elu(k.to(dtype)) + 1
            weights = self._decoder_scores(q, k)
            blocked = self._blocked_keys(attn_mask, key_padding_mask)
            if blocked is not None:
                weights = weights.masked_fill(blocked, 0)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-6)
            weights = weights.reshape(q.size(0), k.size(1), self.n_rep, k.size(2))
            out = (weights @ v.to(dtype)).reshape_as(q).to(v.dtype)
        ctx = self._combine_heads(out)[:, 0]
        ctx = self.out_proj(ctx)
        return ctx, None

    def _lsh_attention(self, dec_h, enc, attn_mask=None, key_padding_mask=None):
        q1 = dec_h.unsqueeze(1)
        q, k, v = self._project_qkv(q1, enc)
        # A key is eligible when every sign bit agrees in at least one hash.
        rotations = self.random_rotations[..., :8]
        powers = 1 << torch.arange(rotations.size(-1), device=q.device)

        def buckets(x):
            signs = torch.einsum("bhtd,rdk->bhtrk", x, rotations) > 0
            return (signs * powers).sum(dim=-1)

        query_buckets = buckets(q)
        key_buckets = self._repeat_kv(buckets(k))
        blocked = ~(query_buckets == key_buckets).any(dim=-1).unsqueeze(2)
        if attn_mask is not None:
            blocked = blocked | attn_mask
        out = self._torch_sdpa(q, k, v, blocked, key_padding_mask)
        ctx = self._combine_heads(out)[:, 0]
        ctx = self.out_proj(ctx)
        return ctx, None
