"""Dense and latent page allocation, appends and sequence rewrites.

PagedKVCache owns the page table, write cursors and backing storage."""

from collections.abc import Iterable

import torch
from torch import Tensor


class _PagedWrites:
    def check_append_capacity(self, rows: Iterable[int], tokens: int) -> None:
        required = 0
        for b in rows:
            available = (
                self.block_size - self.write_pos[b][1] if self.block_table[b] else 0
            )
            missing = max(0, tokens - available)
            required += (missing + self.block_size - 1) // self.block_size
        if required > len(self._free_blocks):
            raise RuntimeError("PagedKVCache: out of blocks (increase max_blocks).")

    def _alloc_block_for_seq(self, b: int) -> None:
        self._check_batch_index(b)
        if not self._free_blocks:
            raise RuntimeError("PagedKVCache: out of blocks (increase max_blocks).")
        self._device_block_table = None
        blk = self._free_blocks.pop()
        self.block_table[b].append(blk)
        self.write_pos[b] = (len(self.block_table[b]) - 1, 0)

    def _prepare_sequence_write(self, b: int, tokens: int, replace: bool) -> None:
        if replace:
            blocks = (tokens + self.block_size - 1) // self.block_size
            if blocks > len(self.block_table[b]) + len(self._free_blocks):
                raise RuntimeError("PagedKVCache: out of blocks (increase max_blocks).")
            self.reset_seq(b, reset_logical=False)
        else:
            self.check_append_capacity((b,), tokens)

    def _claim_slots(self, b: int, tokens: int) -> slice | Tensor:
        table = self.block_table[b]
        if not table or self.write_pos[b][1] == self.block_size:
            self._alloc_block_for_seq(b)
        page, offset = self.write_pos[b]
        end = offset + tokens
        pages = (end + self.block_size - 1) // self.block_size
        if pages == 1:
            start = table[page] * self.block_size + offset
            slots = slice(start, start + tokens)
        else:
            for _ in range(pages - 1):
                self._alloc_block_for_seq(b)
            physical = torch.tensor(
                table[page:], device=self.seq_len.device, dtype=torch.long
            )
            local = torch.arange(offset, end, device=self.seq_len.device)
            slots = (
                physical[local // self.block_size] * self.block_size
                + local % self.block_size
            )
        self.write_pos[b] = (page + pages - 1, end - (pages - 1) * self.block_size)
        return slots

    def _append_dense_with_meta(
        self,
        k_htd: Tensor,
        v_htd: Tensor,
        b: int,
        positions_t: Tensor,
        beta_ht: Tensor | None = None,
        *,
        replace: bool = False,
    ) -> None:
        if self.use_latent_cache:
            raise RuntimeError(
                "Dense append with metadata is unavailable in latent mode."
            )
        self._check_batch_index(b)
        if k_htd.ndim == 2:
            k_htd = k_htd.unsqueeze(1)
        if v_htd.ndim == 2:
            v_htd = v_htd.unsqueeze(1)
        if k_htd.ndim != 3 or v_htd.ndim != 3:
            raise ValueError("k/v must be [Hkv,T,D] or [Hkv,D]")
        if k_htd.shape != v_htd.shape:
            raise ValueError(
                f"k and v must have same shape, got {k_htd.shape} vs {v_htd.shape}"
            )
        if k_htd.shape[0] != self.Hkv or k_htd.shape[2] != self.D:
            raise ValueError(
                f"Expected [Hkv,T,D]=[{self.Hkv},T,{self.D}], got {tuple(k_htd.shape)}"
            )
        if positions_t.ndim != 1 or positions_t.numel() != k_htd.size(1):
            raise ValueError(
                f"positions must be [T], got {tuple(positions_t.shape)} for T={k_htd.size(1)}"
            )
        if beta_ht is not None and beta_ht.shape != (self.Hkv, k_htd.size(1)):
            raise ValueError(
                f"beta must be [Hkv,T]=[{self.Hkv},{k_htd.size(1)}], got {tuple(beta_ht.shape)}"
            )

        if any(
            t.layout != torch.strided
            for t in (k_htd, v_htd, beta_ht, positions_t)
            if t is not None
        ):
            raise ValueError("paged cache writes require strided tensors")
        # Finish conversions before replacing existing pages or claiming new slots.
        k_htd = k_htd.to(self._storage.key)
        v_htd = v_htd.to(self._storage.value)
        if beta_ht is not None:
            beta_ht = beta_ht.to(self._storage.beta)
        positions_t = positions_t.to(self._storage.position)
        self._prepare_sequence_write(b, positions_t.numel(), replace)
        if positions_t.numel() == 0:
            return
        slots = self._claim_slots(b, positions_t.numel())
        self._storage.key[0].flatten(1, 2)[:, slots] = k_htd
        self._storage.value[0].flatten(1, 2)[:, slots] = v_htd
        self._storage.beta[0].flatten(1, 2)[:, slots] = (
            0 if beta_ht is None else beta_ht
        )
        self._storage.position.view(-1)[slots] = positions_t
        self.seq_len[b] += positions_t.numel()

    def _append_latent_with_positions(
        self,
        latent_tl: Tensor,
        positions_t: Tensor,
        b: int,
        *,
        replace: bool = False,
    ) -> None:
        if not self.use_latent_cache:
            raise RuntimeError(
                "Latent append with positions requires latent cache mode."
            )
        self._check_batch_index(b)
        if latent_tl.ndim == 1:
            latent_tl = latent_tl.unsqueeze(0)
        if latent_tl.ndim != 2:
            raise ValueError("latent must be [T,L] or [L]")
        if latent_tl.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent_dim={self.latent_dim}, got {latent_tl.shape[1]}"
            )
        if positions_t.ndim != 1 or positions_t.numel() != latent_tl.size(0):
            raise ValueError(
                f"positions must be [T], got {tuple(positions_t.shape)} for T={latent_tl.size(0)}"
            )

        if latent_tl.layout != torch.strided or positions_t.layout != torch.strided:
            raise ValueError("paged cache writes require strided tensors")
        latent_tl = latent_tl.to(self._storage.latent)
        positions_t = positions_t.to(self._storage.position)
        self._prepare_sequence_write(b, positions_t.numel(), replace)
        if positions_t.numel() == 0:
            return
        slots = self._claim_slots(b, positions_t.numel())
        self._storage.latent[0].flatten(0, 1)[slots] = latent_tl
        self._storage.position.view(-1)[slots] = positions_t
        self.seq_len[b] += positions_t.numel()

    # ---------------------------------------------------------------------
    # Public API: writing
    # ---------------------------------------------------------------------

    def append(self, k_bhdt: Tensor, v_bhdt: Tensor) -> None:
        if self.use_latent_cache:
            raise RuntimeError(
                "PagedKVCache is in latent mode; use append_latent/append_step_latent."
            )
        if k_bhdt.ndim != 4:
            raise ValueError(
                f"k_bhdt must be [B, Hkv, T_new, D], got shape {tuple(k_bhdt.shape)}"
            )
        if v_bhdt.ndim != 4:
            raise ValueError(
                f"v_bhdt must be [B, Hkv, T_new, D], got shape {tuple(v_bhdt.shape)}"
            )
        if k_bhdt.shape != v_bhdt.shape:
            raise ValueError(
                f"k and v must have same shape, got {k_bhdt.shape} vs {v_bhdt.shape}"
            )
        if k_bhdt.shape[0] != self.B:
            raise ValueError(f"Expected batch_size={self.B}, got {k_bhdt.shape[0]}")
        if k_bhdt.shape[1] != self.Hkv:
            raise ValueError(f"Expected n_kv_heads={self.Hkv}, got {k_bhdt.shape[1]}")
        if k_bhdt.shape[3] != self.D:
            raise ValueError(f"Expected head_dim={self.D}, got {k_bhdt.shape[3]}")
        T_new = k_bhdt.size(2)
        if T_new == 0:
            return

        self.check_append_capacity(range(self.B), T_new)
        steps = torch.arange(T_new, device=self.seq_len.device)
        for b in range(self.B):
            positions = steps + self.logical_seq_len[b]
            self._append_dense_with_meta(k_bhdt[b], v_bhdt[b], b, positions)
            self.logical_seq_len[b] += T_new

    def append_step(self, k_htd: Tensor, v_htd: Tensor, b: int) -> None:
        if self.use_latent_cache:
            raise RuntimeError(
                "PagedKVCache is in latent mode; use append_step_latent instead."
            )
        self._check_batch_index(b)
        if k_htd.ndim == 2:
            k_htd = k_htd.unsqueeze(1)
        if v_htd.ndim == 2:
            v_htd = v_htd.unsqueeze(1)
        if k_htd.ndim != 3 or v_htd.ndim != 3:
            raise ValueError("k/v must be [Hkv,T,D] or [Hkv,D]")
        if k_htd.shape != v_htd.shape:
            raise ValueError(
                f"k and v must have same shape, got {k_htd.shape} vs {v_htd.shape}"
            )
        if k_htd.shape[0] != self.Hkv or k_htd.shape[2] != self.D:
            raise ValueError(
                f"Expected [Hkv,T,D]=[{self.Hkv},T,{self.D}], got {tuple(k_htd.shape)}"
            )
        positions = self.logical_seq_len[b] + torch.arange(
            k_htd.size(1), device=self.seq_len.device
        )
        self._append_dense_with_meta(k_htd, v_htd, b, positions)
        self.logical_seq_len[b] += k_htd.size(1)

    def append_latent(self, latent_btl: Tensor) -> None:
        if not self.use_latent_cache:
            raise RuntimeError("PagedKVCache is not in latent mode.")
        if latent_btl.ndim != 3:
            raise ValueError(
                f"latent_btl must be [B,T,L], got {tuple(latent_btl.shape)}"
            )
        if latent_btl.shape[0] != self.B:
            raise ValueError(f"Expected batch_size={self.B}, got {latent_btl.shape[0]}")
        if latent_btl.shape[2] != self.latent_dim:
            raise ValueError(
                f"Expected latent_dim={self.latent_dim}, got {latent_btl.shape[2]}"
            )
        T_new = latent_btl.size(1)
        if T_new == 0:
            return
        self.check_append_capacity(range(self.B), T_new)
        for b in range(self.B):
            self.append_step_latent(latent_btl[b], b)

    def append_step_latent(self, latent_tl: Tensor, b: int) -> None:
        if not self.use_latent_cache:
            raise RuntimeError("PagedKVCache is not in latent mode.")
        self._check_batch_index(b)
        if latent_tl.ndim == 1:
            latent_tl = latent_tl.unsqueeze(0)
        if latent_tl.ndim != 2:
            raise ValueError("latent must be [T,L] or [L]")
        if latent_tl.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected latent_dim={self.latent_dim}, got {latent_tl.shape[1]}"
            )

        positions = self.logical_seq_len[b] + torch.arange(
            latent_tl.size(0), device=self.seq_len.device
        )
        self._append_latent_with_positions(latent_tl, positions, b)
        self.logical_seq_len[b] += latent_tl.size(0)

    @staticmethod
    def _validated_logical_length(length: int | None) -> int | None:
        if length is None:
            return None
        length = int(length)
        if not 0 <= length <= torch.iinfo(torch.long).max:
            raise ValueError("logical_seq_len must be a nonnegative int64 length")
        return length

    def rewrite_seq_dense(
        self,
        b: int,
        k_htd: Tensor,
        v_htd: Tensor,
        positions_t: Tensor,
        beta_ht: Tensor | None = None,
        logical_seq_len: int | None = None,
    ) -> None:
        if self.use_latent_cache:
            raise RuntimeError("Dense rewrite is unavailable in latent cache mode.")
        logical_seq_len = self._validated_logical_length(logical_seq_len)
        self._append_dense_with_meta(
            k_htd, v_htd, b, positions_t, beta_ht=beta_ht, replace=True
        )
        if logical_seq_len is not None:
            self.logical_seq_len[b] = logical_seq_len

    def rewrite_seq_latent(
        self,
        b: int,
        latent_tl: Tensor,
        positions_t: Tensor,
        logical_seq_len: int | None = None,
    ) -> None:
        if not self.use_latent_cache:
            raise RuntimeError("Latent rewrite requires latent cache mode.")
        logical_seq_len = self._validated_logical_length(logical_seq_len)
        self._append_latent_with_positions(latent_tl, positions_t, b, replace=True)
        if logical_seq_len is not None:
            self.logical_seq_len[b] = logical_seq_len
