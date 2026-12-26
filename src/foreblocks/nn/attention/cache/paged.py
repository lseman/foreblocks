"""foreblocks.nn.attention.cache.paged.

Fixed-page KV cache for autoregressive self-attention (vLLM PagedAttention style).

KV data is stored in fixed-size blocks drawn from a shared pool, with a per-sequence
block table mapping logical token positions to physical blocks. Memory grows in
block_size chunks rather than one contiguous buffer per sequence. Supports both
dense KV tensors and MLA latent modes.

Core API:
- PagedKVCache: block-based KV cache with append/gather/reset operations
- PagedKVCache.ensure: get-or-create cache stored in a per-layer layer_state dict

"""

import torch
import torch.nn as nn
from torch import Tensor

from foreblocks.nn.attention.cache.storage import (
    DensePagedStorage,
    LatentPagedStorage,
)

from .writes import _PagedWrites


class PagedKVCache(_PagedWrites):
    is_compileable = False

    def __init__(
        self,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        latent_dim: int | None = None,
        block_size: int = 128,
        max_blocks: int = 1024,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if n_kv_heads <= 0:
            raise ValueError(f"n_kv_heads must be > 0, got {n_kv_heads}")
        if head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {head_dim}")
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        if max_blocks <= 0:
            raise ValueError(f"max_blocks must be > 0, got {max_blocks}")
        self.B = int(batch_size)
        self.Hkv = int(n_kv_heads)
        self.D = int(head_dim)
        self.block_size = int(block_size)
        self.max_blocks = int(max_blocks)
        self.device = device
        self.dtype = dtype or torch.get_default_dtype()
        self.latent_dim = int(latent_dim) if latent_dim is not None else None
        self.use_latent_cache = self.latent_dim is not None

        # Block IDs come from one global free list across all sequences.
        self._storage = (
            LatentPagedStorage.allocate(
                1,
                self.max_blocks,
                self.block_size,
                self.latent_dim,
                device=self.device,
                dtype=self.dtype,
            )
            if self.use_latent_cache
            else DensePagedStorage.allocate(
                1,
                self.Hkv,
                self.max_blocks,
                self.block_size,
                self.D,
                device=self.device,
                dtype=self.dtype,
            )
        )
        # Per-sequence metadata
        self.block_table: list[list[int]] = [[] for _ in range(self.B)]
        self.write_pos: list[tuple[int, int]] = [
            (0, 0) for _ in range(self.B)
        ]  # (idx_in_table, offset_in_block)
        self.seq_len: Tensor = torch.zeros(self.B, device=self.device, dtype=torch.long)
        self.logical_seq_len: Tensor = torch.zeros(
            self.B, device=self.device, dtype=torch.long
        )
        # Free block pool
        self._device_block_table: Tensor | None = None
        self._free_blocks: list[int] = list(range(self.max_blocks))

    def _batch_view(self, pool):
        return None if pool is None else pool.expand(self.B, *pool.shape[1:])

    @property
    def storage_k(self):
        return self._batch_view(self._storage.key)

    @property
    def storage_v(self):
        return self._batch_view(self._storage.value)

    @property
    def storage_beta(self):
        return self._batch_view(self._storage.beta)

    @property
    def storage_latent(self):
        return self._batch_view(self._storage.latent)

    @property
    def storage_pos(self):
        return self._batch_view(self._storage.position)

    # ---------------------------------------------------------------------
    # Construction / ensure
    # ---------------------------------------------------------------------

    @staticmethod
    def ensure(
        layer_state: dict,
        batch_size: int,
        n_kv_heads: int,
        head_dim: int,
        latent_dim: int | None,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
        max_blocks: int = 1024,
    ) -> "PagedKVCache":
        cache = layer_state.get("paged_cache")
        if cache is None:
            cache = PagedKVCache(
                batch_size=batch_size,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                latent_dim=latent_dim,
                block_size=block_size,
                max_blocks=max_blocks,
                device=device,
                dtype=dtype,
            )
            layer_state["paged_cache"] = cache
        else:
            # Optional sanity check: if shapes change, hard-reset to avoid UB.
            if (
                batch_size != cache.B
                or cache.Hkv != n_kv_heads
                or head_dim != cache.D
                or cache.latent_dim
                != (int(latent_dim) if latent_dim is not None else None)
                or cache.block_size != block_size
            ):
                # You can choose to raise instead if you don't expect this case.
                cache = PagedKVCache(
                    batch_size=batch_size,
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    latent_dim=latent_dim,
                    block_size=block_size,
                    max_blocks=max_blocks,
                    device=device,
                    dtype=dtype,
                )
                layer_state["paged_cache"] = cache
        return cache

    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------

    def _check_batch_index(self, b: int) -> None:
        if not (0 <= b < self.B):
            raise IndexError(f"batch index out of range: {b} (B={self.B})")

    # ---------------------------------------------------------------------
    # Public API: reading (contiguous gather)
    # ---------------------------------------------------------------------
    # These are primarily for debugging / non-paged attention paths.
    # Your fast decode path can operate directly on storage + block_table.

    def _read_slots(self, b: int, start: int = 0, stop: int | None = None) -> Tensor:
        self._check_batch_index(b)
        pages = torch.tensor(
            self.block_table[b], device=self.seq_len.device, dtype=torch.long
        )
        local = torch.arange(
            start, self.get_seq_len(b) if stop is None else stop, device=pages.device
        )
        return (
            pages[local // self.block_size] * self.block_size + local % self.block_size
        )

    def device_block_table(self) -> Tensor:
        """Padded physical page IDs, reused until a row acquires or releases a page."""
        if self._device_block_table is None:
            width = max(map(len, self.block_table))
            self._device_block_table = torch.tensor(
                [row + [0] * (width - len(row)) for row in self.block_table],
                device=self.seq_len.device,
                dtype=torch.int32,
            )
        return self._device_block_table

    def _batched_slots(self) -> tuple[Tensor, Tensor]:
        length = self.max_seq_len()
        local = torch.arange(length, device=self.seq_len.device)
        # Every occupied row has either a partial final page or a full one.
        # Never expose stale values from the unused suffix or another row.
        table = self.device_block_table()
        slots = (
            table[:, local // self.block_size] * self.block_size
            + local % self.block_size
        )
        return slots, local >= self.seq_len[:, None]

    def gather_kv_batched(self) -> tuple[Tensor, Tensor]:
        if self.use_latent_cache:
            raise RuntimeError("KV tensors are not stored in latent mode.")
        slots, padding = self._batched_slots()

        def gather(pool):
            values = pool[0].flatten(1, 2)[:, slots].transpose(0, 1)
            return values.masked_fill(padding[:, None, :, None], 0)

        return gather(self._storage.key), gather(self._storage.value)

    def gather_kv_for_seq(self, b: int) -> tuple[Tensor, Tensor]:
        if self.use_latent_cache:
            raise RuntimeError("KV tensors are not stored in latent mode.")
        slots = self._read_slots(b)
        return (
            self._storage.key[0].flatten(1, 2).index_select(1, slots),
            self._storage.value[0].flatten(1, 2).index_select(1, slots),
        )

    def gather_positions_for_seq(self, b: int) -> Tensor:
        return self._storage.position.view(-1).index_select(0, self._read_slots(b))

    def gather_beta_for_seq(self, b: int) -> Tensor:
        if self.use_latent_cache:
            raise RuntimeError("Beta terms are only stored in dense KV mode.")
        return self._storage.beta[0].flatten(1, 2).index_select(1, self._read_slots(b))

    def gather_latent_batched(self) -> Tensor:
        if not self.use_latent_cache:
            raise RuntimeError("Latent tensors are not stored in standard KV mode.")
        slots, padding = self._batched_slots()
        latent = self._storage.latent.view(-1, self.latent_dim)[slots]
        return latent.masked_fill(padding[:, :, None], 0)

    def gather_latent_for_seq(self, b: int) -> Tensor:
        if not self.use_latent_cache:
            raise RuntimeError("Latent tensors are not stored in standard KV mode.")
        return self._storage.latent.view(-1, self.latent_dim).index_select(
            0, self._read_slots(b)
        )

    def upproject_latent_stream(
        self, k_up_proj: nn.Module, v_up_proj: nn.Module
    ) -> tuple[Tensor, Tensor]:
        """Project all visible latent pages in two batched operations."""
        if not self.use_latent_cache:
            raise RuntimeError("upproject_latent_stream requires latent cache mode.")
        slots, padding = self._batched_slots()
        latent = self._storage.latent.view(-1, self.latent_dim)[slots].masked_fill(
            padding[:, :, None], 0
        )

        def project(layer):
            output = layer(latent).masked_fill(padding[:, :, None], 0)
            return output.view(self.B, slots.size(1), self.Hkv, self.D).transpose(1, 2)

        return project(k_up_proj), project(v_up_proj)

    # ---------------------------------------------------------------------
    # Reset / stats
    # ---------------------------------------------------------------------

    def reset_seq(self, b: int, reset_logical: bool = True) -> None:
        self._check_batch_index(b)
        self._free_blocks.extend(self.block_table[b])
        self._device_block_table = None
        self.block_table[b].clear()
        self.write_pos[b] = (0, 0)
        self.seq_len[b] = 0
        if reset_logical:
            self.logical_seq_len[b] = 0

    def reset_all(self) -> None:
        self._device_block_table = None
        self._free_blocks = list(range(self.max_blocks))
        for b in range(self.B):
            self.block_table[b].clear()
            self.write_pos[b] = (0, 0)
        self.seq_len.zero_()
        self.logical_seq_len.zero_()

    def reset(self) -> None:
        self.reset_all()

    def get_seq_length(self, batch_idx: int | None = None) -> int:
        if batch_idx is None:
            return self.max_logical_seq_len()
        return self.get_logical_seq_len(batch_idx)

    def get_seq_lengths(self) -> Tensor:
        return self.logical_seq_len.clone()

    def get_max_cache_shape(self) -> int:
        return self.max_blocks * self.block_size

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self.max_logical_seq_len() + max_length)
        self.crop_lengths([max_length] * self.B)

    def _trim_page_table(self, b: int, retained: int) -> None:
        pages = (retained + self.block_size - 1) // self.block_size
        table = self.block_table[b]
        if pages < len(table):
            self._free_blocks.extend(table[pages:])
            del table[pages:]
            self._device_block_table = None
        self.write_pos[b] = (
            (pages - 1, retained - (pages - 1) * self.block_size) if pages else (0, 0)
        )

    def rollback_appends(self, logical_limits: Tensor) -> None:
        """Undo a suffix of consecutive appends, preserving compacted history."""
        if (
            logical_limits.shape != self.logical_seq_len.shape
            or logical_limits.dtype != torch.long
        ):
            raise ValueError("expected one int64 logical limit per sequence")
        logical = torch.minimum(self.logical_seq_len, logical_limits)
        retained = self.seq_len - (self.logical_seq_len - logical)
        lengths = retained.tolist()
        if any(length < 0 for length in lengths):
            raise ValueError("rollback exceeds the stored suffix")
        for b, length in enumerate(lengths):
            self._trim_page_table(b, length)
        self.seq_len.copy_(retained)
        self.logical_seq_len.copy_(logical)

    def crop_lengths(self, max_lengths: list[int]) -> None:
        """Discard positions past each sequence's own accepted prefix."""
        if len(max_lengths) != self.B or any(length < 0 for length in max_lengths):
            raise ValueError("expected a non-negative crop length for each sequence")
        for b, max_length in enumerate(max_lengths):
            positions = self.gather_positions_for_seq(b)
            keep = positions < max_length
            # Ordered positions (including compacted histories with gaps) keep
            # a physical prefix. Release trailing pages without copying KV data.
            if not (keep[1:] & ~keep[:-1]).any():
                retained = int(keep.sum().item())
                self._trim_page_table(b, retained)
                self.seq_len[b] = retained
                self.logical_seq_len[b].clamp_max_(
                    min(max_length, torch.iinfo(torch.long).max)
                )
                continue
            if self.use_latent_cache:
                latent = self.gather_latent_for_seq(b)[:, :]
                self.rewrite_seq_latent(
                    b,
                    latent[keep],
                    positions[keep],
                    min(max_length, self.get_seq_length(b)),
                )
            else:
                k, v = self.gather_kv_for_seq(b)
                beta = self.gather_beta_for_seq(b)
                self.rewrite_seq_dense(
                    b,
                    k[:, keep, :],
                    v[:, keep, :],
                    positions[keep],
                    beta_ht=beta[:, keep],
                    logical_seq_len=min(max_length, self.get_seq_length(b)),
                )

    def evict_to_window(self, window_size: int) -> None:
        if window_size < 0:
            raise ValueError("window_size must be non-negative")
        # Physical lengths are already available from the host-side write cursors.
        for b in range(self.B):
            drop = self.get_seq_len(b) - window_size
            if drop <= 0:
                continue
            if window_size == 0:
                self.reset_seq(b, reset_logical=False)
                continue
            pages, remainder = divmod(drop, self.block_size)
            if pages:
                table = self.block_table[b]
                self._free_blocks.extend(table[:pages])
                del table[:pages]
                page, offset = self.write_pos[b]
                self.write_pos[b] = (page - pages, offset)
                self.seq_len[b] -= pages * self.block_size
                self._device_block_table = None
            if remainder:
                # Gather just the retained suffix and reuse its physical indices
                # for every field before the rewrite recycles the source pages.
                slots = self._read_slots(b, remainder, remainder + window_size)
                positions = self._storage.position.view(-1).index_select(0, slots)
                if self.use_latent_cache:
                    latent = self._storage.latent.view(
                        -1, self.latent_dim
                    ).index_select(0, slots)
                    self.rewrite_seq_latent(b, latent, positions)
                else:

                    def gather(pool):
                        return pool[0].flatten(1, 2).index_select(1, slots)

                    self.rewrite_seq_dense(
                        b,
                        gather(self._storage.key),
                        gather(self._storage.value),
                        positions,
                        gather(self._storage.beta),
                    )

    def state_dict(self) -> dict:
        # Pack only live slots, so ragged batches need one transfer per field
        # without padding every sequence to the longest row.
        lengths = [self.get_seq_len(b) for b in range(self.B)]
        logical_lengths = self.logical_seq_len.tolist()
        page_starts = []
        page_sizes = []
        packed = 0
        for pages, length in zip(self.block_table, lengths):
            for page in pages:
                size = min(length, self.block_size)
                page_starts.append(page * self.block_size - packed)
                page_sizes.append(size)
                packed += size
                length -= size
        device = self.seq_len.device
        starts = torch.tensor(page_starts, dtype=torch.long, device=device)
        sizes = torch.tensor(page_sizes, dtype=torch.long, device=device)
        slots = torch.arange(packed, device=device) + starts.repeat_interleave(
            sizes, output_size=packed
        )

        def export(pool, axis):
            return pool.index_select(axis, slots).cpu().split(lengths, dim=axis)

        fields = {"positions": export(self._storage.position.view(-1), 0)}
        if self.use_latent_cache:
            fields["latent"] = export(self._storage.latent.view(-1, self.latent_dim), 0)
        else:
            fields["k"] = export(self._storage.key[0].flatten(1, 2), 1)
            fields["v"] = export(self._storage.value[0].flatten(1, 2), 1)
            fields["beta"] = export(self._storage.beta[0].flatten(1, 2), 1)
        sequences = [
            {
                **{key: rows[b] for key, rows in fields.items()},
                "logical_seq_len": logical_length,
            }
            for b, logical_length in enumerate(logical_lengths)
        ]
        return {
            "config": {
                "batch_size": self.B,
                "n_kv_heads": self.Hkv,
                "head_dim": self.D,
                "latent_dim": self.latent_dim,
                "block_size": self.block_size,
                "max_blocks": self.max_blocks,
                "dtype": self.dtype,
            },
            "sequences": sequences,
        }

    @classmethod
    def from_state_dict(cls, state: dict, *, device=None) -> "PagedKVCache":
        config = dict(state["config"])
        sequences = state["sequences"]
        if len(sequences) != config["batch_size"]:
            raise ValueError("snapshot must contain one sequence per batch row")
        config["device"] = device
        cache = cls(**config)
        for b, item in enumerate(sequences):
            positions = item["positions"].to(cache.storage_pos.device)
            if cache.use_latent_cache:
                cache.rewrite_seq_latent(
                    b,
                    item["latent"].to(device=device, dtype=cache.dtype),
                    positions,
                    item["logical_seq_len"],
                )
            else:
                cache.rewrite_seq_dense(
                    b,
                    item["k"].to(device=device, dtype=cache.dtype),
                    item["v"].to(device=device, dtype=cache.dtype),
                    positions,
                    beta_ht=item["beta"].to(device=device, dtype=cache.dtype),
                    logical_seq_len=item["logical_seq_len"],
                )
        return cache

    def reorder_cache(self, beam_idx: Tensor) -> "PagedKVCache":
        """Copy selected physical pages into an independent beam cache."""
        if (
            beam_idx.ndim != 1
            or beam_idx.numel() == 0
            or beam_idx.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("beam_idx must be a non-empty vector of integer indices")
        order = beam_idx.tolist()
        for b in order:
            self._check_batch_index(b)
        source_pages = [page for b in order for page in self.block_table[b]]
        count = len(source_pages)
        if count > self.max_blocks:
            raise RuntimeError("PagedKVCache: out of blocks (increase max_blocks).")
        new_cache = type(self)(
            len(order),
            self.Hkv,
            self.D,
            self.latent_dim,
            block_size=self.block_size,
            max_blocks=self.max_blocks,
            device=self.seq_len.device,
            dtype=self.dtype,
        )
        # Place occupied pages consecutively. Duplicate parents get distinct
        # pages so that subsequent beam writes cannot overwrite a sibling.
        start = 0
        for dst, src in enumerate(order):
            end = start + len(self.block_table[src])
            new_cache.block_table[dst] = list(range(start, end))
            new_cache.write_pos[dst] = self.write_pos[src]
            start = end
        new_cache._free_blocks = list(range(count, self.max_blocks))
        rows = beam_idx.to(self.seq_len.device, dtype=torch.long)
        new_cache.seq_len.copy_(self.seq_len.index_select(0, rows))
        new_cache.logical_seq_len.copy_(self.logical_seq_len.index_select(0, rows))
        if count:
            pages = torch.tensor(source_pages, device=self.seq_len.device)
            for name, axis in (
                ("key", 2),
                ("value", 2),
                ("beta", 2),
                ("latent", 1),
                ("position", 1),
            ):
                source = getattr(self._storage, name)
                if source is not None:
                    target = getattr(new_cache._storage, name).narrow(axis, 0, count)
                    if torch.is_grad_enabled() and source.requires_grad:
                        target.copy_(source.index_select(axis, pages))
                    else:
                        torch.index_select(source, axis, pages, out=target)
        return new_cache

    def batch_select(self, indices: Tensor) -> "PagedKVCache":
        return self.reorder_cache(indices)

    def to(self, device) -> "PagedKVCache":
        return type(self).from_state_dict(self.state_dict(), device=device)

    # Tiny helpers for debug / logging
    def get_seq_len(self, b: int) -> int:
        self._check_batch_index(b)
        page, offset = self.write_pos[b]
        return page * self.block_size + offset

    def get_logical_seq_len(self, b: int) -> int:
        self._check_batch_index(b)
        return int(self.logical_seq_len[b].item())

    def max_seq_len(self) -> int:
        return max(page * self.block_size + offset for page, offset in self.write_pos)

    def max_logical_seq_len(self) -> int:
        return int(self.logical_seq_len.max().item())

    def num_used_blocks(self) -> int:
        return self.max_blocks - len(self._free_blocks)
