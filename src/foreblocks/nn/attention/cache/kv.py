"""foreblocks.nn.attention.cache.kv.

Unified KV provider abstraction for dense and paged key-value caches.

Abstracts KV retrieval and appending behind a single interface, supporting both
contiguous dense storage (via dict-backed accumulation) and block-based paged
storage (wrapping PagedKVCache). Use as the KV accessor in your attention
implementation — the provider handles gathering, MLA latent decoding, and
batch-indexed appends.

Core API:
- KVProvider: abstract base for KV retrieval/appending
- DenseKVProvider: dense dict-backed KV accumulation
- PagedKVProvider: paged block-table KV wrapping PagedKVCache

"""

from abc import ABC, abstractmethod
from copy import copy

import torch
import torch.nn as nn

from foreblocks.nn.attention.cache.paged import PagedKVCache


class KVProvider(ABC):
    @abstractmethod
    def get_kv(
        self,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        kv_latent: torch.Tensor | None = None,
        batch_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    @abstractmethod
    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_idx: int,
        kv_latent: torch.Tensor | None = None,
    ) -> None: ...

    @abstractmethod
    def get_current_length(self, batch_idx: int) -> int: ...

    def get_start_positions(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.tensor(
            [self.get_current_length(b) for b in range(batch_size)],
            device=device,
            dtype=torch.long,
        )


class DenseKVProvider(KVProvider):
    def __init__(
        self,
        layer_state: dict | None,
        cross_attention: bool,
        use_mla: bool = False,
        k_up_proj: nn.Module | None = None,
        v_up_proj: nn.Module | None = None,
    ):
        self.layer_state = layer_state if layer_state is not None else {}
        self.cross_attention = cross_attention
        self.use_mla = bool(use_mla)
        self.k_up_proj = k_up_proj
        self.v_up_proj = v_up_proj
        self._batch_states: dict[int, dict] = {}

    def _get_batch_state(self, b: int) -> dict:
        """Start each indexed row from its own part of the shared prefix."""
        if b < 0:
            raise IndexError("batch index must be nonnegative")
        if b not in self._batch_states:
            length = self.get_current_length(b)
            self._batch_states[b] = {
                key: tensor[b][..., :length, :]
                for key in ("k", "v", "kv_latent")
                if isinstance(tensor := self.layer_state.get(key), torch.Tensor)
            }
        return self._batch_states[b]

    def get_start_positions(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self._batch_states:
            return super().get_start_positions(batch_size, device)
        lengths = self.layer_state.get("dynamic_lengths")
        if lengths is not None:
            return lengths.to(device)
        return torch.full((batch_size,), self.get_current_length(0), device=device, dtype=torch.long)

    def get_kv(
        self,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        kv_latent: torch.Tensor | None = None,
        batch_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cross_attention:
            return new_k, new_v

        # Batched (per-token) mode
        if batch_idx is not None:
            state = self._get_batch_state(batch_idx)
            if self.use_mla:
                if kv_latent is None:
                    raise ValueError("MLA path expects kv_latent in DenseKVProvider.get_kv")
                if self.k_up_proj is None or self.v_up_proj is None:
                    raise RuntimeError(
                        "MLA projections are not configured in DenseKVProvider"
                    )
                prev_latent = state.get("kv_latent")
                if isinstance(prev_latent, torch.Tensor):
                    latent_full = torch.cat([prev_latent, kv_latent], dim=0)
                else:
                    latent_full = kv_latent
                state["kv_latent"] = latent_full
                T = latent_full.size(0)
                Hkv = new_k.size(0)
                D = new_k.size(-1)
                k_full = (
                    self.k_up_proj(latent_full)
                    .view(T, Hkv, D)
                    .transpose(0, 1)
                )
                v_full = (
                    self.v_up_proj(latent_full)
                    .view(T, Hkv, D)
                    .transpose(0, 1)
                )
                return k_full, v_full

            prev_k = state.get("k")
            prev_v = state.get("v")
            if isinstance(prev_k, torch.Tensor):
                k_full = torch.cat([prev_k, new_k], dim=1)
                v_full = torch.cat([prev_v, new_v], dim=1)
            else:
                k_full, v_full = new_k, new_v
            state["k"] = k_full
            state["v"] = v_full
            return k_full, v_full

        active = self.layer_state.get("cache_update_mask")
        ragged = active is not None or "dynamic_lengths" in self.layer_state
        if ragged:
            batch, _, count, _ = new_k.shape
            starts = self.get_start_positions(batch, new_k.device)
            if active is not None:
                active = active.to(device=new_k.device, dtype=torch.bool)
                if active.shape != (batch,):
                    raise ValueError("cache_update_mask must have shape [B]")
            lengths = starts + (count if active is None else active.long() * count)
            # Keep at least a chunk of storage for fully inactive initial rows.
            if active is None:
                previous = self.layer_state["kv_latent" if self.use_mla else "k"]
                capacity = previous.size(-2) + count
            else:
                capacity = max(count, int(lengths.max().item()))
            steps = torch.arange(count, device=new_k.device)
            slots = starts[:, None] + steps
            if active is not None:
                slots = torch.where(active[:, None], slots, steps)

        def append_rows(name, chunk):
            previous = self.layer_state.get(name)
            if not ragged:
                return (
                    chunk if previous is None else torch.cat((previous, chunk), dim=-2)
                )
            shape = (*chunk.shape[:-2], capacity, chunk.size(-1))
            result = chunk.new_zeros(shape)
            if previous is not None:
                retained = min(capacity, previous.size(-2))
                result[..., :retained, :] = previous[..., :retained, :]
            index = slots.reshape(batch, *([1] * (chunk.ndim - 3)), count, 1).expand_as(
                chunk
            )
            if active is not None:
                chunk = torch.where(
                    active.view(batch, *([1] * (chunk.ndim - 1))),
                    chunk,
                    result.gather(-2, index),
                )
            if active is not None and result.requires_grad:
                # Gather backward retains the pre-write tensor.
                return result.scatter(-2, index, chunk)
            return result.scatter_(-2, index, chunk)

        # Shared (prefill) mode — concatenate across batch dim
        if self.use_mla:
            if kv_latent is None:
                raise ValueError("MLA path expects kv_latent in DenseKVProvider.get_kv")
            if self.k_up_proj is None or self.v_up_proj is None:
                raise RuntimeError(
                    "MLA projections are not configured in DenseKVProvider"
                )

            latent_full = append_rows("kv_latent", kv_latent)
            self.layer_state["kv_latent"] = latent_full
            if ragged:
                self.layer_state["dynamic_lengths"] = lengths

            B, T, _ = latent_full.shape
            k_full = (
                self.k_up_proj(latent_full)
                .view(B, T, new_k.size(1), new_k.size(3))
                .transpose(1, 2)
            )
            v_full = (
                self.v_up_proj(latent_full)
                .view(B, T, new_v.size(1), new_v.size(3))
                .transpose(1, 2)
            )
            return k_full, v_full

        k_full, v_full = append_rows("k", new_k), append_rows("v", new_v)
        if ragged:
            self.layer_state["dynamic_lengths"] = lengths
        self.layer_state["k"] = k_full
        self.layer_state["v"] = v_full
        return k_full, v_full

    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_idx: int,
        kv_latent: torch.Tensor | None = None,
    ) -> None:
        """Append new KV tokens for a single batch member.

        Used when the caller wants to accumulate state incrementally
        (e.g. during token-by-token decode) rather than calling get_kv
        which triggers concatenation + up-projection on every call.
        """
        if self.use_mla:
            if kv_latent is None:
                raise ValueError("MLA append expects kv_latent.")
            state = self._get_batch_state(batch_idx)
            prev = state.get("kv_latent")
            if isinstance(prev, torch.Tensor):
                state["kv_latent"] = torch.cat([prev, kv_latent], dim=0)
            else:
                state["kv_latent"] = kv_latent
            return

        state = self._get_batch_state(batch_idx)
        prev_k = state.get("k")
        prev_v = state.get("v")
        if isinstance(prev_k, torch.Tensor):
            state["k"] = torch.cat([prev_k, k], dim=1)
            state["v"] = torch.cat([prev_v, v], dim=1)
        else:
            state["k"] = k
            state["v"] = v

    def get_current_length(self, batch_idx: int) -> int:
        if self.cross_attention:
            return 0
        if batch_idx not in self._batch_states and "dynamic_lengths" in self.layer_state:
            return int(self.layer_state["dynamic_lengths"][batch_idx].item())
        state = self._batch_states.get(batch_idx, self.layer_state)
        tensor = state.get("kv_latent" if self.use_mla else "k")
        if not isinstance(tensor, torch.Tensor):
            return 0
        return tensor.size(-2)


class StaticKVCache:
    is_compileable = True

    def __init__(
        self,
        batch_size: int,
        num_heads: int,
        max_cache_len: int,
        head_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ):
        shape = (batch_size, num_heads, max_cache_len, head_dim)
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)
        self.lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        self.occupied = torch.zeros(batch_size, max_cache_len, device=device, dtype=torch.bool)
        self.max_cache_len = int(max_cache_len)

    @property
    def length(self) -> torch.Tensor:
        return self.lengths.max()

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_position: torch.Tensor | None = None,
        update_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value_states.shape != key_states.shape:
            raise ValueError("key_states and value_states must have identical shapes")

        batch_size, num_heads, token_count, head_dim = key_states.shape
        if (batch_size, num_heads, head_dim) != (
            self.keys.size(0),
            self.keys.size(1),
            self.keys.size(3),
        ):
            raise ValueError("KV update shape does not match the static cache")

        if cache_position is None:
            positions = self.lengths[:, None] + torch.arange(
                token_count, device=self.keys.device, dtype=torch.long
            )
        else:
            positions = cache_position.to(device=self.keys.device, dtype=torch.long)
            if positions.ndim == 1:
                positions = positions.unsqueeze(0).expand(batch_size, -1)
            if positions.shape != (batch_size, token_count):
                raise ValueError(
                    "cache_position must have shape [T] or [B, T], got "
                    f"{tuple(cache_position.shape)}"
                )
        if update_mask is not None:
            active = update_mask.to(device=self.keys.device, dtype=torch.bool)
            if active.shape != (batch_size,):
                raise ValueError("update_mask must have shape [B]")
            # Inactive rows have no destination. Use a valid scratch index
            # for the gather/scatter that writes their existing values back.
            positions = torch.where(active[:, None], positions, 0)
        compiler = getattr(torch, "compiler", None)
        is_compiling = bool(
            compiler is not None
            and hasattr(compiler, "is_compiling")
            and compiler.is_compiling()
        )
        if not is_compiling and positions.numel():
            invalid = (positions < 0) | (positions >= self.max_cache_len)
            if bool(invalid.any()):
                if bool((positions < 0).any()):
                    raise ValueError("cache_position cannot contain negative positions")
                raise ValueError("cache_position exceeds max_cache_len")

        indices = positions[:, None, :, None].expand_as(key_states)
        if update_mask is not None:
            active_values = active[:, None, None, None]
            old_keys = self.keys.gather(2, indices)
            old_values = self.values.gather(2, indices)
            key_states = torch.where(active_values, key_states, old_keys)
            value_states = torch.where(active_values, value_states, old_values)
        # Validate both scatter sources before mutating either cache buffer.
        for source, buffer in ((key_states, self.keys), (value_states, self.values)):
            if source.dtype != buffer.dtype or source.device != buffer.device:
                raise ValueError("KV update dtype and device must match the static cache")
            if source.layout != torch.strided:
                raise ValueError("KV update requires strided key and value tensors")
        self.keys.scatter_(2, indices, key_states)
        self.values.scatter_(2, indices, value_states)
        if token_count:
            if update_mask is None:
                self.occupied.scatter_(1, positions, True)
            else:
                occupied = active[:, None] | self.occupied.gather(1, positions)
                self.occupied.scatter_(1, positions, occupied)
            if cache_position is None:
                increment = (
                    token_count if update_mask is None else active.long() * token_count
                )
                self.lengths.add_(increment)
            else:
                next_lengths = torch.maximum(self.lengths, positions.amax(dim=1) + 1)
                if update_mask is not None:
                    next_lengths = torch.where(active, next_lengths, self.lengths)
                self.lengths.copy_(next_lengths)
        # Return fixed-shape tensors; the attention path masks unused capacity.
        return self.keys, self.values

    def get_seq_length(self, batch_idx: int | None = None) -> int:
        length = self.length if batch_idx is None else self.lengths[batch_idx]
        return int(length.item())

    def get_seq_lengths(self) -> torch.Tensor:
        return self.lengths.clone()

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = max(0, self.get_seq_length() + max_length)
        self.lengths.clamp_(max=min(max_length, self.max_cache_len))
        self.occupied[:, max_length:] = False

    def truncate_rows(self, lengths: torch.Tensor) -> None:
        """Discard slots beyond each row's accepted prefix."""
        self.lengths.copy_(torch.minimum(self.lengths, lengths))
        slots = torch.arange(self.max_cache_len, device=self.lengths.device)
        self.occupied.logical_and_(slots < self.lengths[:, None])

    def reset(self) -> None:
        self.keys.zero_()
        self.values.zero_()
        self.lengths.zero_()
        self.occupied.zero_()

    def state_dict(self) -> dict:
        return {
            "keys": self.keys.detach().to(device="cpu", copy=True),
            "values": self.values.detach().to(device="cpu", copy=True),
            "lengths": self.lengths.detach().to(device="cpu", copy=True),
            "occupied": self.occupied.to(device="cpu", copy=True),
            "max_cache_len": self.max_cache_len,
        }

    @classmethod
    def from_state_dict(cls, state: dict, *, device=None) -> "StaticKVCache":
        keys = state["keys"]
        if keys.ndim != 4 or keys.size(2) != state["max_cache_len"]:
            raise ValueError("snapshot keys must have shape [batch, heads, max_cache_len, head_dim]")
        if state["values"].shape != keys.shape:
            raise ValueError("snapshot values must match the shape of keys")
        if state["lengths"].shape != (keys.size(0),):
            raise ValueError("snapshot lengths must contain one entry per batch row")
        if "occupied" in state and state["occupied"].shape != (keys.size(0), keys.size(2)):
            raise ValueError("snapshot occupied mask must have shape [batch, max_cache_len]")
        # Restore directly into independent contiguous buffers, including when
        # the snapshot already lives on the requested device.
        target = keys.device if device is None else device
        occupied = state.get("occupied")
        if cls is not StaticKVCache:
            # Subclasses may create views of these buffers in their constructor.
            cache = cls(keys.size(0), keys.size(1), keys.size(2), keys.size(3),
                        device=target, dtype=keys.dtype)
            cache.keys.copy_(keys)
            cache.values.copy_(state["values"])
            cache.lengths.copy_(state["lengths"])
            if occupied is None:
                occupied = torch.arange(cache.max_cache_len, device=target) < cache.lengths[:, None]
            cache.occupied.copy_(occupied)
            return cache

        def restore(tensor, dtype):
            return tensor.to(device=target, dtype=dtype, copy=True,
                             memory_format=torch.contiguous_format)

        cache = cls.__new__(cls)
        cache.max_cache_len = keys.size(2)
        cache.keys = restore(keys, keys.dtype)
        cache.values = restore(state["values"], keys.dtype)
        cache.lengths = restore(state["lengths"], torch.long)
        if occupied is None:
            cache.occupied = torch.arange(cache.max_cache_len, device=target) < cache.lengths[:, None]
        else:
            cache.occupied = restore(occupied, torch.bool)
        return cache

    def to(self, device) -> "StaticKVCache":
        if type(self) is not StaticKVCache:
            return type(self).from_state_dict(
                {"keys": self.keys.detach(), "values": self.values.detach(), "lengths": self.lengths,
                 "occupied": self.occupied, "max_cache_len": self.max_cache_len}, device=device)
        cache = copy(self)
        cache.keys = self.keys.detach().to(device=device, copy=True)
        cache.values = self.values.detach().to(device=device, copy=True)
        cache.lengths = self.lengths.to(device=device, copy=True)
        cache.occupied = self.occupied.to(device=device, copy=True)
        return cache

    def reorder_cache(self, beam_idx: torch.LongTensor) -> "StaticKVCache":
        """Reorder cache sequences according to beam indices."""
        selected = beam_idx.to(self.keys.device)
        if type(self) is not StaticKVCache:
            cache = type(self)(selected.numel(), self.keys.size(1), self.max_cache_len,
                               self.keys.size(3), device=self.keys.device, dtype=self.keys.dtype)
            for name in ("keys", "values", "lengths", "occupied"):
                getattr(cache, name).copy_(getattr(self, name).index_select(0, selected))
            return cache
        # Each selection allocates independent storage, including duplicate
        # parents. Avoid zero-initializing buffers that would be overwritten.
        cache = copy(self)
        cache.keys = self.keys.index_select(0, selected)
        cache.values = self.values.index_select(0, selected)
        cache.lengths = self.lengths.index_select(0, selected)
        cache.occupied = self.occupied.index_select(0, selected)
        return cache

    def batch_select(self, indices: torch.LongTensor) -> "StaticKVCache":
        return self.reorder_cache(indices)


class StaticKVProvider(KVProvider):
    def __init__(
        self,
        cache: StaticKVCache,
        cache_position: torch.Tensor | None = None,
        update_mask: torch.Tensor | None = None,
    ):
        self.cache = cache
        self.cache_position = cache_position
        self.update_mask = update_mask

    def get_kv(
        self,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        kv_latent: torch.Tensor | None = None,
        batch_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del kv_latent
        if batch_idx is not None:
            raise ValueError("StaticKVProvider expects batched updates")
        return self.cache.update(new_k, new_v, self.cache_position, self.update_mask)

    def append(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        batch_idx: int,
        kv_latent: torch.Tensor | None = None,
    ) -> None:
        raise RuntimeError("StaticKVProvider.append is not used")

    def get_current_length(self, batch_idx: int) -> int:
        return self.cache.get_seq_length(batch_idx)

    def get_start_positions(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if self.cache_position is not None:
            positions = self.cache_position.to(device=device, dtype=torch.long)
            if positions.ndim == 1:
                return positions[0].expand(batch_size)
            return positions[:, 0]
        # update() advances lengths in place before attention constructs its
        # causal mask. Every query must retain its pre-update position.
        return self.cache.lengths.to(device=device, copy=True)


class PagedKVProvider(KVProvider):
    def __init__(
        self,
        cache: PagedKVCache,
        use_mla: bool = False,
        k_up_proj: nn.Module | None = None,
        v_up_proj: nn.Module | None = None,
        update_mask: torch.Tensor | None = None,
    ):
        self.cache = cache
        self.use_mla = bool(use_mla)
        self.k_up_proj = k_up_proj
        self.v_up_proj = v_up_proj
        self.update_mask = update_mask

    def get_kv(
        self,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        kv_latent: torch.Tensor | None = None,
        batch_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_mla and (self.k_up_proj is None or self.v_up_proj is None):
            raise RuntimeError("MLA projections are not configured in PagedKVProvider")
        if batch_idx is None:
            self.append_batch(new_k, new_v, kv_latent)
        else:
            self.append(new_k, new_v, batch_idx, kv_latent)
        if self.use_mla:
            return self.cache.upproject_latent_stream(self.k_up_proj, self.v_up_proj)
        return self.cache.gather_kv_batched()

    def append_batch(
        self, k: torch.Tensor, v: torch.Tensor, kv_latent: torch.Tensor | None = None
    ) -> None:
        if self.use_mla and kv_latent is None:
            raise ValueError("MLA paged provider append expects kv_latent.")
        if self.update_mask is None:
            if self.use_mla:
                self.cache.append_latent(kv_latent)
            else:
                self.cache.append(k, v)
            return
        if self.update_mask.shape != (self.cache.B,):
            raise ValueError("cache_update_mask must have shape [B]")
        if self.use_mla:
            if kv_latent.ndim != 3 or kv_latent.size(0) != self.cache.B:
                raise ValueError("Expected batched latent values with shape [B, T, D]")
        elif k.ndim != 4 or k.size(0) != self.cache.B or k.shape != v.shape:
            raise ValueError("Expected matching batched keys and values with shape [B, H, T, D]")
        rows = self.update_mask.bool().nonzero(as_tuple=True)[0].tolist()
        tokens = kv_latent.size(1) if self.use_mla else k.size(2)
        self.cache.check_append_capacity(rows, tokens)
        for b in rows:
            if self.use_mla:
                self.cache.append_step_latent(kv_latent[b], b)
            else:
                self.cache.append_step(k[b], v[b], b)

    def append(
        self, k: torch.Tensor, v: torch.Tensor, batch_idx: int,
        kv_latent: torch.Tensor | None = None,
    ) -> None:
        if not self._is_active(batch_idx):
            return
        if self.use_mla:
            if kv_latent is None:
                raise ValueError("MLA paged provider append expects kv_latent.")
            self.cache.append_step_latent(kv_latent, batch_idx)
        else:
            self.cache.append_step(k, v, batch_idx)

    def _is_active(self, batch_idx: int) -> bool:
        if self.update_mask is None:
            return True
        return bool(self.update_mask[batch_idx].item())

    def get_current_length(self, batch_idx: int) -> int:
        return int(self.cache.logical_seq_len[batch_idx].item())

    def get_start_positions(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        return self.cache.logical_seq_len.to(device=device, dtype=torch.long).clone()
