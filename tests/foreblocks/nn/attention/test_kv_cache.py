"""Correctness tests for the paged KV cache package.

The central property: the block-paged store + streaming (online-softmax) decode
must agree with a plain dense attention reference for the same Q/K/V. These tests
exercise PagedKVCache (write/gather, block boundaries, growth, reset, MLA latent),
the KV providers, and paged_stream_decode_standard.
"""
import pytest
import torch

from foreblocks.nn.attention.cache import (
    DenseKVProvider,
    PagedKVCache,
    PagedKVProvider,
    paged_stream_decode_standard,
)

CPU = torch.device("cpu")
torch.manual_seed(0)


def _cache(B=2, Hkv=2, D=8, block_size=4, max_blocks=64, latent_dim=None):
    return PagedKVCache(
        batch_size=B,
        n_kv_heads=Hkv,
        head_dim=D,
        latent_dim=latent_dim,
        block_size=block_size,
        max_blocks=max_blocks,
        device=CPU,
        dtype=torch.float32,
    )


def _dense_attention(q, k, v, scale, is_causal, q_start_pos):
    """Reference dense attention. q:[B,Hq,Tq,D], k/v:[B,Hq,Tk,D] (already repeated)."""
    B, Hq, Tq, D = q.shape
    Tk = k.shape[2]
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B,Hq,Tq,Tk]
    if is_causal:
        q_pos = q_start_pos.view(B, 1, 1) + torch.arange(Tq).view(1, Tq, 1)
        k_pos = torch.arange(Tk).view(1, 1, Tk)
        mask = k_pos > q_pos  # [B,Tq,Tk]
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


# --------------------------------------------------------------- PagedKVCache I/O
def test_gather_roundtrip_within_block():
    c = _cache(B=1, block_size=4)
    k = torch.randn(1, 2, 3, 8)
    v = torch.randn(1, 2, 3, 8)
    c.append(k, v)
    gk, gv = c.gather_kv_batched()
    assert gk.shape == (1, 2, 3, 8)
    torch.testing.assert_close(gk, k)
    torch.testing.assert_close(gv, v)


def test_gather_exactly_full_block():
    # Boundary: seq length is an exact multiple of block_size. The last block is
    # full but write offset wraps to a fresh block at offset 0.
    c = _cache(B=1, block_size=4)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    c.append(k, v)
    assert c.get_seq_len(0) == 4
    gk, gv = c.gather_kv_batched()
    torch.testing.assert_close(gk, k)
    torch.testing.assert_close(gv, v)


def test_gather_spans_multiple_blocks_incremental():
    c = _cache(B=1, block_size=4)
    parts_k, parts_v = [], []
    for t in (3, 5, 4, 1):  # crosses several block boundaries
        k = torch.randn(1, 2, t, 8)
        v = torch.randn(1, 2, t, 8)
        c.append(k, v)
        parts_k.append(k)
        parts_v.append(v)
    gk, gv = c.gather_kv_batched()
    torch.testing.assert_close(gk, torch.cat(parts_k, dim=2))
    torch.testing.assert_close(gv, torch.cat(parts_v, dim=2))
    assert c.get_seq_len(0) == 13


def test_gather_for_seq_matches_batched():
    c = _cache(B=2, block_size=4)
    k = torch.randn(2, 2, 7, 8)
    v = torch.randn(2, 2, 7, 8)
    c.append(k, v)
    gk, _ = c.gather_kv_batched()
    s0k, _ = c.gather_kv_for_seq(0)
    torch.testing.assert_close(s0k, gk[0])


def test_positions_are_tracked():
    c = _cache(B=1, block_size=4)
    c.append(torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8))
    c.append(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    pos = c.gather_positions_for_seq(0)
    torch.testing.assert_close(pos, torch.arange(7))


def test_reset_seq_reclaims_blocks():
    c = _cache(B=2, block_size=4, max_blocks=8)
    used0 = c.num_used_blocks()
    c.append(torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8))
    assert c.num_used_blocks() > used0
    c.reset_all()
    assert c.num_used_blocks() == 0
    assert c.get_seq_len(0) == 0
    assert c.get_logical_seq_len(0) == 0


def test_out_of_blocks_raises():
    c = _cache(B=1, block_size=4, max_blocks=1)
    with pytest.raises(RuntimeError):
        c.append(torch.randn(1, 2, 100, 8), torch.randn(1, 2, 100, 8))


def test_crop_rewrites_paged_prefix_and_reclaims_blocks():
    c = _cache(B=1, block_size=4)
    k = torch.randn(1, 2, 10, 8)
    v = torch.randn_like(k)
    c.append(k, v)
    c.crop(5)
    gathered_k, gathered_v = c.gather_kv_batched()
    torch.testing.assert_close(gathered_k, k[:, :, :5])
    torch.testing.assert_close(gathered_v, v[:, :, :5])
    assert c.get_seq_length() == 5


def test_sliding_window_preserves_absolute_positions():
    c = _cache(B=1, block_size=4)
    k = torch.randn(1, 2, 9, 8)
    c.append(k, k)
    c.evict_to_window(3)
    gathered, _ = c.gather_kv_batched()
    torch.testing.assert_close(gathered, k[:, :, -3:])
    assert c.gather_positions_for_seq(0).tolist() == [6, 7, 8]
    assert c.get_seq_length() == 9


def test_paged_cache_snapshot_and_batch_select_roundtrip():
    c = _cache(B=2, block_size=4)
    k = torch.randn(2, 2, 5, 8)
    c.append(k, k)
    restored = PagedKVCache.from_state_dict(c.state_dict(), device=CPU)
    torch.testing.assert_close(restored.gather_kv_batched()[0], k)
    duplicated = restored.batch_select(torch.tensor([1, 1, 0]))
    assert duplicated.B == 3
    torch.testing.assert_close(duplicated.gather_kv_batched()[0], k[[1, 1, 0]])


def test_paged_provider_selectively_updates_batch_rows():
    c = _cache(B=2, block_size=4)
    provider = PagedKVProvider(c, update_mask=torch.tensor([True, False]))
    k = torch.randn(2, 2, 1, 8)
    provider.get_kv(k, k)
    assert c.get_seq_lengths().tolist() == [1, 0]


# ----------------------------------------------- paged decode vs dense reference
@pytest.mark.parametrize("Tk", [1, 4, 5, 9, 16])
@pytest.mark.parametrize("Tq", [1, 3])
def test_paged_decode_matches_dense(Tk, Tq):
    B, Hkv, D, bs = 2, 2, 8, 4
    n_rep = 2
    Hq = Hkv * n_rep
    scale = D ** -0.5

    c = _cache(B=B, Hkv=Hkv, D=D, block_size=bs, max_blocks=64)
    k = torch.randn(B, Hkv, Tk, D)
    v = torch.randn(B, Hkv, Tk, D)
    c.append(k, v)

    q = torch.randn(B, Hq, Tq, D)
    # Queries are the last Tq cached positions.
    q_start = (c.logical_seq_len - Tq).clamp_min(0)

    out = paged_stream_decode_standard(
        q, c, kv_repeat=n_rep, scale=scale,
        dropout_p=0.0, training=False, is_causal=True,
        q_start_pos=q_start,
    )

    k_rep = k.repeat_interleave(n_rep, dim=1)
    v_rep = v.repeat_interleave(n_rep, dim=1)
    ref = _dense_attention(q, k_rep, v_rep, scale, is_causal=True, q_start_pos=q_start)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_paged_decode_prefill_then_decode_step():
    # Prefill T tokens, then decode 1 new token whose query must attend to all
    # T+1 keys. Exercises causal masking via stored positions across a real
    # two-call decode sequence (the actual serving pattern).
    B, Hkv, D, bs = 1, 2, 8, 4
    scale = D ** -0.5
    c = _cache(B=B, Hkv=Hkv, D=D, block_size=bs, max_blocks=64)

    k_pre, v_pre = torch.randn(B, Hkv, 6, D), torch.randn(B, Hkv, 6, D)
    c.append(k_pre, v_pre)
    k_new, v_new = torch.randn(B, Hkv, 1, D), torch.randn(B, Hkv, 1, D)
    c.append(k_new, v_new)

    q = torch.randn(B, Hkv, 1, D)  # decode the single new position (index 6)
    q_start = torch.tensor([6])
    out = paged_stream_decode_standard(
        q, c, kv_repeat=1, scale=scale, dropout_p=0.0,
        training=False, is_causal=True, q_start_pos=q_start,
    )
    k_all = torch.cat([k_pre, k_new], dim=2)
    v_all = torch.cat([v_pre, v_new], dim=2)
    ref = _dense_attention(q, k_all, v_all, scale, is_causal=True, q_start_pos=q_start)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_paged_decode_noncausal_matches_dense():
    B, Hkv, D, bs = 1, 2, 8, 4
    c = _cache(B=B, Hkv=Hkv, D=D, block_size=bs)
    k = torch.randn(B, Hkv, 10, D)
    v = torch.randn(B, Hkv, 10, D)
    c.append(k, v)
    q = torch.randn(B, Hkv, 2, D)
    scale = D ** -0.5
    out = paged_stream_decode_standard(
        q, c, kv_repeat=1, scale=scale, dropout_p=0.0,
        training=False, is_causal=False, q_start_pos=None,
    )
    ref = _dense_attention(q, k, v, scale, is_causal=False, q_start_pos=torch.zeros(B))
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# ----------------------------------------------------------------- providers
def test_dense_provider_growing_concat():
    p = DenseKVProvider(layer_state={}, cross_attention=False)
    k1, v1 = torch.randn(1, 2, 3, 8), torch.randn(1, 2, 3, 8)
    k2, v2 = torch.randn(1, 2, 2, 8), torch.randn(1, 2, 2, 8)
    fk, _ = p.get_kv(k1, v1)
    assert fk.shape[2] == 3 and p.get_current_length(0) == 3
    fk, _ = p.get_kv(k2, v2)
    assert fk.shape[2] == 5 and p.get_current_length(0) == 5
    torch.testing.assert_close(fk, torch.cat([k1, k2], dim=2))


def test_dense_provider_cross_attention_passthrough():
    p = DenseKVProvider(layer_state={}, cross_attention=True)
    k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
    fk, fv = p.get_kv(k, v)
    torch.testing.assert_close(fk, k)
    assert p.get_current_length(0) == 0


def test_paged_provider_matches_dense_provider():
    c = _cache(B=1, Hkv=2, D=8, block_size=4)
    pp = PagedKVProvider(c)
    dp = DenseKVProvider(layer_state={}, cross_attention=False)
    for t in (3, 4, 2):
        k, v = torch.randn(1, 2, t, 8), torch.randn(1, 2, t, 8)
        pk, _ = pp.get_kv(k.clone(), v.clone())
        dk, _ = dp.get_kv(k.clone(), v.clone())
        torch.testing.assert_close(pk, dk)
        assert pp.get_current_length(0) == dp.get_current_length(0)


# ------------------------------------------------------------------- MLA latent
def test_latent_mode_roundtrip():
    L = 6
    c = _cache(B=2, Hkv=2, D=8, block_size=4, latent_dim=L)
    assert c.use_latent_cache
    lat = torch.randn(2, 5, L)
    c.append_latent(lat)
    out = c.gather_latent_batched()
    assert out.shape == (2, 5, L)
    torch.testing.assert_close(out, lat)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


@pytest.mark.parametrize("latent", [False, True])
def test_page_pool_exhaustion_is_atomic_and_retryable(latent):
    c = _cache(
        B=3, Hkv=1, D=2, block_size=4, max_blocks=3, latent_dim=2 if latent else None
    )
    x = torch.randn(3, 3, 2)

    def append(values):
        if latent:
            c.append_latent(values)
        else:
            c.append(values.unsqueeze(1), (-values).unsqueeze(1))

    def read():
        return (
            c.gather_latent_batched() if latent else c.gather_kv_batched()[0].squeeze(1)
        )

    append(x)
    tables = [row.copy() for row in c.block_table]
    with pytest.raises(RuntimeError, match="out of blocks"):
        append(x[:, :2])
    torch.testing.assert_close(read(), x)
    assert c.block_table == tables
    assert c.get_seq_lengths().tolist() == [3] * 3
    append(x[:, :1])
    torch.testing.assert_close(read(), torch.cat([x, x[:, :1]], 1))
    with pytest.raises(RuntimeError, match="out of blocks"):
        if latent:
            c.rewrite_seq_latent(1, torch.zeros(5, 2), torch.arange(5))
        else:
            c.rewrite_seq_dense(
                1, torch.zeros(1, 5, 2), torch.zeros(1, 5, 2), torch.arange(5)
            )
    assert c.block_table == tables
    torch.testing.assert_close(read(), torch.cat([x, x[:, :1]], 1))
    pool = c.storage_latent if latent else c.storage_k
    assert pool.untyped_storage().nbytes() * c.B == pool.numel() * pool.element_size()
    c.reset_seq(0)
    if latent:
        c.append_step_latent(x[0, :0], 0)
    else:
        c.append_step(x[0, :0].unsqueeze(0), x[0, :0].unsqueeze(0), 0)
    assert c.num_used_blocks() == 2
    assert c.gather_positions_for_seq(1).tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("latent", [False, True])
def test_half_precision_duplicate_beams_preserve_storage_and_independence(latent):
    c = PagedKVCache(
        2, 1, 4, 4 if latent else None, block_size=4, max_blocks=7, dtype=torch.float16
    )
    x = torch.randn(2, 5, 4).half()
    if latent:
        c.append_latent(x)
    else:
        c.append(x.unsqueeze(1), -x.unsqueeze(1))
    reordered = c.reorder_cache(torch.tensor([1, 1, 0]))
    assert reordered.dtype == c.dtype
    if latent:
        reordered.append_step_latent(x[0, :2], 0)
        actual = reordered.gather_latent_for_seq(1)
    else:
        reordered.append_step(x[0, :2].unsqueeze(0), x[0, :2].unsqueeze(0), 0)
        actual = reordered.gather_kv_for_seq(1)[0].squeeze(0)
    torch.testing.assert_close(actual, x[1])


def test_static_cache_full_inactive_row_and_snapshot_isolation():
    from foreblocks.nn.attention.cache.base import cache_state_dict, load_cache_state_dict
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    cache = StaticKVCache(2, 1, 3, 2, device="cpu", dtype=torch.float32)
    prefix = torch.randn(2, 1, 2, 2)
    cache.update(prefix, prefix)
    metadata = torch.tensor([1, 2])
    snapshot = cache_state_dict({"kv": cache, "metadata": metadata})
    token = torch.randn(2, 1, 1, 2)
    cache.update(token, token, update_mask=torch.tensor([True, False]))
    cache.update(-token, -token, update_mask=torch.tensor([False, True]))
    assert cache.lengths.tolist() == [3, 3]
    torch.testing.assert_close(cache.keys[:, :, :2], prefix)
    torch.testing.assert_close(cache.keys[0, :, 2:], token[0])
    torch.testing.assert_close(cache.keys[1, :, 2:], -token[1])
    metadata.zero_()
    restored = load_cache_state_dict(snapshot, device="cpu")
    assert restored["kv"].lengths.tolist() == [2, 2]
    assert restored["metadata"].tolist() == [1, 2]
    restored["metadata"].zero_()
    assert snapshot["metadata"].tolist() == [1, 2]


@pytest.mark.parametrize("prefill", [0, 3])
@pytest.mark.parametrize("latent", [False, True])
def test_indexed_dense_cache_isolates_rows(prefill, latent):
    project = torch.nn.Linear(5, 8, bias=False)
    provider = DenseKVProvider(
        {}, False, use_mla=latent, k_up_proj=project, v_up_proj=project
    )
    keys = torch.randn(2, 2, prefill + 2, 4)
    z = torch.randn(2, prefill + 2, 5)
    if prefill:
        provider.get_kv(keys[:, :, :prefill], keys[:, :, :prefill], z[:, :prefill])
    for row, added in ((0, 2), (1, 1)):
        chunk = keys[row, :, prefill : prefill + added]
        k, v = provider.get_kv(
            chunk, chunk, z[row, prefill : prefill + added], batch_idx=row
        )
        length = prefill + added
        expected = (
            project(z[row, :length]).view(length, 2, 4).transpose(0, 1)
            if latent
            else keys[row, :, :length]
        )
        torch.testing.assert_close(k, expected)
        torch.testing.assert_close(v, expected)
    assert provider.get_start_positions(2, CPU).tolist() == [prefill + 2, prefill + 1]


@pytest.mark.parametrize("latent", [False, True])
def test_rewrite_validates_logical_length_before_replacing_history(latent):
    cache = _cache(B=1, Hkv=1, D=2, block_size=2, max_blocks=3,
                   latent_dim=2 if latent else None)
    values = torch.randn(3, 2)

    def rewrite(tokens, positions, length=None):
        if latent:
            cache.rewrite_seq_latent(0, tokens, positions, logical_seq_len=length)
        else:
            kv = tokens.unsqueeze(0)
            cache.rewrite_seq_dense(0, kv, kv, positions, logical_seq_len=length)

    rewrite(values, torch.arange(3), 9)
    for invalid in (-1, 2**63):
        with pytest.raises(ValueError, match="logical_seq_len"):
            rewrite(values[:1], torch.tensor([2]), invalid)
        torch.testing.assert_close(cache.gather_positions_for_seq(0), torch.arange(3))
        assert cache.get_logical_seq_len(0) == 9
    rewrite(values[-1:], torch.tensor([2]))
    assert cache.get_seq_len(0) == 1
    assert cache.get_logical_seq_len(0) == 9


@pytest.mark.parametrize("latent", [False, True])
def test_crop_compacted_prefix_reuses_pages_and_resumes_in_gap(latent):
    cache = _cache(B=1, Hkv=1, D=2, block_size=2, max_blocks=3,
                   latent_dim=2 if latent else None)
    positions = torch.tensor([0, 2, 5, 7, 9])
    values = torch.arange(10.).reshape(5, 2)
    if latent:
        cache.rewrite_seq_latent(0, values, positions, logical_seq_len=10)
    else:
        cache.rewrite_seq_dense(0, values[None], -values[None], positions, logical_seq_len=10)
    original_pages = cache.block_table[0].copy()
    cache.crop(6)
    assert cache.block_table[0] == original_pages[:2]
    assert cache.get_logical_seq_len(0) == 6
    if latent:
        cache.append_step_latent(values[-1], 0)
        actual = cache.gather_latent_for_seq(0)
    else:
        cache.append_step(values[-1:], -values[-1:], 0)
        actual = cache.gather_kv_for_seq(0)[0][0]
    torch.testing.assert_close(actual, torch.cat((values[:3], values[-1:])))
    torch.testing.assert_close(cache.gather_positions_for_seq(0), torch.tensor([0, 2, 5, 6]))


@pytest.mark.parametrize("latent", [False, True])
@pytest.mark.parametrize("window", [0, 3, 4, 12])
def test_window_eviction_preserves_suffix_and_logical_append(latent, window):
    c = _cache(B=1, Hkv=1, D=2, block_size=2, max_blocks=7,
               latent_dim=2 if latent else None)
    x = torch.randn(11, 2)
    def append(values):
        if latent:
            c.append_step_latent(values, 0)
        else:
            c.append_step(values[None], -values[None], 0)
    append(x[:9])
    pages = c.block_table[0].copy()
    c.device_block_table()
    c.evict_to_window(window)
    start = max(0, 9 - window)
    if start % 2 == 0:
        assert c.block_table[0] == pages[start // 2:]
    append(x[9:])
    actual = c.gather_latent_for_seq(0) if latent else c.gather_kv_for_seq(0)[0][0]
    torch.testing.assert_close(actual, x[start:])
    torch.testing.assert_close(c.gather_positions_for_seq(0), torch.arange(start, 11))


@pytest.mark.parametrize("row_count", [1, 3])
def test_paged_restore_rejects_missing_or_extra_rows(row_count):
    cache = _cache(B=2, Hkv=1, D=2)
    snapshot = cache.state_dict()
    snapshot["sequences"] = snapshot["sequences"][:1] * row_count
    with pytest.raises(ValueError, match="one sequence per batch row"):
        PagedKVCache.from_state_dict(snapshot)


@pytest.mark.parametrize("field", ["keys", "values", "lengths", "occupied"])
def test_static_restore_rejects_broadcastable_snapshot_fields(field):
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    cache = StaticKVCache(2, 2, 4, 3, device="cpu", dtype=torch.float32)
    snapshot = cache.state_dict()
    if field == "keys":
        snapshot[field] = snapshot[field][:, :, :1]
    else:
        snapshot[field] = snapshot[field][:1]
    with pytest.raises(ValueError, match=field):
        StaticKVCache.from_state_dict(snapshot)


def test_static_cache_subclass_views_follow_new_storage():
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    class CacheWithView(StaticKVCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.first_slot = self.keys[:, :, 0]

    original = CacheWithView(2, 1, 4, 2, device="cpu", dtype=torch.float32)
    original.keys[1].fill_(2)
    for cache in (CacheWithView.from_state_dict(original.state_dict()), original.to("cpu"),
                  original.reorder_cache(torch.tensor([1, 0, 1]))):
        assert cache.first_slot.data_ptr() == cache.keys.data_ptr()
        assert cache.keys.data_ptr() != original.keys.data_ptr()
        assert cache.first_slot.size(0) == cache.keys.size(0)


def test_static_cache_rejected_value_dtype_leaves_existing_slot_intact():
    from foreblocks.nn.attention.cache.kv import StaticKVCache

    cache = StaticKVCache(1, 1, 3, 2, device="cpu", dtype=torch.float32)
    data = torch.ones(1, 1, 1, 2)
    cache.update(data, -data)
    before = cache.state_dict()
    position = torch.tensor([0])
    with pytest.raises(ValueError, match="dtype"):
        cache.update(3 * data, data.double(), cache_position=position)
    torch.testing.assert_close(cache.state_dict(), before)
    cache.update(3 * data, 2 * data, cache_position=position)
    torch.testing.assert_close(cache.keys[:, :, :1], 3 * data)
    torch.testing.assert_close(cache.values[:, :, :1], 2 * data)


@pytest.mark.parametrize("latent", [True, False])
def test_failed_paged_replacement_preserves_data_and_pages(latent):
    cache = _cache(B=1, Hkv=1, D=2, block_size=2, max_blocks=3,
                   latent_dim=2 if latent else None)
    original = torch.randn(3, 2)
    positions = torch.arange(3)
    def replace(pos):
        if latent:
            cache.rewrite_seq_latent(0, original, pos, 3)
        else:
            cache.rewrite_seq_dense(0, original[None], -original[None], pos, logical_seq_len=3)

    replace(positions)
    before = cache.state_dict()
    pages = cache.block_table[0].copy()
    with pytest.raises(ValueError, match="strided"):
        replace(positions.to_sparse())
    with pytest.raises(NotImplementedError):
        replace(positions.to("meta"))
    assert cache.block_table[0] == pages
    torch.testing.assert_close(cache.state_dict()["sequences"], before["sequences"])
    replace(positions)
    assert cache.num_used_blocks() == 2


@pytest.mark.parametrize("length", [1, 5])
def test_dense_paged_append_clears_beta_on_reused_pages(length):
    cache = _cache(B=1, Hkv=2, D=2, block_size=2, max_blocks=3)
    values = torch.randn(2, length, 2)
    cache.rewrite_seq_dense(0, values, -values, torch.arange(length),
                            torch.ones(2, length), logical_seq_len=length)
    cache.reset_seq(0)
    cache.append_step(values, -values, 0)
    torch.testing.assert_close(cache.gather_beta_for_seq(0), torch.zeros(2, length))
