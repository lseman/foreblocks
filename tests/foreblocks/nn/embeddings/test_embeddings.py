"""Correctness tests for foreblocks.nn.embeddings.

Covers the sinusoidal, learnable, and Informer time embeddings. RoPE
(rotary.py) is already exercised on GPU in tests/foreblocks/ops/test_triton_kernels.py and
via its usage in the attention paths.
"""
import pytest
import torch

from foreblocks.nn.embeddings.informer_time_embedding import (
    InformerTimeEmbedding,
)
from foreblocks.nn.embeddings.learnable_positional_encoding import (
    LearnablePositionalEncoding,
)
from foreblocks.nn.embeddings.positional_encoding import PositionalEncoding


# ------------------------------------------------------------ PositionalEncoding
def test_pe_adds_sinusoid_and_broadcasts():
    pe = PositionalEncoding(d_model=16, dropout=0.0, max_len=32)
    out = pe(torch.zeros(2, 5, 16))  # adding to zeros -> the table itself
    assert out.shape == (2, 5, 16)
    assert torch.allclose(out[0], out[1])  # same across batch
    # col 0 is sin(pos * 1) = sin(pos)
    assert torch.allclose(out[0, :, 0], torch.sin(torch.arange(5.0)), atol=1e-6)


def test_pe_explicit_positions_match_default():
    pe = PositionalEncoding(d_model=16, dropout=0.0, max_len=32)
    x = torch.zeros(2, 5, 16)
    default = pe(x)
    explicit = pe(x, pos=torch.arange(5))
    torch.testing.assert_close(default, explicit, atol=1e-6, rtol=0)


def test_pe_odd_d_model_last_col_zero_and_finite():
    pe = PositionalEncoding(d_model=15, dropout=0.0, max_len=8)
    out = pe(torch.zeros(1, 4, 15))
    assert out.shape == (1, 4, 15)
    assert torch.isfinite(out).all()
    # odd-D branch zeroes the final column
    torch.testing.assert_close(out[..., -1], torch.zeros_like(out[..., -1]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pe_precision_roundtrip_preserves_cached_prefix(dtype):
    encoding = PositionalEncoding(8, dropout=0, max_len=32)
    x = torch.zeros(1, 33, 8)
    reference = encoding(x)
    encoding.to(dtype).float()
    torch.testing.assert_close(encoding(x[:, :32]), reference[:, :32], atol=0, rtol=0)
    torch.testing.assert_close(encoding(x), reference, atol=0, rtol=0)


def test_pe_position_beyond_max_len():
    pe = PositionalEncoding(d_model=8, dropout=0.0, max_len=4)  # table covers 0..3
    out = pe(torch.zeros(1, 1, 8), pos=torch.tensor([[10]]))
    ref = PositionalEncoding._build_table(8, 11).squeeze(0)[10]
    torch.testing.assert_close(out[0, 0], ref, atol=1e-6, rtol=0)


def test_pe_cache_eviction_is_stable():
    pe = PositionalEncoding(d_model=16, dropout=0.0, max_len=8, cache_limit=2)
    first = {D: pe(torch.zeros(1, 4, D)) for D in (10, 12, 14, 16)}
    for D in (10, 12, 14, 16):  # re-query after evictions
        torch.testing.assert_close(pe(torch.zeros(1, 4, D)), first[D], atol=1e-6, rtol=0)


# --------------------------------------------------- LearnablePositionalEncoding
def test_lpe_explicit_positions_match_default():
    lpe = LearnablePositionalEncoding(
        d_model=16, max_len=32, dropout=0.0, use_layer_norm=False
    )
    x = torch.zeros(2, 5, 16)
    default = lpe(x)
    explicit = lpe(x, positions=torch.arange(5).unsqueeze(0).expand(2, -1))
    torch.testing.assert_close(default, explicit, atol=1e-5, rtol=0)


def test_lpe_low_rank_matches_full_form():
    lpe = LearnablePositionalEncoding(
        d_model=16, max_len=32, dropout=0.0, low_rank_dim=4, use_layer_norm=False
    )
    out = lpe(torch.zeros(2, 5, 16))
    out_pos = lpe(torch.zeros(2, 5, 16), positions=torch.arange(5).unsqueeze(0).expand(2, -1))
    assert out.shape == (2, 5, 16)
    torch.testing.assert_close(out, out_pos, atol=1e-5, rtol=0)


# ------------------------------------------------------- InformerTimeEmbedding
def test_ite_output_dim_with_and_without_projection():
    a = InformerTimeEmbedding(64)   # embed_dim*4 == d_model -> no projection
    assert a.projection is None
    assert a(torch.zeros(2, 5, 4)).shape == (2, 5, 64)

    c = InformerTimeEmbedding(512)  # embed_dim*4 != d_model -> projection
    assert c.projection is not None
    assert c(torch.zeros(2, 5, 4)).shape == (2, 5, 512)


def test_ite_clamps_out_of_range_time_features():
    ite = InformerTimeEmbedding(64)
    out = ite(torch.full((1, 3, 4), 999.0))  # OOB indices must be clamped
    assert torch.isfinite(out).all()
    assert out.shape == (1, 3, 64)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))


@pytest.mark.parametrize("low_rank_dim", [None, 3])
def test_learned_positions_accept_shared_ids_and_preserve_shape(low_rank_dim):
    encoder = LearnablePositionalEncoding(8, max_len=4, dropout=0, low_rank_dim=low_rank_dim)
    x = torch.randn(2, 3, 8)
    ids = torch.tensor([3, 0, 2])
    torch.testing.assert_close(encoder(x, ids), encoder(x, ids.expand(2, -1)))
    with pytest.raises(RuntimeError):
        encoder(x[:, :1], ids)


def test_sinusoidal_positions_cannot_expand_input_sequence():
    encoder = PositionalEncoding(8, dropout=0)
    with pytest.raises(RuntimeError):
        encoder(torch.zeros(2, 1, 8), torch.arange(3))


@pytest.mark.parametrize("strategy", ["fixed", "learnable"])
def test_learned_positions_respect_zero_scale(strategy):
    encoder = LearnablePositionalEncoding(
        8, max_len=3, dropout=0, use_layer_norm=False, scale_strategy=strategy, scale_value=0
    )
    x = torch.randn(2, 3, 8)
    torch.testing.assert_close(encoder(x), x)


def test_sparse_absolute_positions_avoid_allocating_intermediate_rows(monkeypatch):
    encoder = PositionalEncoding(7, dropout=0, max_len=4)
    ids = torch.tensor([[1000000, 3, 1000000], [0, 8, 3]])
    def unexpected_table(*args):
        pytest.fail("sparse positions requested a dense table")

    monkeypatch.setattr(encoder, "_ensure_table", unexpected_table)
    actual = encoder(torch.zeros(2, 3, 7), ids)
    torch.testing.assert_close(actual[..., 0], ids.float().sin())
    torch.testing.assert_close(actual[..., 1], ids.float().cos())
    torch.testing.assert_close(actual[..., -1], torch.zeros_like(actual[..., -1]))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_sparse_positions_remain_distinct_beyond_fp32_integer_precision(device):
    encoder = PositionalEncoding(8, dropout=0, max_len=4).to(device)
    ids = torch.tensor([2**24, 2**24 + 1, 2**24 + 1], device=device)
    result = encoder(torch.zeros(1, 3, 8, device=device), ids)
    frequencies = 10000.0 ** (-torch.arange(0, 8, 2, device=device).double() / 8)
    angles = ids.double()[:, None] * frequencies
    expected = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
    torch.testing.assert_close(result[0], expected.float())


@pytest.mark.parametrize("rank", [None, 3])
def test_learnable_offset_matches_position_ids_and_gradients(rank):
    model = LearnablePositionalEncoding(8, max_len=17, low_rank_dim=rank, dropout=0).double()
    x = torch.randn(2, 5, 8, dtype=torch.double, requires_grad=True)
    actual = model(x, positions=12)
    reference = model(x, positions=torch.arange(12, 17))
    torch.testing.assert_close(actual, reference)
    grad = torch.randn_like(actual)
    inputs = (x, *model.parameters())
    for a, b in zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(reference, inputs, grad)):
        torch.testing.assert_close(a, b)
    with pytest.raises(IndexError):
        model(x, positions=13)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_double_sinusoidal_positions_agree_across_lookup_paths(device):
    model = PositionalEncoding(12, max_len=17, dropout=0).to(device).half().double()
    x = torch.zeros(1, 39, 12, dtype=torch.float64, device=device)
    frequencies = 10000.0 ** (-torch.arange(0, 12, 2, device=device).double() / 12)
    for ids, output in [
        (torch.arange(17, device=device), model(x[:, :17])),
        (torch.arange(39, device=device), model(x)),
        (torch.arange(17, 24, device=device), model(x[:, :7], 17)),
        (torch.tensor([4097, 9011], device=device), model(x[:, :2], torch.tensor([4097, 9011]))),
    ]:
        phase = ids[:, None] * frequencies
        expected = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        torch.testing.assert_close(output[0], expected, atol=2e-12, rtol=1e-12)


@pytest.mark.parametrize("storage_dtype", [torch.float16, torch.bfloat16])
def test_position_encoding_precision_is_independent_of_cache_capacity(storage_dtype):
    small, large = [
        PositionalEncoding(17, dropout=0, max_len=n).to(storage_dtype)
        for n in (4, 64)
    ]
    x = torch.zeros(2, 23, 17)
    ids = torch.tensor([[21, 42], [7, 33]])
    torch.testing.assert_close(small(x[:, :2], ids), large(x[:, :2], ids), atol=0, rtol=0)
    torch.testing.assert_close(small(x), large(x), atol=0, rtol=0)
    assert small._pe_cache[17].dtype == storage_dtype


@pytest.mark.parametrize("offset", [0, 71, 2**24 - 2, 2**24 + 3])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_uncached_integer_offsets_match_explicit_ids(offset, device):
    model = PositionalEncoding(13, dropout=0, max_len=2).to(device)
    x = torch.zeros(2, 7, 13, device=device)
    ids = torch.arange(offset, offset + 7, device=device)
    torch.testing.assert_close(model(x, offset), model(x, ids), atol=0, rtol=0)


def test_alibi_helper_decode_offsets_preserve_double_precision_and_cache_dtype():
    from foreblocks.nn.embeddings.rope_alibi_helpers import apply_alibi_bias, create_alibi_bias

    bias = create_alibi_bias(3)
    bias(2, 4)
    bias.half()
    assert bias(2, 4).dtype == bias(2, 4, query_offset=0).dtype == torch.float32
    bias.double()
    scores = torch.zeros(2, 3, 2, 4, dtype=torch.float64)
    offset = 2**24 + 1
    expected = -bias.slopes * (offset + torch.arange(2)[:, None] - torch.arange(4)).abs()
    for start in (offset, torch.tensor(offset), torch.tensor([offset, offset])):
        torch.testing.assert_close(apply_alibi_bias(scores, bias, query_offset=start),
                                   expected.expand_as(scores), atol=0, rtol=0)


def test_long_alibi_bias_preserves_short_cache_and_matches_distance():
    from foreblocks.nn.embeddings.alibi_bias import ALiBiPositionalBias

    module = ALiBiPositionalBias(4)
    small = module(12, 16)
    with torch.inference_mode():
        long = module(513, 1024)
    assert module.bias_buffer is small
    assert module(4, 8).data_ptr() == small.data_ptr()
    keys = torch.arange(1024)
    torch.testing.assert_close(long[:, :, -1:], -module.slopes * (512 - keys).abs())


def test_alibi_bias_tracks_slope_changes_and_independent_backward_passes():
    from foreblocks.nn.embeddings.alibi_bias import ALiBiPositionalBias

    model = ALiBiPositionalBias(2)
    old = model(3, 4).clone()
    model.slopes.mul_(2)
    torch.testing.assert_close(model(3, 4), 2 * old)
    model.slopes = model.slopes.clone().mul_(3)
    torch.testing.assert_close(model(3, 4), 6 * old)
    model.slopes.requires_grad_()
    with torch.inference_mode():
        assert not model(3, 4).requires_grad
    distance = (torch.arange(3)[:, None] - torch.arange(4)).abs().sum()
    for _ in range(2):
        gradient, = torch.autograd.grad(model(3, 4).sum(), model.slopes)
        torch.testing.assert_close(gradient, torch.full_like(model.slopes, -distance))


@pytest.mark.parametrize("rank", [None, 3])
def test_learnable_positions_shared_across_time_match_dense_gradients(rank):
    model = LearnablePositionalEncoding(8, max_len=17, dropout=0, low_rank_dim=rank).double()
    x = torch.randn(3, 19, 8, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([[16], [2], [16]])
    actual = model(x, ids)
    expected = model(x, ids.expand(3, 19).contiguous())
    grad = torch.randn_like(actual)
    inputs = (x, *model.parameters())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fixed_positions_shared_across_time_match_expanded_schedule(device):
    model = PositionalEncoding(17, dropout=0, max_len=8).to(device)
    ids = torch.tensor([[2], [99], [2**24 + 1]], device=device)
    x = torch.randn(3, 19, 17, device=device, requires_grad=True)
    actual = model(x, ids)
    expected = model(x, ids.expand(3, 19).contiguous())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, x, grad)[0], grad)
