import torch


def test_time_attention_rotary_preserves_long_bfloat_positions():
    from foreblocks.nn.heads.blocks.time_attention_head import _RoPE1D

    x = torch.ones(1, 2, 4099, 8, dtype=torch.bfloat16)
    x[..., 1::2] = 0
    actual = _RoPE1D(8).bfloat16()(x)
    expected = _RoPE1D(8)(x.float()).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
