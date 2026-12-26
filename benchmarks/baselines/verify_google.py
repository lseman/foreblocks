"""Compare TiDE and TSMixer with a trusted google-research checkout using Keras 2."""

import torch

from foreblocks.models.baselines import ForecastConfig, TiDE, TSMixer

# Initialize PyTorch's optional Triton runtime before TensorFlow loads LLVM.
try:
    import triton  # noqa: F401
except ImportError:
    pass

import tensorflow as tf
from tide.models import TideModel
from tsmixer.tsmixer_basic.models.tsmixer import build_model


def dense(target, source):
    target.set_weights([source.weight.detach().numpy().T, source.bias.detach().numpy()])


def residual(target, source):
    dense(target.lin_a, source.main[0])
    dense(target.lin_b, source.main[2])
    dense(target.lin_res, source.skip)


def compare(local, x, forward):
    probe = torch.randn_like(local)
    v = tf.constant(x.detach().numpy())
    with tf.GradientTape() as tape:
        tape.watch(v)
        y = forward(v)
        loss = tf.reduce_sum(y * probe.numpy())
    local.backward(probe)
    torch.testing.assert_close(local, torch.from_numpy(y.numpy()), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        x.grad, torch.from_numpy(tape.gradient(loss, v).numpy()), rtol=1e-5, atol=1e-5
    )


def tide(h, normalize):
    model = TiDE(
        ForecastConfig(96, h, 3, d_model=16, d_ff=32, dropout=0.0, use_norm=normalize)
    )
    ref = TideModel(
        dict(
            hidden_dims=[16] * 3,
            time_encoder_dims=[64, 4],
            decoder_output_dim=4,
            final_decoder_hidden=32,
        ),
        h,
        [],
        3,
        transform=normalize,
    )
    past, future = torch.randn(1, 96, 4), torch.randn(1, h, 4)
    x = torch.randn(1, 96, 3, requires_grad=True)

    def forward(v):
        y = ref(
            (
                (tf.transpose(v[0]), past[0].T.numpy(), tf.zeros((0, 96))),
                (future[0].T.numpy(), tf.zeros((0, h))),
                tf.range(3),
            )
        )
        return tf.transpose(y)[None]

    forward(tf.constant(x.detach().numpy()))
    for stack, modules in ((ref.encoder, model.encoder), (ref.decoder, model.decoder)):
        for target, source in zip(stack.layers, modules, strict=True):
            residual(target, source)
    residual(ref.time_encoder.layers[0], model.time_encoder)
    residual(ref.final_decoder, model.temporal_decoder)
    dense(ref.linear, model.linear)
    ref.ts_embs.set_weights([model.series.weight.detach().numpy()])
    compare(model(x, past_features=past, future_features=future), x, forward)
    print("TiDE", h, normalize, "matched")


def mixer(h):
    model = TSMixer(96, h, 3, hidden=16, dropout=0.0)
    ref = build_model((96, 3), h, "L", "relu", 2, 0.0, 16, None)
    targets = [
        layer for layer in ref.layers if isinstance(layer, tf.keras.layers.Dense)
    ]
    sources = [layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)]
    for target, source in zip(targets, sources, strict=True):
        dense(target, source)
    x = torch.randn(2, 96, 3, requires_grad=True)
    compare(model(x), x, ref)
    print("TSMixer", h, "matched")


if __name__ == "__main__":
    torch.manual_seed(13)
    for horizon in (24, 96):
        mixer(horizon)
        for use_norm in (False, True):
            tide(horizon, use_norm)
