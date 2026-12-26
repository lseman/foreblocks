"""Compare ordinary and looped Transformer depth and run a training step."""

import torch

from foreblocks.nn import transformer as tf


def main():
    torch.manual_seed(7)
    settings = dict(
        input_size=3, d_model=64, n_heads=4, ff_dim=128,
        patching="none", dropout=0.0,
    )
    looped = tf.TransformerEncoder(num_layers=2, loop_steps=4, **settings)
    ordinary = tf.TransformerEncoder(num_layers=8, **settings)
    for name, model in (("looped", looped), ("ordinary", ordinary)):
        params = sum(p.numel() for p in model.parameters())
        print(f"{name}: depth={model.config.effective_depth}, parameters={params:,}")

    # Tiny direct-forecasting example: predict the next three values.
    head = torch.nn.Linear(settings["d_model"], 3)
    optimizer = torch.optim.AdamW(
        list(looped.parameters()) + list(head.parameters()), lr=1e-3
    )
    history = torch.randn(8, 32, 3)
    target = history[:, -1] * 0.9
    encoded = looped(history, output_hidden_states=True)
    forecast = head(encoded.last_hidden_state[:, -1])
    loss = (forecast - target).square().mean() + encoded.aux_loss
    loss.backward()
    optimizer.step()
    print(f"loss={loss.item():.4f}, hidden-state entries={len(encoded.hidden_states)}")


if __name__ == "__main__":
    main()
