"""Measure synchronized full-model updates in the production bilevel training loop."""

import argparse
import json
import statistics
import time
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from darts.architecture.darts.finalization import select_architecture
from darts.architecture.darts.time_series_darts import TimeSeriesDARTS
from darts.config import DARTSEngineConfig, DARTSTrainConfig, DARTSVariant
from darts.training import training_loop as loop
from darts.training.optimizers import AlphaTracker
from darts.utils.training_helpers import get_loss_function


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--tracking-interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=("r_darts", "pc_darts"), default="r_darts")
    parser.add_argument("--progressive", action="store_true")
    args = parser.parse_args()
    if args.epochs < 3:
        parser.error("use at least three epochs for warmup and measurement")
    torch.manual_seed(args.seed)
    model = TimeSeriesDARTS(
        input_dim=3,
        hidden_dim=64,
        latent_dim=64,
        seq_length=96,
        forecast_horizon=8,
        num_cells=2,
        arch_mode="encoder_only",
        transformer_ffn_variant="swiglu",
    )

    def loader():
        x = torch.randn(64, 96, 3)
        y = x[:, -8:].roll(1, dims=-1)
        return DataLoader(TensorDataset(x, y), batch_size=8)

    config = DARTSTrainConfig(
        epochs=args.epochs,
        warmup_epochs=0,
        verbose=False,
        max_train_batches=1,
        max_val_batches=1,
        use_amp=False,
        architecture_update_freq=1,
        progressive_shrinking=args.progressive,
    )
    config.importance_tracking_interval = args.tracking_interval
    config.engine = DARTSEngineConfig(variant=DARTSVariant(args.variant))
    samples = {"weight": [], "architecture": []}
    starts = {}

    def start(name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        starts[name] = time.perf_counter(), torch.cuda.memory_allocated()

    def finish(name):
        torch.cuda.synchronize()
        timestamp, allocated = starts.pop(name)
        samples[name].append(
            (
                (time.perf_counter() - timestamp) * 1000,
                (torch.cuda.max_memory_allocated() - allocated) / 2**20,
            )
        )

    weight_epoch = loop._run_model_training_epoch
    next_batch = loop.BilevelOptimizer.next_arch_batch
    arch_step = loop.BilevelOptimizer.step_architecture

    def weight(**kwargs):
        start("weight")
        result = weight_epoch(**kwargs)
        finish("weight")
        return result

    def batch(self):
        start("architecture")
        return next_batch(self)

    def architecture(self, *args, **kwargs):
        result = arch_step(self, *args, **kwargs)
        finish("architecture")
        return result

    train_loader, val_loader = loader(), loader()
    with (
        patch.object(loop, "_run_model_training_epoch", weight),
        patch.object(loop.BilevelOptimizer, "next_arch_batch", batch),
        patch.object(loop.BilevelOptimizer, "step_architecture", architecture),
    ):
        result = loop.train_darts_model(
            model,
            train_loader,
            val_loader,
            device="cuda",
            config=config,
            alpha_tracker=AlphaTracker(),
            compute_metrics=False,
        )
    restored_loss = loop._run_validation_epoch(
        model=model,
        val_loader=val_loader,
        loss_fn=get_loss_function(config.loss_type),
        device="cuda",
        use_amp=config.use_amp,
        verbose=False,
        max_batches=config.max_val_batches,
    )
    summary = {}
    for name, rows in samples.items():
        latency, memory = zip(*rows[1:])  # exclude first update of each type
        summary[name] = dict(
            updates=len(latency),
            median_ms=statistics.median(latency),
            peak_extra_MiB=max(memory),
        )
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                **vars(args),
                steps=summary,
                genotype=select_architecture(model).to_dict(),
                validation=result["val_losses"],
                restored_validation=restored_loss,
                edge_rankings=[
                    [edge.describe() for edge in cell.edges] for cell in model.cells
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
