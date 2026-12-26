import torch

from benchmarks.forenas.forenas_benchmark_data import rolling_origin_loaders
from benchmarks.forenas.forenas_benchmark_hardware import fit_held_out_pool, pareto_indices


def test_rolling_origin_windows_remain_inside_independently_scaled_segments():
    series = torch.arange(32, dtype=torch.float32).unsqueeze(1)
    folds = list(rolling_origin_loaders(
        series, origins=2, lookback=2, horizon=2,
        train_rows=8, validation_rows=4, test_rows=4,
    ))
    assert [bounds for bounds, _ in folds] == [(8, 16, 20, 24), (16, 24, 28, 32)]
    for boundaries, loaders in folds:
        train_start, train_end, validation_end, test_end = boundaries
        train = series[train_start:train_end]
        mean, std = train.mean(), train.std(correction=0)
        for loader, start, end in zip(loaders, boundaries, boundaries[1:]):
            x, _ = loader.dataset[0]
            _, y = loader.dataset[-1]
            torch.testing.assert_close(x * std + mean, series[start:start + 2])
            torch.testing.assert_close(y * std + mean, series[end - 2:end])


def test_hardware_calibration_excludes_the_pool_being_predicted():
    rows = [
        {"pool": pool, "genotype_index": index, "raw": raw, "measured": measured}
        for pool, index, raw, measured in [
            (0, 0, 0.0, 10.0), (0, 1, 1.0, 11.0),
            (1, 0, 0.0, 2.0), (1, 1, 1.0, 4.0),
        ]
    ]
    result = fit_held_out_pool(rows, "raw", "measured")
    assert [row["calibrated"] for row in result] == [2.0, 4.0, 10.0, 11.0]


def test_measured_pareto_frontier_preserves_real_tradeoffs():
    assert pareto_indices([
        (0.5, 1.0, 2.0), (0.6, 1.0, 2.0), (0.4, 2.0, 3.0), (0.7, 0.5, 1.0),
    ]) == [0, 2, 3]
