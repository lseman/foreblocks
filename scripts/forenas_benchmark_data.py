"""Chronological dataset folds for the ForeNAS benchmark."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def read_numeric_csv(path: Path) -> tuple[torch.Tensor, list[str]]:
    """Read a headered CSV with an optional timestamp first column."""
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        names = next(reader)
        timestamp = names[0].strip().lower() in {"date", "datetime", "timestamp", "time"}
        if timestamp:
            names = names[1:]
        data = np.asarray(
            [[float(value) for value in row[int(timestamp):]] for row in reader],
            dtype=np.float32,
        )
    return torch.from_numpy(data), names


def read_headerless_matrix(path: Path) -> tuple[torch.Tensor, list[str]]:
    """Read a LSTNet-style numeric comma-separated matrix, optionally gzip compressed."""
    values = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    names = [f"channel_{index}" for index in range(values.shape[1])]
    return torch.from_numpy(values), names


def read_uci_electricity(path: Path) -> tuple[torch.Tensor, list[str]]:
    """Average each four consecutive UCI 15-minute kW samples into hourly kW."""
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if Path(name).name == "LD2011_2014.txt")
        with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig") as stream:
            names = next(csv.reader([stream.readline()], delimiter=";"))[1:]
            data = np.loadtxt(
                stream, dtype=np.float32, delimiter=";", usecols=tuple(range(1, len(names) + 1)),
                converters=lambda value: float(value.replace(",", ".")),
                encoding="utf-8",
            )
    if len(data) % 4:
        raise ValueError("expected a whole number of hourly groups in the UCI series")
    hourly = data.reshape(-1, 4, len(names)).mean(axis=1)
    return torch.from_numpy(hourly), names


def rolling_origin_loaders(
    series: torch.Tensor,
    *,
    origins: int,
    lookback: int,
    horizon: int,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    batch_size: int = 8,
):
    """Yield ordered holdout folds with training-only scaling and no shared windows."""
    sizes = (train_rows, validation_rows, test_rows)
    if origins < 1 or min(sizes) < lookback + horizon:
        raise ValueError("each fold segment must contain at least one complete window")
    first = len(series) - origins * (validation_rows + test_rows)
    if first < train_rows:
        raise ValueError("series is too short for the requested rolling-origin folds")
    if series.ndim != 2 or not torch.isfinite(series).all():
        raise ValueError("expected a finite [time, channel] series")

    for fold in range(origins):
        train_end = first + fold * (validation_rows + test_rows)
        train_start = train_end - train_rows
        validation_end = train_end + validation_rows
        test_end = validation_end + test_rows
        boundaries = (train_start, train_end, validation_end, test_end)
        training = series[train_start:train_end]
        mean = training.mean(dim=0)
        scale = training.std(dim=0, correction=0)
        scale = torch.where(scale > 0, scale, 1.0)

        loaders = []
        for start, stop in zip(boundaries, boundaries[1:]):
            normalized = (series[start:stop] - mean) / scale
            windows = normalized.unfold(0, lookback + horizon, 1).transpose(1, 2)
            dataset = TensorDataset(windows[:, :lookback], windows[:, lookback:])
            loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=False))
        yield boundaries, tuple(loaders)
