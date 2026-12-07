"""Verify data access and optimization budgets before running the experiment."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location('efficiency_run', Path(__file__).with_name('run.py'))
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


@pytest.mark.parametrize('fraction', experiment.FRACTIONS)
def test_history_including_inputs_is_reduced_and_holdouts_are_fixed(fraction):
    values = np.arange(7014, dtype=np.float32)
    parts, start, end = experiment.reduced_parts(values, fraction)
    full = experiment.engine.split(values)
    x, y, origins = parts['train']
    assert len(origins) == int(4488 * fraction) - 54
    assert x[0, 0, 0] == start
    assert y[-1, -1, 0] == end - 1
    assert (origins - 50 >= start).all()
    assert (origins + 4 < end).all()
    for role in ['selection', 'scoring']:
        for actual, expected in zip(parts[role], full[role]):
            np.testing.assert_array_equal(actual, expected)


def test_source_selection_ignores_both_omitted_history_and_holdouts():
    rng = np.random.default_rng(7)
    target = rng.normal(size=7014)
    data = {'target': target, 'a': target.copy(), 'b': rng.normal(size=7014)}
    start, end = 4040, 4488
    before, _ = experiment.correlation_choices(data, ['target'], start, end)
    for source in ['a', 'b']:
        data[source][:start] = rng.normal(size=start)
        data[source][end:] = rng.normal(size=7014 - end)
    after, rankings = experiment.correlation_choices(data, ['target'], start, end)
    assert before == after == {'target': 'a'}
    assert all(row['source'] != 'target' for row in rankings['target'])


@pytest.mark.parametrize('size', [394, 1068, 2190, 3312, 4434])
def test_matched_updates_match_examples_and_pair_rng(size):
    sampler = experiment.MatchedBatches(size)
    torch.manual_seed(9)
    first = list(sampler)
    torch.manual_seed(9)
    assert first == list(sampler)
    assert len(first) == len(sampler) == 9
    assert [len(batch) for batch in first] == [512] * 8 + [338]
    flat = [i for batch in first for i in batch]
    assert len(flat) == 4434
    assert min(flat) == 0 and max(flat) == size - 1
    assert len(set(flat[:size])) == size


@pytest.mark.parametrize('fraction', [0, -1, 1.1, .001])
def test_invalid_or_too_short_history_is_rejected(fraction):
    with pytest.raises(ValueError):
        experiment.reduced_parts(np.arange(7014, dtype=np.float32), fraction)


def test_block_interval_matches_explicit_paired_resampling():
    analysis_spec = importlib.util.spec_from_file_location(
        'efficiency_analysis', Path(__file__).with_name('analyze_results.py'))
    analysis = importlib.util.module_from_spec(analysis_spec)
    analysis_spec.loader.exec_module(analysis)
    difference = np.random.default_rng(4).normal(size=(3, 17))
    draws, block, seed = 100, 5, 8
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, 3, size=(draws, 3))
    starts = rng.integers(0, 17, size=(draws, 3))
    last = rng.integers(0, 17, size=draws)
    values = []
    for i in range(draws):
        indices = np.r_[((starts[i, :, None] + np.arange(5)) % 17).ravel(),
                        (last[i] + np.arange(2)) % 17]
        values.append(difference[selected[i]][:, indices].mean())
    np.testing.assert_allclose(analysis.paired_interval(difference, block, draws, seed),
                               np.quantile(values, [.025, .975]), atol=1e-14)
