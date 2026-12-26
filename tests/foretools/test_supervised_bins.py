import numpy as np
import pandas as pd
import pytest

from foretools.fengineer.transformers import BinningTransformer, MDLPTransformer
from foretools.fengineer.transformers.support import mdlp_edges, woe_edges_and_map


def test_paired_missing_values_and_nondefault_index():
    x = pd.DataFrame({"x": np.arange(100.0)}, index=np.arange(100) + 200)
    y = pd.Series((x.x >= 50).astype(float), index=x.index)
    x.iloc[7] = np.nan
    y.iloc[60] = np.nan
    a = MDLPTransformer(None).fit(x, y.sample(frac=1, random_state=7))
    b = BinningTransformer(None, strategies=["mdlp"]).fit(x, y.to_numpy())
    assert a.get_bin_edges("x")[1] == pytest.approx(49.5)
    np.testing.assert_array_equal(a.transform(x).values, b.transform(x).values)
    assert b.fit(x.rename(columns={"x": "other"}), y).numerical_cols_ == ["other"]
    assert "x" not in b.binning_transformers_


def test_budget_keeps_informative_split_and_stable_ties():
    x = np.repeat(np.arange(30), 10)
    y = np.where((x >= 8) & (x < 22), "inside", "outside")
    idx = np.random.default_rng(42).permutation(len(x))
    edges = mdlp_edges(x, y)
    np.testing.assert_allclose(edges[1:-1], [7.5, 21.5])
    np.testing.assert_allclose(mdlp_edges(x[idx], y[idx]), edges)
    assert len(mdlp_edges(x, y, max_bins=1)) == 2
    assert len(mdlp_edges(x, y, max_bins=2)) == 3


def test_woe_uses_final_merged_bins():
    x = np.arange(100.0)
    y = np.where(x < 8, "a", "b")
    edges, mapping, iv = woe_edges_and_map(x, y, min_count=12)
    assert len(edges) == 2 and mapping == {0: 0.0} and iv == 0.0


def test_category_woe_uses_event_counts_and_resets_on_refit():
    from foretools.fengineer.transformers.woe import WeightOfEvidenceTransformer

    x = pd.DataFrame({"cat": list("aaabbb")}, index=range(10, 16))
    y = pd.Series([2, 2, 5, 5, 5, 5], index=x.index)
    model = WeightOfEvidenceTransformer(None).fit(x, y)
    assert model.woe_map_["cat"]["a"] == pytest.approx(np.log(0.25), abs=1e-5)
    model.fit(x.rename(columns={"cat": "other"}), y.map({2: "no", 5: "yes"}))
    assert set(model.woe_map_) == {"other"}


def test_auto_binning_preserves_string_targets():
    x = pd.DataFrame({"value": np.arange(100.0)})
    model = BinningTransformer(None, strategies=["auto"]).fit(
        x, np.where(x.value < 50, "low", "high")
    )
    assert model.binning_transformers_["value"]["mdlp"]["edges"][1] == 49.5
