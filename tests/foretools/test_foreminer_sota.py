import numpy as np
import pandas as pd

from foretools.foreminer.foreminer import DatasetAnalyzer


def test_foreminer_sota():
    # 1. Create synthetic dataset with patterns
    rng = np.random.default_rng(40)
    n = 300
    t = np.arange(n)

    # Feature A: Sine wave (Motif)
    a = np.sin(2 * np.pi * t / 20) + rng.normal(0, 0.1, n)

    # Feature B: Lagged A (Causality)
    b = np.roll(a, 5) + rng.normal(0, 0.1, n)
    b[:5] = rng.normal(0, 0.1, 5)

    # Feature C: Random with anomalies
    c = rng.normal(0, 1, n)
    c[50] = 10
    c[150] = -10

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n, freq="h"),
            "feature_a": a,
            "feature_b": b,
            "feature_c": c,
        }
    )

    analyzer = DatasetAnalyzer(df, time_col="timestamp", verbose=False)

    results = analyzer.analyze(["distributions", "correlations", "missingness"])

    assert {"distributions", "correlations", "missingness"} <= set(results)
    assert analyzer.get_results("distributions") is results["distributions"]
    assert analyzer.get_results("correlations") is results["correlations"]
    assert analyzer.get_results("missingness") is results["missingness"]


def test_time_column_excluded_from_report(capsys):
    df = pd.DataFrame({"ds": ["2024-01-01", "2024-01-02"], "x": [0.0, 1.0]})
    analyzer = DatasetAnalyzer(df, time_col="ds", verbose=False)
    assert analyzer._categorical_cols == []
    assert analyzer._numeric_cols == ["x"]
    analyzer._results_cache = {k: {} for k in analyzer.get_available_analyses()}
    analyzer.print_insights()
    assert "Overall Quality" in capsys.readouterr().out
