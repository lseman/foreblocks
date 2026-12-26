from importlib import import_module

_EXPORTS = {
    "FeatureEngineer": ".fengineer.fengineer",
    "AdaptiveMI": ".stats.adaptive_mi",
    "AdaptiveMRMR": ".fengineer.selectors.adaptive_mrmr",
    "DistanceCorrelation": ".stats.distance_correlation",
    "HSIC": ".stats.hsic",
    "DatasetAnalyzer": ".foreminer",
    "AnalysisConfig": ".foreminer",
    "TimeSeriesGenerator": ".tsgen",
    "BOHB": ".bohb",
    "NPTimeseriesNFBenchmark": ".benchmarking",
    "backtest": ".benchmarking",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
