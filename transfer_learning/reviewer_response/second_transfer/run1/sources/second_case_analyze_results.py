"""Use the first case's unchanged analysis and plotting for the second case."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'compact_transfer'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    analysis = load('case_two_analysis', BASE / 'analyze.py')
    analysis.RUN = HERE / 'run1'
    analysis.OUT = HERE / 'analysis'
    analysis.main()
    plots = load('case_two_plots', BASE / 'plot_forecasts.py')
    plots.RUN = HERE / 'run1'
    plots.OUT = HERE / 'forecast_figures'
    plots.NAMES.update(JURUMIRIM='Jurumirim', FUNIL='Funil', CAPIVARA='Capivara')
    plots.main()
    path = plots.OUT / 'provenance.json'
    provenance = json.loads(path.read_text())
    provenance['case_selection'] = json.loads((HERE/'frozen_selection.json').read_text())
    path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
