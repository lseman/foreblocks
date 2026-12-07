"""Audit saved target scale and round-trip the repository's RevIN class."""
import ast
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / 'foreblocks/nn/heads/blocks/revin_head.py'
tree = ast.parse(source.read_text())
# Execute the actual standalone class without importing unrelated package modules.
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RevIN')
namespace = {'torch': torch, 'nn': nn}
exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), namespace)
torch.manual_seed(42)
x = torch.randn(8, 50, 1, dtype=torch.float64) * 17 + 63
layer = namespace['RevIN'](1).double()
with torch.no_grad():
    layer.gamma.fill_(1.7)
    layer.beta.fill_(-0.4)
z, context = layer(x)
restored = layer.invert(z, context)
roundtrip_error = float((restored - x).detach().abs().max())
assert roundtrip_error < 1e-9
with (ROOT / 'time_series_dict.pkl').open('rb') as f:
    series = pickle.load(f)
values = np.asarray(series['S.DO FACÃO'], dtype=np.float32)
windows = np.lib.stride_tricks.sliding_window_view(values, 55)
targets = windows[int(.8 * len(windows)):, 50:, None]
archive = np.load(ROOT / 'reviewer_response/single_model_goal/native_train_check/predictions.npz')
target_error = float(np.max(np.abs(targets - archive['targets'])))
assert target_error == 0
result = {
    'revin_roundtrip_max_abs_error': roundtrip_error,
    'revin_test': 'float64, nonidentity learned affine parameters; input scale restored',
    'saved_prediction_targets_max_abs_error_vs_pickle': target_error,
    'saved_prediction_targets_shape': list(targets.shape),
    'prediction_archive': 'native_train_check diagnostic run; not the current ten-run aggregate',
    'saved_series_mean': float(values.mean()),
    'saved_series_std': float(values.std()),
    'physical_unit_metrics_computable_from_saved_arrays_alone': False,
    'missing': ['raw aligned observations and timestamps', 'EWT trend',
                'pre-smoothing residual mean and standard deviation',
                'original custom_ewt implementation and export provenance'],
}
Path(__file__).with_name('checks.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
