"""Reproduce notebook cell 8 and retain historical inverse-transform state."""
from pathlib import Path
import hashlib
import importlib.util
import json
import pickle
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'recovered_source'
spec = importlib.util.spec_from_file_location('recovered_custom_ewt', SOURCE / 'custom_ewt.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
df = pd.read_pickle(SOURCE / 'dados_hidrologicos_ho_all.pkl')
with open(BASE.parent.parent / 'time_series_dict.pkl', 'rb') as f:
    saved = pickle.load(f)
rows, states = [], {}
for name, expected in saved.items():
    sub = df[df.nom_reservatorio == name].sort_values('nom_reservatorio')
    sub = sub[~sub.din_instante.dt.hour.isin([23, 0])]
    raw = sub.val_volumeutil.to_numpy()
    trend = module.EWT1D(raw, N=5)[0][:, 0]
    residual = raw - trend
    mu, sigma = residual.mean(), residual.std()
    rebuilt = savgol_filter((residual - mu) / sigma, window_length=48, polyorder=3)
    same_shape = rebuilt.shape == np.asarray(expected).shape
    error = float(np.max(np.abs(rebuilt - expected))) if same_shape else None
    rows.append(dict(reservoir=name, samples=len(raw), saved_samples=len(expected),
                     max_abs_error=error, matches=bool(same_shape and np.allclose(rebuilt, expected, rtol=1e-8, atol=1e-8)),
                     timestamps_monotonic=bool(sub.din_instante.is_monotonic_increasing),
                     residual_mean=float(mu), residual_std=float(sigma)))
    states[name] = dict(timestamps=sub.din_instante.to_numpy(), raw=raw, trend=trend,
                        residual_mean=mu, residual_std=sigma, rebuilt=rebuilt,
                        smoothing_discrepancy=raw-(trend+mu+sigma*rebuilt))
pd.DataFrame(rows).to_csv(BASE/'reconstruction_checks.csv', index=False)
with open(BASE/'historical_transform_state.pkl', 'wb') as f:
    pickle.dump(states, f)
report = dict(remote_source='seman@100.102.123.74:/data/dev/foreblocks/working/work2',
              hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCE.iterdir() if p.is_file()},
              series_checked=len(rows), series_matching=sum(r['matches'] for r in rows),
              max_abs_error=max((r['max_abs_error'] for r in rows if r['max_abs_error'] is not None), default=None),
              caveat='Historical whole-series transforms; future trend is not origin-available. No physical-unit forecast metrics computed. Raw pickle is an aggregated intermediate; inspect original parquet for raw-observation provenance.')
(BASE/'recovery_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print(pd.DataFrame(rows).loc[lambda x: ~x.matches].to_string(index=False))
