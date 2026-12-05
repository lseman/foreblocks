# Single-model improvement contract

- Goal: a confirmed single-model gain over the current MSConv recipe, without ensembling.
- Runtime: current `/data/dev/foreblocks/src`; saved Salto do Facão array.
- Controls: same backbone weights per seed, batch512, width256, patch16/8, AdamW0.001,20 epochs, best validation checkpoint.
- Metric: validation MSE excluding four boundary-overlapping origins; existing validation is repeatedly inspected and is not an untouched test.
- Generation1: learned fine/coarse gates and bounded residual strength; all eleven configurations listed in experiment.py.
- Screening seeds:1100–1102. Freeze the winner before confirmation seeds4100–4104 and audit seeds5100–5104.
- Confirmation target: >=3% lower mean MSE and >=4/5 paired wins; improvement must persist in audit mean.
- Preserve all runs, weights, predictions, curves and failures. A seed audit is not a new-data test.
