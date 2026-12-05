# MSConv experiment contract

- Runtime: `/data/dev/foreblocks/src`, CUDA, current API.
- Source: saved Salto do Facão array; original training windows.
- Selection metric: validation MSE excluding the first four origins whose targets overlap training.
- Screen: 11 prespecified head/optimizer configurations, seeds 1000–1002, five epochs each.
- Confirmation: baseline, optimizer correction, selected head; seeds 2000–2004, 20 epochs each.
- Controls: identical backbone per seed; identical complete weights and RNG for optimizer-scope pair.
- Preserve: lookback 50, horizon 5, batch 512, width 256, patch 16/8, optimizer learning rate 0.001.
- Retain every run in JSONL, including negative results. No test-driven choice or metre-scale claim.
