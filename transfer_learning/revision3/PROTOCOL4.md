# Protocol 4: informed transfer learning, test on 2013-2018
Written before any value of the 2010-2018 files was parsed. Headers and file hashes only had been inspected. All design choices come from the four 2026 quarters.

**Data.** 24 quarters, 2013-01-01 to 2018-10-01, each tested with the 12 preceding months (10 fit, 2 validation). Every reservoir that passes the eligibility rule in `long.py`. Forecast: hourly useful volume, 1-5 h ahead, from the target's own 168 h.
**Target history budgets.** 336, 720, 2160, 7000 h; the last quarter of each is validation. Sources use their full 10 fit months.
**Source selection.** Uses only the target's budgeted readings. `both20`: alternate graph order (confirmed links into the target by weight, then hubs ranked by links among other reservoirs) and zero-lag correlation order, first 20 distinct. Controls: `rand20` (new draw per seed), `all`, `corr20`, `graph20`, groups of 8, single sources.
**Model.** `MS` in `tl_net.py`, 1500 pretraining steps, seeds 1-3, closed-form ridge correction on the target. Controls: one-scale network with the same 168 h (`x168`), training from scratch with the same steps, target ridge, pooled linear model on the same sources (`lin1`).
**Statistic.** Log MSE ratio averaged over seeds; primary contrasts average the four budgets over reservoir-quarters scored at all four. Two-way bootstrap over reservoirs and quarters, 10,000 draws.
**Primary (Holm, 5%, two-sided; pass = ratio below 1).** both20 vs (1) scratch, (2) target ridge, (3) rand20, (4) one-scale both20, (5) pooled linear both20.
**Non-inferiority.** both20 vs all: upper 95% limit below 1.01.
**Secondary, unadjusted.** The list in `tl_cstats.py`, including graph20 vs rand20 and both20 vs corr20, which isolate the graph's contribution. Development showed none; this is reported whatever the result.
**Rules.** One scoring. No design change afterwards. Code may change only to fix a crash or a file-format problem, logged in `AMENDMENTS4.md` with the time and whether any score had been seen. Every quarter is reported; a quarter that cannot be built is listed with its reason.
