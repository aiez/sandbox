# REPRODUCE: far_ezr.csv, far_bc.png, ezr_bc.png

Prompts for another Claude to regenerate the three artifacts. Each is
self-contained once the shared-facts block is pasted in.

## Shared facts (paste into any prompt)

Repos live under `~/gists`. `far.py` is in `~/gists/sand-box` (imports
`nuff`; run with `PYTHONPATH=~/gists/nuff`). ezr is `~/gists/ezr/cli.py`
(command `--acquire20`, knobs `--learn.budget/.check/.start/.leaf`).
Datasets: 129 CSVs in `~/gists/optimiz/*.csv`. `nuff`
(`~/gists/nuff/nuff.py`) has `same(xs, ys, cliff=0.195, conf=1.36)`
(Cliff's-delta + KS equivalence test).

"best-win" = one holdout rep: shuffle rows, split in half, acquire
labels on the train half, grow a tree, sort the held-out half by the
tree, take the top `check`, pick the best of those by true `disty`,
score with `wins(data)` (0..100, higher = better).

Gotchas: macOS has no `timeout`; far's landscape must drop >=1 row per
level (`n = max(1, int((1-keep)*len(rows)))`) or high `keep` infinite-
loops; use 8 parallel workers (physical cores) -- don't oversubscribe.

far settings here: grow=4, keep=.66, leaf=3.
ezr settings here: start=8, leaf=3.

## far_ezr.csv

Compare ezr vs far at budget=50, check=5 over all 129 optimiz datasets.
Per dataset: run 20 holdout reps of **far** (grow=4, keep=.66, leaf=3)
and 20 of **ezr** (start=8, leaf=3), collecting each rep's win. Compute
`far_mu`, `ezr_mu` (means). `delta = round(ezr_mu - far_mu)`, BUT if
`nuff.same(ezr_wins, far_wins, cliff=0.35)` is True (indistinguishable),
set `delta = 0`. Write CSV columns `delta,ezr_mu,far_mu,name`, sorted
ascending by delta. `name` = filename minus `.csv` and minus a category
prefix (`config_`, `binary_config_`, `hpo_`, `systems_`, `rl_`,
`sales_`, `financial_`, `process_`, `misc_`, ...), trimmed to the
shortest unique token; if prefix-stripping collides (e.g. `auto93` vs
`misc_auto93`), keep the prefix tag. Parallelize across datasets
(`xargs -P8`). Save to `~/gists/sand-box/far_ezr.csv`.

## far_bc.png

Heatmap of far's mean best-win over check x budget, fixed grow=4 (every
level), keep=.66, leaf=3. Run ~100,000 random trials: each picks a
random dataset, `check = randint(1,10)`, `budget = randint(10,200)`,
one holdout rep -> win. Bin x=check (10 cols, 1..10), y=budget (10-wide
bins, 10..200 -> 19 rows); cell = mean win. `imshow` with cmap
`RdYlGn`, `origin="lower"`, FIXED `vmin=40, vmax=90`,
`extent=[0.5,10.5,10,200]`. Overlay black contours at 50/60/70/80/85
(labelled), star at defaults (check=5, budget=50). Parallelize
`xargs -P8` with a 10%-step progress bar. Save
`~/gists/sand-box/far_bc.png`.

## ezr_bc.png

Same recipe as far_bc.png but for **ezr** (acquire + tree): fixed
start=8, leaf=3; vary check 1..10 and budget 10..200; mean best-win
over ~100,000 random trials; same bins, same FIXED scale 40..90, same
contours 50/60/70/80/85, star at (5,50). Title: "ezr: mean best-win,
start=8 leaf=3". Save `~/gists/sand-box/ezr_bc.png`.
