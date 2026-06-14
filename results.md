# active.py — results & notes

Tree-guided greedy active learner, built on `nuff`. Status as of
2026-06-14. Pick up here tomorrow.

## the idea

Simpler active learner than ezr. Label a few rows; build an
FFT-like **spine**: split on the best min-variance cut, descend the
promising region, label more rows there, repeat. Return two models:

- **elite**    — the acquisition spine itself (each level: keep the
                 good region, the dropped rest is an exit leaf).
- **standard** — a normal binary min-variance tree fit on the rows
                 the spine acquired.

## two design fixes (both mattered)

1. **Spend the budget.** `grow` was too small — only ~24 of 50
   labels used. Now spends the full budget.
2. **Stop halving.** A binary min-variance cut lands ~50/50, so the
   region starves in ~log2(N) levels. Switched to **keep the best
   `keep`=75% / drop the worst 25%** per level (rank-based, robust
   to discrete-value ties). Decays 0.75^L -> spine ~12 deep, spends
   the budget on a finely-refined region.

## test

ezr hold-out win: split rows in half, acquire on one half, sort the
held-out half by the model, check the top `check`=5, score the best
by true distance-to-heaven. 20 reps. Across 129 optimiz datasets.
Baselines: **random** (tree on 50 random labels) and **ezr**
acquire20 (reference number per dataset).

## headline numbers (129 datasets, mean / median win)

| treatment | mean | median |
|-----------|------|--------|
| random    | 79   | 88     |
| standard  | 78-79| 83-87  |
| elite     | 79-80| 86-87  |
| ezr       | 80   | 90     |

**Verdict:** aggregate **wash with ezr** (mean 80 vs 80) for a
~190-line learner vs ezr's full acquisition loop. Quantile pruning
helped specific datasets (auto93 elite 81->91, Wine 58->63) but was
net-neutral on the corpus mean.

## the real finding: elite is a SPECIALIST

The corpus mean hides a pattern. Elite **dominates** (beats random,
standard AND ezr by >=5) on high-dimensional **binary-config / SAT /
Scrum** spaces, where the good region is a thin slice of a big space:

    binary_config_billing10k        e=77 (r=67 s=64 ezr=67)
    binary_config_FFM-1000-200-SAT  e=79 (r=61 s=60 ezr=55)
    binary_config_FM-500-100-1.00   e=88 (r=68 s=78 ezr=63)
    binary_config_Scrum100k         e=70 (r=52 s=51 ezr=54)
    config_SQL_AllMeasurements      e=91 (r=79 s=80 ezr=77)
    misc_Wine_quality               e=63 (r=45 s=55 ezr=57)

It loses on lower-dim datasets. So: a narrow "keep-best, ignore-rest"
spine pays off exactly where ezr's centroid acquisition struggles.

## open levers (tomorrow)

- **Route by dimensionality / feature count.** Use elite on wide
  binary/config spaces, standard/ezr elsewhere. The specialism looks
  exploitable.
- **Tune `keep` and `grow` per family.** keep=0.75/grow=4 was a first
  guess; sweep them (esp. on the config family).
- **Discrete-feature artifact.** Rank-keep on low-cardinality numerics
  (e.g. auto93 Clndrs, 5 values) makes degenerate exits like
  `Clndrs > 8` that drop ~nothing yet burn a spine slot + labels.
  Skip a feature when its keep-threshold lands mid-tie.
- **Exploration.** Pure greedy under-explores; a few random labels
  per level (alongside the greedy ones) might lift the lower-dim
  cases without hurting the wins.

## reproduce

    cd ~/gists/sand-box           # needs sibling ../nuff, ../optimiz
    python3 -B active.py                      # win table (auto93)
    python3 -B active.py -file ../optimiz/config_SQL_AllMeasurements.csv
    python3 -B active.py --spine              # elite spine, decision-list
    python3 -B active.py --tree               # standard binary tree

Knobs (`-<key> val`): seed bins start grow keep budget check leaf
repeats file. Defaults in `the` at the top of active.py.

## artifacts

- `active.py`            the learner + hold-out harness (~190 lines)
- `active_results.txt`   4 treatments, each sorted | fmt -70
- `active_matrix.txt`    per-dataset 129x4 (random standard elite ezr)
- `results.md`           this file
