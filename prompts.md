# Ablation prompts — find what gives diversity fastest, drop the inert

Two questions per knob:

1. **Does it raise cloud-spread per ms?** — keep, dial it to the sweet spot.
2. **Does it move test (recall, prec, fair)?** — if NO, DROP to its
   cheapest setting and forget it. (`ablate.py` found most knobs are
   inert; the win is bag-ratio-sweep + val-selection.)

Engine `fft1.py`. Harness `pick.py`. Driver `thesis.py` panels. Data
`compas.csv`. Run `make zhi` for the headline figure.

## Common protocol (fix unless varied)

- N=2000 rows, 60/20/20 split, reps=10.
- Bag: ratio-sweep, size=64.
- Split: random-attr L2 best-cut, hist B=7.
- Stop: leaf=16.
- Select: val-pick by heaven(recall, prec, fair).
- p=2.

## Metrics

```text
spread     stdev(test-heaven) across cloud (first rep)   ; diversity
uniq       # distinct top-leaf row-sets across cloud      ; geom diversity
ms/model   wall(build all M)/M                            ; cost
heaven     median best-on-val test-heaven (across reps)   ; quality
Δheaven    heaven(this setting) - heaven(reference)       ; effect size
```

## Decision rule (apply to every study)

```text
if |Δheaven| < 0.02 across all values tested:
    DROP slot — pick the cheapest (fastest) setting forever
elif a single value dominates heaven AND raises spread/ms:
    KEEP that setting — it's a real lever
else:
    KEEP with sweet spot from heaven curve
```

0.02 ≈ ablate.py's noise floor. Tune.

## Prompt 1 — BAG SIZE

```text
Q1: does k change cost / spread?
Q2: does k change heaven?
Vary:  k ∈ {16, 32, 64, 128, all-train}
Fix:   ratio-sweep, L2
Drop-if: |Δheaven| < 0.02 across k → DROP, pin k=16 (cheapest)
Expect: small k = high spread, low cost; heaven flat per ablate.
Likely DROP.
```

## Prompt 2 — BAG STRATEGY

```text
Q1: ratio-sweep vs uniform vs 50/50
Q2: does strategy move heaven?
Vary:  bag in {ratio-sweep 10..90%, uniform.sample, class-balanced}
Fix:   k=64, L2
Drop-if: same heaven across all → DROP, pick fastest
Expect: ratio-sweep keeps spread; KEEP per past finding (it's the
ACTIVE lever).
```

## Prompt 3 — SPLIT MECHANISM

```text
Q1: ms/model
Q2: heaven impact
Vary:  random-attr  | fastmap | all-attr best-cut
Fix:   bag=64 ratio-sweep
Drop-if: heaven flat → DROP, pin to cheapest (axis ~2.3× faster)
Expect: heaven flat. DROP. (Confirms ablate; fmpick.py reproduces.)
```

## Prompt 4 — CUT TARGET (the L ladder)

```text
Q: best-cut vs random/median; L2 vs L3?
Vary: cut in {random L0, median L1, best L2, all-attr best L3}
Fix:  bag=64
Drop-if: L0=L1 (label-blind), L2=L3 → DROP toward L2 (cheap, optimal)
Expect: L0=L1 underfit; L2 win; L3 collapses cloud diversity.
KEEP L2 (active lever per levels.py).
```

## Prompt 5 — POLE-PICK SUBSAMPLE k (fastmap)

```text
Q: how few random rows for far-pole selection?
Vary: k ∈ {2, 8, 30, 64, all-rows}
Fix:  SPLIT=fastmap, bag=64
Drop-if: heaven flat → DROP, pin k=8 (tiny, fast).
Spread: smaller k = noisier poles = more diversity. Trade vs stability.
```

## Prompt 6 — STOP / LEAF SIZE

```text
Q: depth?
Vary: stop in {4, 8, 16, 32, sqrt(bag)}
Fix:  bag=64 L2
Drop-if: heaven flat → DROP, pin stop=16 (balance).
Expect: deeper = overfit small bag → heaven drops slightly. Sweet
spot ≈ leaf 16 (CLAUDE.md hardwired).
```

## Prompt 7 — BIN COUNT (cut candidates)

```text
Vary: B ∈ {0=all values, 5, 7, 10, 20}
Fix:  bag=64 L2
Drop-if: heaven flat (per bins.py) → DROP, pin B=7 or all-values.
Expect: candidate count NOT the cost; tree shape is.
DROP.
```

## Prompt 8 — SELECT MECHANISM

```text
Vary: SELECT in {val-pick, train-self, pareto-front, majority-vote}
Fix:  bag=64 L2
Drop-if: NONE — this is the ACTIVE lever per ablate.
Expect: val-pick wins; train-self overfits; vote regresses; pareto unexplored.
KEEP val-pick. Try pareto as new variant.
```

## Prompt 9 — WORTH FUNCTION

```text
Vary: WORTH in {heaven, max-leaf-d2h, min-leaf-d2h, leaf-purity*size}
Fix:  SELECT=on-val
Drop-if: heaven flat across worth fns → DROP, pin heaven.
Expect: heaven dominates classification.
Likely KEEP heaven, drop others.
```

## Prompt 10 — MODELS PER RUN

```text
Vary: M ∈ {30, 100, 300, 800, 2000}
Fix:  bag=64 L2 val-pick
Plot: spread(M), heaven(M), build cost(M).
Drop-if: heaven plateaus by M=300 → fix M=300 (cheap, no quality loss).
This is COST tuning, not a behavior lever.
```

## Prompt 11 — VALIDATION SIZE

```text
Vary: -v in {50, 100, 200, 500, 800}
Fix:  bag=64 L2 M=300
Drop-if: heaven flat by v=200 → pin v=200 (cheap selection).
Below v=100 selection noise dominates → bad.
Find knee.
```

## Prompt 12 — FEATURE SUBSPACE

```text
Q: split over one random col vs subspace of sqrt(cols)?
Vary: subspace ∈ {1 col, sqrt(cols), all-cols}
Fix:  bag=64 L2
Drop-if: heaven flat → DROP, pin 1-col (cheapest, also keeps cloud spread).
Expect (per rf.py): subspace>1 hurts heaven AND collapses diversity.
DROP. Pin 1.
```

## Composite: what should remain in the grammar?

After running 1–12, expected survivors (the real levers):

| slot | active? | recommended setting |
|------|---------|---------------------|
| BAG strategy (ratio-sweep) | YES | 10..90% pos sweep, k=16..64 |
| SELECT (val-pick heaven)   | YES | held-out val, heaven dist |
| CUT (L2 best-cut)          | YES | best-cut on label |
| SPLIT mechanism            | NO  | random-attr (cheapest) |
| BAG size (within 16..128)  | NO  | 16 or 64 (cheapest in plateau) |
| FEAT subspace              | NO  | 1 col (cheapest, biggest spread) |
| BIN count                  | NO  | 7 quantile-edges (cheap) |
| POLE-PICK k                | n/a | only if SPLIT=fastmap kept |
| STOP                       | NO  | 16 |
| WORTH fn                   | NO  | heaven |
| M (models)                 | tune | M=300 (plateau) |
| V (val rows)               | tune | v=200 |

## Output format

Append rows to `learning/ablation.csv`:

```text
study,knob,value,spread,uniq,ms_model,heaven,d_heaven_vs_ref
bag,size,16,...,...,...,...,0.00
bag,size,32,...
...
```

Then `sort -t, -k8 -n ablation.csv` ranks by heaven, `sort -k4 -gr`
ranks by spread.

## Caveats

- 1 dataset (compas) → biased base-rate. Re-run winners on
  adult/dutch/diab before generalising. ablate.py burned on
  small-smoke fake-deltas.
- Build cost dominated by `clone(base, bag)`, not split. Speedups
  upstream of clone (cache bag, share clone across models) help more
  than tuning split mechanism.
- `|Δheaven| < 0.02` threshold is empirical. With reps≥10 the SE on
  heaven is ~0.01-0.02. Below that = inert.
