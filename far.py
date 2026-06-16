#!/usr/bin/env python3 -B
"""far.py: a FastMap active learner -- keep the best 66% per level.

Each level: eval `grow` new rows (plus the survivors handed down
from the parent). Of those labelled rows take the best & worst by
disty -- the two most distant by disty -- as the ends of a line.
Project EVERY row (labelled + unlabelled) onto it with the FastMap
cosine law, using distx so unlabelled rows project too. Keep the
best 66% (drop the worst third), recurse -- until the region is
too small or the label `budget` runs out.

Then feed the labelled rows to nuff.tree, sort a held-out half by
the tree, check the top `check`, score the best (ezr hold-out win,
mean over `repeats`).

 eg: python3 -B far.py -file ../optimiz/auto93.csv   (needs ../nuff)
"""
import sys, random
from nuff import (o, csv, Data, clone, disty, distx, Num, add,
                  tree, treePredict)

the = o(seed=1234567891, grow=4, keep=0.66, budget=50,
        check=5, leaf=3, repeats=20, file="../optimiz/auto93.csv")
TINY = 1e-32

def memo(fn):
  c = {}
  def f(r):
    if (k := id(r)) not in c: c[k] = fn(r)
    return c[k]
  return f

# ---- FastMap acquisition (a la ezr.half, kept side only) ------
def poles(data, lab):
  "The two most distant labelled rows (by distx)."
  return max(((distx(data, a, b), a, b) for a in lab for b in lab),
             key=lambda z: z[0])[1:]

def label(rows, seen, y):
  "Pay the oracle on new rows (up to budget); grow seen (ids)."
  for r in rows:
    if len(seen) < the.budget and id(r) not in seen:
      seen.add(id(r)); y(r)
  return seen

def active(data, rows=None, seen=None, y=None):
  "FastMap descent: poles from labelled, keep best 2/3, recurse."
  y = y or memo(lambda r: disty(data, r))
  if rows is None:
    rows = data.rows[:]; random.shuffle(rows)
    seen = label(rows[:the.grow], set(), y)         # level-0 seed
  here = [r for r in rows if id(r) in seen]
  if len(rows) < 2*the.leaf or len(here) < 2 \
     or len(seen) >= the.budget:
    return [r for r in data.rows if id(r) in seen]  # all labelled
  east, west = poles(data, here)
  if y(east) < y(west): east, west = west, east     # west = better
  gap = distx(data, east, west) + TINY
  proj = lambda r: (distx(data, east, r)**2 + gap*gap
                    - distx(data, west, r)**2) / (2*gap)
  kept = sorted(rows, key=proj)[int((1-the.keep)*len(rows)):]
  label([r for r in kept if id(r) not in seen][:the.grow], seen, y)
  return active(data, kept, seen, y)

# ---- hold-out win (ezr metric) --------------------------------
def wins(data):
  ys = sorted(disty(data, r) for r in data.rows)
  ten = len(ys)//10
  lo, med, sd = ys[0], ys[5*ten], (ys[9*ten] - ys[ten])/2.56
  def f(row):
    v = disty(data, row)
    if v < lo + 0.35*sd: v = lo
    return max(-100, int(100*(1 - (v-lo)/(med-lo + TINY))))
  return f

def pick(hold, score, full):
  "Sort hold by model, check top `check`, best by true disty."
  return min(sorted(hold, key=score)[:the.check],
             key=lambda r: disty(full, r))

def holdout(data):
  win, out = wins(data), Num()
  for _ in range(the.repeats):
    rows = data.rows[:]; random.shuffle(rows)
    h = len(rows)//2
    d, hold = clone(data, rows[:h]), rows[h:]
    t = tree(d, active(d))
    best = pick(hold, lambda r: treePredict(t, r), data)
    out = add(out, win(best))
  return out[1]

def main():
  data = Data(csv(the.file))
  print(f"{holdout(data):.0f}\t{the.file.split('/')[-1]}")

if __name__ == "__main__":
  for f, v in zip(sys.argv, sys.argv[1:]):
    if f[:1] == "-" and (k := f[1:]) in vars(the):
      old = getattr(the, k)
      setattr(the,k, v if isinstance(old,str) else type(old)(v))
  random.seed(the.seed)
  main()
