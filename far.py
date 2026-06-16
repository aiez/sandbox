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

# ---- FastMap acquisition --------------------------------------
def poles(data, rows):
  "FastMap poles in distx: random -> farthest a -> farthest b."
  x0 = random.choice(rows)
  a = max(rows, key=lambda r: distx(data, r, x0))
  b = max(rows, key=lambda r: distx(data, r, a))
  return a, b

def active(data):
  "Acquire labels by FastMap descent; return the labelled rows."
  y = memo(lambda r: disty(data, r))
  seen = set()
  def lab(rows):
    for r in rows:
      if len(seen) < the.budget and id(r) not in seen:
        seen.add(id(r)); y(r)                  # pay the oracle
  region = data.rows[:]; random.shuffle(region)
  lab(region[:the.grow])                       # level-0 seed
  while len(region) >= 2*the.leaf and len(seen) < the.budget:
    here = [r for r in region if id(r) in seen]  # labelled here
    if len(here) < 2: break
    a, b = poles(data, here)                   # distx-far in here
    if y(a) < y(b): a, b = b, a                # b = better pole
    c = distx(data, a, b) + TINY
    x = lambda r: (distx(data, a, r)**2 + c*c
                   - distx(data, b, r)**2) / (2*c)
    drop = int((1 - the.keep) * len(region))   # drop worst 1/3
    region = sorted(region, key=x)[drop:]      # keep best 2/3
    lab([r for r in region if id(r) not in seen][:the.grow])
  return [r for r in data.rows if id(r) in seen]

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
