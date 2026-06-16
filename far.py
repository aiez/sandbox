#!/usr/bin/env python3 -B
"""far.py: a FastMap active learner -- keep the best 66% per level.

Each level: eval `grow` new rows (plus the survivors handed down
from the parent). From those labelled rows take the two most
distant (by distx) as the ends of a line; orient it by disty so
the better pole is `west`. Project EVERY row (labelled +
unlabelled) onto the line with the FastMap cosine law (distx, so
unlabelled rows project too), keep the best 2/3 (drop the worst
third), recurse -- until the region is too small or the label
`budget` runs out. Labelled rows == the memo's cache keys.

Then feed the labelled rows to nuff.tree, sort a held-out half by
the tree, check the top `check`, score the best (ezr hold-out win,
mean over `repeats`).

 eg: python3 -B far.py -file ../optimiz/auto93.csv   (needs ../nuff)
"""
import sys, random
from nuff import (o, csv, Data, clone, disty, distx, Num, add,
                  shuffle, tree, treePredict)

the = o(seed=1234567891, grow=4, keep=0.66, budget=50,
        check=5, leaf=3, repeats=20, file="../optimiz/auto93.csv")
TINY = 1e-32

def memo(fn):
  "Cache fn(row) by row id; labelled rows == fn.cache keys."
  def f(r):
    if (k := id(r)) not in f.cache: f.cache[k] = fn(r)
    return f.cache[k]
  f.cache = {}
  return f

# ---- FastMap acquisition (a la ezr.half, kept side only) ------
def seen(rows, done):   return [r for r in rows if id(r) in done]
def unseen(rows, done): return [r for r in rows if id(r) not in done]

def poles(data, rows):
  "The two most distant labelled rows (by distx)."
  return max(((distx(data, a, b), a, b) for a in rows for b in rows),
             key=lambda z: z[0])[1:]

def active(data):
  "Set up y + shuffled rows, seed `grow` labels, then descend."
  y = memo(lambda r: disty(data, r))
  rows = shuffle(data.rows)
  for r in rows[:the.grow]: y(r)                    # level-0 seed
  return active1(data, rows, y)

def stop(rows, here, done):
  "Stop: out of budget, region too small, or <2 poles."
  return (len(done) >= the.budget or len(rows) < 2*the.leaf
          or len(here) < 2)

def active1(data, rows, y):
  "FastMap descent: poles from labelled, keep best 2/3, recurse."
  done = y.cache                               # labelled = cached
  here = seen(rows, done)
  if stop(rows, here, done): return seen(data.rows, done)
  d = lambda r1, r2: distx(data, r1, r2)
  east, west = poles(data, here)
  if y(east) < y(west): east, west = west, east  # west = better
  c = distx(data, east, west) + TINY
  x = lambda r: (d(east, r)**2 + c*c - d(west, r)**2) / (2*c)
  kept = sorted(rows, key=x)[int((1-the.keep)*len(rows)):]
  for r in unseen(kept, done)[:the.grow]:
    if len(done) < the.budget: y(r)                 # label grow more
  return active1(data, kept, y)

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
    rows = shuffle(data.rows)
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
