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
                  shuffle, some, tree, treePredict)

the = o(seed=1234567891, grow=4, keep=0.66, budget=50, cap=1024,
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
def seen(rows, done): return [r for r in rows if id(r) in done]

def unseen(rows, done, k):
  "Up to k rows not yet in done (stops early once k are found)."
  out = []
  for r in rows:
    if id(r) not in done:
      out.append(r)
      if len(out) >= k: break
  return out

def poles(data, rows):
  "FastMap ~farthest pair in O(2N): far from any, then far from a."
  far = lambda r: max(rows, key=lambda z: distx(data, z, r))
  a = far(rows[0])
  return a, far(a)

def active(data):
  "Each level: eval grow, then poles -> project -> keep best 2/3."
  d = lambda r1, r2: distx(data, r1, r2)
  y = memo(lambda r: disty(data, r))
  rows = shuffle(data.rows)
  while len(y.cache) < the.budget - the.grow:
    for r in unseen(rows, y.cache, the.grow): y(r)    # eval grow
    here = seen(rows, y.cache)
    if len(rows) < 2*the.leaf or len(here) < 2: break  # region/poles
    east, west = poles(data, here)
    if y(east) < y(west): east, west = west, east     # west = better
    c = d(east, west) + TINY
    x = lambda r: (d(east, r)**2 + c*c - d(west, r)**2) / (2*c)
    rows = sorted(rows, key=x)[int((1-the.keep)*len(rows)):]
  return seen(data.rows, y.cache)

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
    rows = some(data.rows, the.cap)            # cap working set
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
