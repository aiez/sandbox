#!/usr/bin/env python3 -B
"""tree.py: a generic min-variance binary tree on nuff columns.

A companion to nuff: groups each x-column by value, scores cuts by
child distance-variance, splits on the best.

  treeCuts(data,rows,y)   yield candidate (score,at,lo,hi,yes,no)
  treeCut(data,rows,y)    the best cut (whole tuple), or None
  tree(data)              build the binary tree (yes/no kids)
  treePredict(t,row)      leaf mean for a row
  treeShow(data,t)        print it

Library-style (no global `the`): `leaf`, `maxDepth` ride as kwargs.
A Sym is a {value:count} dict, a Num a (n,mu,m2) tuple.

 eg: python3 -B tree.py ../optimiz/auto93.csv   (needs ../nuff)
"""
from nuff import o, Num, Sym, add, mix, isa, BIG, Data, csv, disty

def has(v, lo, hi): return v == "?" or lo <= v <= hi

def treeCuts(data, rows, y):
  "Yield (score, at, lo, hi, yes-Num, no-Num); mu_ = expecteds."
  ys = [y(r) for r in rows]
  for at in data.x:
    sym, grp, tot = isa(data.cols[at], Sym), {}, Num()
    for r, z in zip(rows, ys):
      if (v := r[at]) != "?":
        grp[v], tot = add(grp.get(v) or Num(), z), add(tot, z)
    yes, keys = Num(), (list(grp) if sym else sorted(grp)[:-1])
    for v in keys:                                   # one yield
      yes = grp[v] if sym else mix(yes, grp[v])      # group vs prefix
      no  = mix(tot, yes, -1)
      yield yes[2] + no[2], at, (v if sym else -BIG), v, yes, no

def treeCut(data, rows, y, leaf=3):
  "The lowest-variance cut (whole tuple), or None."
  ok = (c for c in treeCuts(data, rows, y) if c[4][0] >= leaf)
  return min(ok, key=lambda c: c[0], default=None)

def tree(data, rows=None, y=None, leaf=3, lvl=0, maxDepth=12):
  "Build a min-variance binary tree; leaves carry the disty mean."
  rows = data.rows if rows is None else rows
  y = y or (lambda r: disty(data, r))
  ys = [y(r) for r in rows]
  t = o(at=None, mu=sum(ys)/len(ys), n=len(rows))
  if len(rows) >= 2*leaf and lvl < maxDepth and \
     (cut := treeCut(data, rows, y, leaf)):
    at, lo, hi = cut[1:4]
    yes, no = [], []
    for r in rows:                                   # one pass
      (yes if has(r[at], lo, hi) else no).append(r)
    if len(yes) >= leaf and len(no) >= leaf:
      t.at, t.lo, t.hi = at, lo, hi
      t.left  = tree(data, yes, y, leaf, lvl+1, maxDepth)
      t.right = tree(data, no,  y, leaf, lvl+1, maxDepth)
  return t

def treePredict(t, row):
  "Walk to a leaf; return its mean."
  while t.at is not None:
    t = t.left if has(row[t.at], t.lo, t.hi) else t.right
  return t.mu

def treeShow(data, t, lvl=0, tag=""):
  "Print the tree, yes/no branches indented."
  pad = "|  " * lvl
  if t.at is None:
    print(f"{pad}{tag}d2h {t.mu:.3f}  n={t.n}"); return
  nm = data.names[t.at]
  c = (f"{nm} == {t.lo}" if t.lo == t.hi
       else f"{nm} <= {round(t.hi, 2)}")
  print(f"{pad}{tag}{c} ?   (n={t.n} d2h {t.mu:.3f})")
  treeShow(data, t.left,  lvl+1, "yes  ")
  treeShow(data, t.right, lvl+1, "no   ")

if __name__ == "__main__":
  import sys, random
  random.seed(1)
  f = sys.argv[1] if len(sys.argv) > 1 else "../optimiz/auto93.csv"
  rows = list(csv(f))
  d = Data([rows[0]] + random.choices(rows[1:], k=50))
  print(f"# {f}")
  treeShow(d, tree(d))
