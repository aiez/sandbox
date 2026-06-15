#!/usr/bin/env python3 -B
"""tree.py: a generic min-variance binary tree on nuff columns.

A companion to nuff: bins each x-column, scores cuts by child
distance-variance, splits on the best.

  tree2cut(data,rows,y)     yield candidate (score,at,lo,hi,bin)
  tree2cuts(data,rows,y)    the best cut (at,lo,hi), or None
  tree2(data,rows,y)        build the binary tree (yes/no kids)
  tree2predict(t,row)       leaf mean for a row
  tree2show(data,t)         print it

Library-style (no global `the`): `leaf`, `bins` ride as kwargs.
A Sym is a {value:count} dict, a Num a (n,mu,m2) tuple.
"""
from nuff import o, Num, Sym, norm, add, mix, isa

BIG = 1e32

def has(v, lo, hi): return v == "?" or lo <= v <= hi

def tree2cut(data, rows, y, bins=7):
  "Yield (score, at, lo, hi, bin-Num) candidate splits."
  ys = [y(r) for r in rows]
  for at in data.x:
    col, tot, bin, hi = data.cols[at], Num(), {}, {}
    for r, z in zip(rows, ys):
      if (v := r[at]) == "?": continue
      k = v if isa(col, Sym) else int(bins * norm(col, v))
      bin[k] = add(bin.get(k) or Num(), z)
      tot, hi[k] = add(tot, z), (v if isa(col, Sym)
                                 else max(hi.get(k, -BIG), v))
    sym, left = isa(col, Sym), Num()
    for k in (bin if sym else sorted(bin)[:-1]):     # one yield
      left = bin[k] if sym else mix(left, bin[k])
      lo = hi[k] if sym else -BIG
      yield left[2] + mix(tot, left, -1)[2], at, lo, hi[k], left

def tree2cuts(data, rows, y, leaf=3, bins=7):
  "The lowest-variance cut whose bin holds >= leaf rows, or None."
  ok = (c for c in tree2cut(data, rows, y, bins) if c[4][0] >= leaf)
  return (best := min(ok, key=lambda c: c[0], default=None)) and \
         best[1:4]

def tree2(data, rows, y, leaf=3, bins=7, lvl=0):
  "Build a min-variance binary tree; leaves carry the disty mean."
  ys = [y(r) for r in rows]
  t = o(at=None, mu=sum(ys)/len(ys), n=len(rows))
  if len(rows) >= 2*leaf and lvl < 12 and \
     (cut := tree2cuts(data, rows, y, leaf, bins)):
    at, lo, hi = cut
    yes, no = [], []
    for r in rows:                                   # one pass
      (yes if has(r[at], lo, hi) else no).append(r)
    if len(yes) >= leaf and len(no) >= leaf:
      t.at, t.lo, t.hi = at, lo, hi
      t.left  = tree2(data, yes, y, leaf, bins, lvl+1)
      t.right = tree2(data, no,  y, leaf, bins, lvl+1)
  return t

def tree2predict(t, row):
  "Walk to a leaf; return its mean."
  while t.at is not None:
    t = t.left if has(row[t.at], t.lo, t.hi) else t.right
  return t.mu

def tree2show(data, t, lvl=0, tag=""):
  "Print the tree, yes/no branches indented."
  pad = "|  " * lvl
  if t.at is None:
    print(f"{pad}{tag}d2h {t.mu:.3f}  n={t.n}"); return
  nm = data.names[t.at]
  c = (f"{nm} == {t.lo}" if t.lo == t.hi
       else f"{nm} <= {round(t.hi, 2)}")
  print(f"{pad}{tag}{c} ?   (n={t.n} d2h {t.mu:.3f})")
  tree2show(data, t.left,  lvl+1, "yes  ")
  tree2show(data, t.right, lvl+1, "no   ")
