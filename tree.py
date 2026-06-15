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
from nuff import o, Num, Sym, add, mix, isa, BIG, Data, csv, disty, say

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
  t = o(at=None, mu=sum(ys)/len(ys), n=len(rows), rows=rows)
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

def treeCue(data, t):
  "The split label, e.g. 'Clndrs <= 5' or 'origin == 2'."
  nm = data.names[t.at]
  return (f"{nm} == {say(t.lo)}" if t.lo == t.hi
          else f"{nm} <= {say(t.hi)}")

def dot(x):
  "d2h at 2 places, no leading zero: 0.332 -> .33"
  s = say(round(x, 2))
  return s[1:] if s[:2] == "0." else s

def ymean(data, rows, at):
  "Mean (Num) or mode (Sym) of goal col `at` over rows, via say."
  xs = [r[at] for r in rows if r[at] != "?"]
  if not xs: return "?"
  return say(max(set(xs), key=xs.count) if isa(data.cols[at], Sym)
             else sum(xs)/len(xs))

def treeRows(data, t, best, worst, out, lvl=0, tag=""):
  "Flatten the tree to [mark, d2h, n, goal-means..., tree-text]."
  mark = "+" if t.at is None and t.mu == best else \
         "-" if t.at is None and t.mu == worst else ""
  txt = "|  "*lvl + tag + ("leaf" if t.at is None
                           else treeCue(data, t) + " ?")
  out += [[mark, dot(t.mu), say(t.n)]
          + [ymean(data, t.rows, a) for a in data.y] + [txt]]
  if t.at is not None:
    treeRows(data, t.left,  best, worst, out, lvl+1, "yes ")
    treeRows(data, t.right, best, worst, out, lvl+1, "no  ")

def treeShow(data, t):
  "+/- best/worst leaf, d2h, n, goal means, then the tree."
  mus = []
  def leaves(t):
    if t.at is None: mus.append(t.mu)
    else: leaves(t.left); leaves(t.right)
  leaves(t)
  head = ["", "d2h", "n"] + [data.names[a] for a in data.y] + ["tree"]
  out = [head]
  treeRows(data, t, min(mus), max(mus), out)
  just = ">" * (len(head)-1) + "<"           # numbers right, tree left
  wide = [max(len(r[c]) for r in out) for c in range(len(just))]
  for r in out:
    print(" ".join((s.rjust(wide[c]) if just[c] == ">"
                    else s.ljust(wide[c])) for c, s in enumerate(r)))

if __name__ == "__main__":
  import sys, random
  random.seed(1)
  f = sys.argv[1] if len(sys.argv) > 1 else "../optimiz/auto93.csv"
  rows = list(csv(f))
  d = Data([rows[0]] + random.choices(rows[1:], k=50))
  print(f"# {f}")
  treeShow(d, tree(d))
