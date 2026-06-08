#!/usr/bin/env python3 -B
"""fft.py: fast-frugal multi-objective tree.
(c) 2025 T. Menzies, MIT. needs lib.py.

No cut search: split each numeric at its mean (x<=mu),
each sym by value; score a bin by mean d2h. A tree is a
frugal CHAIN: take the best (or worst) bin as a leaf,
recurse on the rest. Keep the chain of least error.

Options:
 -s seed     seed=1234567891
 -p dist exp  p=2
 -d depth     depth=4
 -R Round     Round=2
 -f file      file=/Users/timm/gits/moot/optimize/misc/auto93.csv
"""
from lib import *
opts(__doc__)

def cuts(data, rows, y):         # (mu, at, lo, hi, leaf)
  out = []
  for at in data.x:
    c, ys = data.cols[at], {}
    for r in rows:
      if (v := r[at]) == "?": continue
      k = v if symp(c) else v <= c[1]      # sym val | x<=mu
      ys[k] = add(ys.get(k, (0,0,0)), y(r))
    for k, s in ys.items():
      lo, hi = ((k, k) if symp(c) else
                (-BIG, c[1]) if k else (c[1], BIG))
      out.append((s[1], at, lo, hi, s))
  return out

def statOf(rows, y):             # leaf: (n,mu,m2) of y
  s = (0, 0, 0)
  for r in rows: s = add(s, y(r))
  return s

def kids(rows, at, lo, hi):      # split rows on a condition
  yes, no = [], []
  for r in rows:
    v = r[at]
    (yes if v=="?" or lo <= v <= hi else no).append(r)
  return yes, no

def grow(data, y, root, d):      # yield candidate chains
  sub = False
  cs  = sorted(cuts(data, data.rows, y)) if d<=the.depth else []
  if cs:
    for how, (_, at, lo, hi, leaf) in enumerate((cs[-1], cs[0])):
      yes, no = kids(data.rows, at, lo, hi)
      if len(yes) > len(root.rows)**.33 and no:
        for right in grow(clone(data, no), y, root, d+1):
          sub = True
          yield o(at=at, lo=lo, hi=hi, left=leaf,
                  bias=how, right=right)
  if not sub:
    yield statOf(data.rows, y)

def predict(t, row):             # walk chain to a leaf mu
  while not isinstance(t, tuple):
    v = row[t.at]
    t = t.left if v=="?" or t.lo <= v <= t.hi else t.right
  return t[1]

def tune(cands, rows, y):        # chain of least mean error
  err = lambda t: sum(abs(y(r)-predict(t,r))
                      for r in rows)/len(rows)
  return min(cands, key=err)

def show(data, t):
  if isinstance(t, tuple):
    print("%-33s leaf  d2h %.2f n=%d" % ("", t[1], t[0]))
    return
  nm = data.names[t.at]
  if   t.lo == t.hi: c = f"{nm} == {t.lo}"
  elif t.lo == -BIG: c = f"{nm} <= {qty(t.hi)}"
  else:              c = f"{nm} >= {qty(t.lo)}"
  L = t.left
  print("if %-30s then d2h %.2f n=%d" % (c, L[1], L[0]))
  show(data, t.right)

if __name__ == "__main__":
  random.seed(the.seed)
  data = Data(csv(the.file))
  y    = lambda r: disty(data, r)
  show(data, tune(list(grow(data, y, data, 1)), data.rows, y))
