#!/usr/bin/env python3 -B
"""far_trees.py: 2 sorters on the SAME acquired labels.

Each rep: `landscape` (far) acquires labels; sort the held-out half
two ways -- a full binary tree (natural depth), and the best dfan FFT
(depth-D fan, via nuff.dfan) -- top-check, best, win. `top_tier` marks
the tie ("!" else "_"). CSV line: num,!|_ per sorter (nuff, dfan), name.

 eg: python3 -B far_trees.py -file ../optimiz/auto93.csv   (needs ../nuff)
     python3 -B far_trees.py --dfan -file ...   (show the dfan FFT)
"""
import sys, random
import far as F
from nuff import (Data, csv, disty, tree, dfan, treePredict,
                  top_tier, say, BIG)

the = F.the
D, LFFT, LPLAIN = 4, 1, 3       # fft depth, fft leaf, plain-tree leaf

def sorters(d, lab, y):
  "2 predict fns over the same labels: full tree, dfan FFT."
  full = tree(d, lab, y, leaf=LPLAIN)
  fft  = dfan(tree(d, lab, y, leaf=LFFT, maxDepth=D))
  return [lambda r: treePredict(full, r),
          lambda r: treePredict(fft, r)]

def holdoutN(data, n=2):
  win, W = F.wins(data), [[] for _ in range(n)]
  for _ in range(the.repeats):
    rows = [tuple(r) for r in F.some(data.rows, the.cap)]
    h = len(rows)//2
    d, hold = F.clone(data, rows[:h]), rows[h:]
    y = F.memo(lambda r: disty(d, r))
    lab = F.landscape(d)
    for i, s in enumerate(sorters(d, lab, y)):
      W[i].append(win(F.pick(hold, s, data)))
  mu = [round(sum(w)/len(w)) for w in W]
  tier = top_tier({i: [-x for x in W[i]] for i in range(n)})  # hi=best
  return mu, ["!" if i in tier else "_" for i in range(n)]

def fftShow(data, t):
  "Print an FFT as a decision-list; return its depth (cue count)."
  d = 0
  while t.at is not None:
    nm = data.names[t.at]
    if   t.lo == t.hi: c = f"{nm} {'==' if t.yes else '!='} {say(t.lo)}"
    elif t.lo == -BIG: c = f"{nm} {'<=' if t.yes else '>'} {say(t.hi)}"
    else:              c = f"{nm} {'>=' if t.yes else '<'} {say(t.lo)}"
    print(f"  if {c:24} then d2h {t.left.mu:.2f} n={t.left.n}")
    t = t.right; d += 1
  print(f"  {'(else)':27}  d2h {t.mu:.2f} n={t.n}")
  return d

def dfanShow():
  "Acquire once; show the selected dfan FFT + depth."
  data = Data(csv(the.file))
  rows = [tuple(r) for r in F.some(data.rows, the.cap)]
  d = F.clone(data, rows[:len(rows)//2])
  y = F.memo(lambda r: disty(d, r))
  fft = dfan(tree(d, F.landscape(d), y, leaf=LFFT, maxDepth=D))
  print(f"# {the.file.split('/')[-1][:-4]}")
  print(f"# depth {fftShow(d, fft)}")

def main():
  if "--dfan" in sys.argv: return dfanShow()
  mu, mark = holdoutN(Data(csv(the.file)))
  cells = [str(v) for pair in zip(mu, mark) for v in pair]
  print(",".join(cells) + "," + the.file.split("/")[-1][:-4])

if __name__ == "__main__":
  for f, v in zip(sys.argv, sys.argv[1:]):
    if f[:1] == "-" and (k := f[1:]) in vars(the):
      old = getattr(the, k)
      setattr(the, k, v if isinstance(old, str) else type(old)(v))
  random.seed(the.seed)
  main()
