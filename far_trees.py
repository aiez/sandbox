#!/usr/bin/env python3 -B
"""far_trees.py: 3 sorters on the SAME acquired labels.

Each rep: `landscape` (far) acquires labels; then sort the held-out
half three ways -- a plain binary tree (natural depth), a dfan FFT
(per-node cuts, depth 4), an ifan FFT (oblivious cuts) -- top-check,
best, win. `top_tier` marks which sorters tie for best ("!", else
"_"). One CSV line: num,!|_ per sorter (nuff,dfan,ifan), then name.

 eg: python3 -B far_trees.py -file ../optimiz/auto93.csv  (needs ../nuff)
"""
import sys, random
import far as F
from nuff import (Data, csv, disty, tree, treeOnce, walk,
                  treePredict, fftPredict, top_tier)

the = F.the
D, LFFT, LPLAIN, GUARD = 4, 1, 3, 3      # fft depth, fft/plain leaf, support

def fftLeaves(t):
  "The exit leaves (one per level) + the final leaf of an FFT."
  while t.at is not None:
    yield t.left; t = t.right
  yield t

def bestFFT(fan):
  "Pick the FFT with the lowest leaf-mu (over leaves with n>=GUARD)."
  def lo(f):
    ms = [lf.mu for lf in fftLeaves(f) if lf.n >= GUARD]
    return min(ms) if ms else 1e32
  return min((f for _, f in fan), key=lo)

def sorters(d, lab, y):
  "3 predict fns over the same labels: plain, dfan FFT, ifan FFT."
  t1 = tree(d, lab, y, leaf=LPLAIN)
  fd = bestFFT(list(walk(tree(d, lab, y, leaf=LFFT, maxDepth=D))))
  fi = bestFFT(list(walk(tree(d, lab, y, leaf=LFFT, maxDepth=D,
                              pick=treeOnce(d, y, LFFT, D)))))
  return [lambda r: treePredict(t1, r),
          lambda r: fftPredict(fd, r),
          lambda r: fftPredict(fi, r)]

def holdout3(data):
  win, W = F.wins(data), [[], [], []]
  for _ in range(the.repeats):
    rows = [tuple(r) for r in F.some(data.rows, the.cap)]
    h = len(rows)//2
    d, hold = F.clone(data, rows[:h]), rows[h:]
    y = F.memo(lambda r: disty(d, r))
    lab = F.landscape(d)
    for i, s in enumerate(sorters(d, lab, y)):
      W[i].append(win(F.pick(hold, s, data)))
  mu = [round(sum(w)/len(w)) for w in W]
  tier = top_tier({i: [-x for x in W[i]] for i in range(3)})  # hi win=best
  return mu, ["!" if i in tier else "_" for i in range(3)]

def main():
  mu, mark = holdout3(Data(csv(the.file)))
  cells = [str(v) for pair in zip(mu, mark) for v in pair]
  print(",".join(cells) + "," + the.file.split("/")[-1][:-4])

if __name__ == "__main__":
  for f, v in zip(sys.argv, sys.argv[1:]):
    if f[:1] == "-" and (k := f[1:]) in vars(the):
      old = getattr(the, k)
      setattr(the, k, v if isinstance(old, str) else type(old)(v))
  random.seed(the.seed)
  main()
