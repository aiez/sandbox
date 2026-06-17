#!/usr/bin/env python3 -B
"""gen.py: regenerate far_ezr.csv + the *_bc / growkeep heatmaps.

No multiprocessing -- parallelize with xargs (see Makefile `bc-*`).
  one csv row : python3 -B gen.py csv1 FILE        -> "delta,ezr,far,name"
  assemble    : python3 -B gen.py csvjoin < rows   -> far_ezr.csv
  trial batch : python3 -B gen.py trials KIND N S  -> "xi yi win" lines
  plot        : python3 -B gen.py plot KIND < lines-> KIND's png
KIND in far|ezr|ifan|dfan (check x budget) | growkeep (grow x keep).
"""
import sys, os, glob, random
sys.path[:0] = [os.path.expanduser("~/gists/nuff"),
                os.path.expanduser("~/gists/ezr")]
import far as F                                   # noqa: E402
import ezr as E                                   # noqa: E402
from nuff import (same, disty, tree, treeOnce,     # noqa: E402
                  walk, fftPredict)

FILES = sorted(glob.glob(os.path.expanduser("~/gists/optimiz/*.csv")))
F.the.leaf = 3
E.the.learn.start, E.the.learn.leaf = 8, 3

HEAT = {  # out, title, xlab, ylab, extent, nx, ny, star
 "far":  ("far_bc.png", "far: mean best-win, grow=4 keep=.66 leaf=3",
          "check", "budget", (.5,10.5,10,200), 10, 19, (5,50)),
 "ezr":  ("ezr_bc.png", "ezr: mean best-win, start=8 leaf=3",
          "check", "budget", (.5,10.5,10,200), 10, 19, (5,50)),
 "ifan": ("far_bc_ifan.png", "far+ifan FFT: mean best-win, grow=4 keep=.66",
          "check", "budget", (.5,10.5,10,200), 10, 19, (5,50)),
 "dfan": ("far_bc_dfan.png", "far+dfan FFT: mean best-win, grow=4 keep=.66",
          "check", "budget", (.5,10.5,10,200), 10, 19, (5,50)),
 "growkeep": ("far_growkeep.png", "far: mean best-win, check=5 budget=50",
          "grow", "keep", (.5,10.5,.50,.95), 10, 9, (4,.66))}

# ---- one holdout rep per learner ------------------------------
def far_rep(data, win, check, budget, grow=4, keep=.66):
  F.the.check, F.the.budget, F.the.grow, F.the.keep = check, budget, grow, keep
  rows = [tuple(r) for r in F.some(data.rows, F.the.cap)]
  h = len(rows)//2
  d, hold = F.clone(data, rows[:h]), rows[h:]
  t = F.tree(d, F.landscape(d))
  return win(F.pick(hold, lambda r: F.treePredict(t, r), data))

def _leaves(t):
  while t.at is not None:
    yield t.left; t = t.right
  yield t

def _best(fan, guard=3):
  def lo(f):
    ms = [lf.mu for lf in _leaves(f) if lf.n >= guard]
    return min(ms) if ms else 1e32
  return min((f for _, f in fan), key=lo)

def fft_rep(data, win, check, budget, ifan):
  "Sort the holdout with the selected FFT (ifan or dfan)."
  F.the.check, F.the.budget = check, budget
  rows = [tuple(r) for r in F.some(data.rows, F.the.cap)]
  h = len(rows)//2
  d, hold = F.clone(data, rows[:h]), rows[h:]
  y = F.memo(lambda r: disty(d, r))
  lab = F.landscape(d)
  pick = treeOnce(d, lab, y, 1, 4) if ifan else None
  fi = _best(list(walk(tree(d, lab, y, leaf=1, maxDepth=4, pick=pick))))
  return win(F.pick(hold, lambda r: fftPredict(fi, r), data))

def ezr_rep(data, win, check, budget):
  E.the.learn.check, E.the.learn.budget = check, budget
  rows = data.rows[:]; E.shuffle(rows)
  half = len(rows)//2
  train, hold = rows[:half], rows[half:]
  lab = E.acquire(E.clone(data, train))
  tr = E.treeGrow(lab, lab.rows)
  ranked = sorted(hold, key=lambda r: E.treeLeaf(tr, r).ynum.mu)
  best = min(ranked[:E.the.learn.check], key=lambda r: E.disty(data, r))
  return win(best)

# ---- far_ezr.csv (xargs over files) ---------------------------
def csv1(f):
  random.seed(F.the.seed)
  d = F.Data(F.csv(f));  fwin = F.wins(d)
  d2 = E.Data(E.csv(f)); ewin = E.wins(d2)
  fa = [far_rep(d, fwin, 5, 50) for _ in range(20)]
  ez = [ezr_rep(d2, ewin, 5, 50) for _ in range(20)]
  delta = 0 if same(ez, fa, cliff=0.35) else round(sum(ez)/20-sum(fa)/20)
  print(f"{delta},{round(sum(ez)/20)},{round(sum(fa)/20)},"
        f"{os.path.basename(f)[:-4]}")

def csvjoin():
  rows = [ln.strip().split(",") for ln in sys.stdin if ln.strip()]
  rows.sort(key=lambda r: int(r[0]))
  out = os.path.expanduser("~/gists/sand-box/far_ezr.csv")
  with open(out, "w") as fp:
    fp.write("delta,ezr_mu,far_mu,name\n")
    for r in rows: fp.write(",".join(r) + "\n")
  print("wrote", out, len(rows), "rows")

# ---- heatmaps (xargs: trials -> plot) -------------------------
def trials(kind, n, seed):
  rng = random.Random(seed); cache = {}
  for _ in range(n):
    f = rng.choice(FILES)
    if f not in cache:
      mod = E if kind == "ezr" else F
      d = mod.Data(mod.csv(f)); cache[f] = (d, mod.wins(d))
    data, win = cache[f]
    try:
      if kind == "growkeep":
        g = rng.randint(1, 10); k = rng.uniform(.50, .95)
        w, xi, yi = far_rep(data, win, 5, 50, g, k), g-1, min(8, int((k-.5)/.05))
      else:
        ch = rng.randint(1, 10); bu = rng.randint(10, 200)
        w = (ezr_rep(data, win, ch, bu) if kind == "ezr"
             else fft_rep(data, win, ch, bu, kind == "ifan")
             if kind in ("ifan", "dfan") else far_rep(data, win, ch, bu))
        xi, yi = ch-1, min(18, (bu-10)//10)
    except Exception: continue
    print(xi, yi, round(w, 3))

def plot(kind):
  import numpy as np
  out, title, xlab, ylab, ext, nx, ny, star = HEAT[kind]
  tot, cnt = np.zeros((ny, nx)), np.zeros((ny, nx))
  for ln in sys.stdin:
    p = ln.split()
    if len(p) != 3: continue                      # skip xargs-interleaved
    try: xi, yi, w = int(p[0]), int(p[1]), float(p[2])
    except ValueError: continue
    if 0 <= xi < nx and 0 <= yi < ny:
      tot[yi, xi] += w; cnt[yi, xi] += 1
  grid = np.where(cnt > 0, tot/np.maximum(cnt, 1), np.nan)
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(figsize=(7, 6))
  im = ax.imshow(grid, cmap="RdYlGn", origin="lower", aspect="auto",
                 vmin=40, vmax=90, extent=ext)
  xs = np.linspace(ext[0], ext[1], nx); ys = np.linspace(ext[2], ext[3], ny)
  cs = ax.contour(xs, ys, grid, levels=[50,60,70,80,85], colors="k",
                  linewidths=.6)
  ax.clabel(cs, inline=True, fontsize=8)
  ax.plot(*star, "*", color="black", markersize=16)
  ax.set(title=title, xlabel=xlab, ylabel=ylab)
  fig.colorbar(im, label="mean best-win")
  p = os.path.expanduser("~/gists/sand-box/" + out)
  fig.savefig(p, dpi=120, bbox_inches="tight"); print("wrote", p)

if __name__ == "__main__":
  cmd, rest = sys.argv[1], sys.argv[2:]
  if   cmd == "csv1":    csv1(rest[0])
  elif cmd == "csvjoin": csvjoin()
  elif cmd == "trials":  trials(rest[0], int(rest[1]), int(rest[2]))
  elif cmd == "plot":    plot(rest[0])
