#!/usr/bin/env python3 -B
"""gen.py: regenerate far_ezr.csv, far_bc.png, ezr_bc.png, far_growkeep.png.

Reuses far.py + ezr internals for ONE holdout rep. 8-worker Pool.
  python3 -B gen.py csv        -> far_ezr.csv
  python3 -B gen.py farbc      -> far_bc.png   (check x budget)
  python3 -B gen.py ezrbc      -> ezr_bc.png
  python3 -B gen.py growkeep   -> far_growkeep.png (grow x keep)
"""
import sys, os, glob, random, multiprocessing as mp
sys.path[:0] = [os.path.expanduser("~/gists/nuff"),
                os.path.expanduser("~/gists/ezr")]
import far as F                                   # noqa: E402
import ezr as E                                   # noqa: E402
from nuff import (same, disty, tree, treeOnce,     # noqa: E402
                  walk, fftPredict)

FILES = sorted(glob.glob(os.path.expanduser("~/gists/optimiz/*.csv")))
NTRIAL = 100_000
JOBS = 8
F.the.leaf = 3                       # module-level: survives spawn re-import
E.the.learn.start, E.the.learn.leaf = 8, 3

# ---- one holdout rep, each learner ----------------------------
def far_rep(data, win, check, budget, grow=4, keep=.66):
  F.the.check, F.the.budget, F.the.grow, F.the.keep = check, budget, grow, keep
  rows = [tuple(r) for r in F.some(data.rows, F.the.cap)]
  h = len(rows)//2
  d, hold = F.clone(data, rows[:h]), rows[h:]
  t = F.tree(d, F.landscape(d))
  best = F.pick(hold, lambda r: F.treePredict(t, r), data)
  return win(best)

def _fftLeaves(t):
  while t.at is not None:
    yield t.left; t = t.right
  yield t

def _bestFFT(fan, guard=3):
  def lo(f):
    ms = [lf.mu for lf in _fftLeaves(f) if lf.n >= guard]
    return min(ms) if ms else 1e32
  return min((f for _, f in fan), key=lo)

def ifan_rep(data, win, check, budget):
  "Like far_rep but sort the holdout with the selected ifan FFT."
  F.the.check, F.the.budget = check, budget
  rows = [tuple(r) for r in F.some(data.rows, F.the.cap)]
  h = len(rows)//2
  d, hold = F.clone(data, rows[:h]), rows[h:]
  y = F.memo(lambda r: disty(d, r))
  lab = F.landscape(d)
  fan = walk(tree(d, lab, y, leaf=1, maxDepth=4,
                  pick=treeOnce(d, lab, y, 1, 4)))
  fi = _bestFFT(list(fan))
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

# ---- far_ezr.csv ----------------------------------------------
def csv_one(f):
  random.seed(F.the.seed)
  data = F.Data(F.csv(f)); fwin = F.wins(data)
  data2 = E.Data(E.csv(f)); ewin = E.wins(data2)
  fa = [far_rep(data, fwin, 5, 50) for _ in range(20)]
  ez = [ezr_rep(data2, ewin, 5, 50) for _ in range(20)]
  fmu, emu = sum(fa)/20, sum(ez)/20
  delta = 0 if same(ez, fa, cliff=0.35) else round(emu - fmu)
  return delta, round(emu), round(fmu), os.path.basename(f)[:-4]

def shorten(names):                  # strip category prefix, keep unique
  pref = ("binary_config_","config_","hpo_","systems_","sales_",
          "financial_","behavior_data_","health_data_","process_",
          "misc_","rl_","test_")
  def strip(n):
    for p in pref:
      if n.startswith(p): return n[len(p):]
    return n
  base = {n: strip(n) for n in names}
  seen = {}
  for n, b in base.items(): seen.setdefault(b, []).append(n)
  out = {}
  for n, b in base.items():
    out[n] = b if len(seen[b]) == 1 else n        # collide -> keep full
  return out

def gen_csv():
  rows = mp.Pool(JOBS).map(csv_one, FILES)
  short = shorten([r[3] for r in rows])
  rows = [(d, e, fa, short[n]) for d, e, fa, n in rows]
  rows.sort(key=lambda r: r[0])
  out = os.path.expanduser("~/gists/sand-box/far_ezr.csv")
  with open(out, "w") as fp:
    fp.write("delta,ezr_mu,far_mu,name\n")
    for d, e, fa, n in rows: fp.write(f"{d},{e},{fa},{n}\n")
  print("wrote", out, len(rows), "rows")

# ---- heatmaps -------------------------------------------------
def heat_batch(arg):
  kind, n, seed = arg
  rng = random.Random(seed)
  cache = {}
  acc = {}                                         # (xi,yi) -> [sum,count]
  for i in range(n):
    f = rng.choice(FILES)
    if f not in cache:
      d = (E if kind == "ezr" else F).Data(
          (E if kind == "ezr" else F).csv(f))
      cache[f] = (d, (E if kind == "ezr" else F).wins(d))
    data, win = cache[f]
    if kind == "growkeep":
      grow = rng.randint(1, 10); keep = rng.uniform(.50, .95)
      try: w = far_rep(data, win, 5, 50, grow, keep)
      except Exception: continue
      xi, yi = grow-1, min(8, int((keep-.50)/.05))
    else:
      check = rng.randint(1, 10); budget = rng.randint(10, 200)
      rep = {"ezr": ezr_rep, "ifan": ifan_rep}.get(kind, far_rep)
      try: w = rep(data, win, check, budget)
      except Exception: continue
      xi, yi = check-1, min(18, (budget-10)//10)
    s = acc.setdefault((xi, yi), [0.0, 0]); s[0] += w; s[1] += 1
  return acc

def gen_heat(kind, out, title, xlab, ylab, extent, nx, ny):
  import time; t0 = time.time()
  n = int(sys.argv[2]) if len(sys.argv) > 2 else NTRIAL
  per = n // JOBS
  print(f"{kind}: {n} trials on {JOBS} workers ...", flush=True)
  parts = mp.Pool(JOBS).map(
      heat_batch, [(kind, per, s) for s in range(JOBS)])
  print(f"  trials done in {time.time()-t0:.0f}s", flush=True)
  import numpy as np
  tot = np.zeros((ny, nx)); cnt = np.zeros((ny, nx))
  for acc in parts:
    for (xi, yi), (s, c) in acc.items():
      tot[yi, xi] += s; cnt[yi, xi] += c
  grid = np.where(cnt > 0, tot/np.maximum(cnt, 1), np.nan)
  import matplotlib; matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(figsize=(7, 6))
  im = ax.imshow(grid, cmap="RdYlGn", origin="lower", aspect="auto",
                 vmin=40, vmax=90, extent=extent)
  xs = np.linspace(extent[0], extent[1], nx)
  ys = np.linspace(extent[2], extent[3], ny)
  cs = ax.contour(xs, ys, grid, levels=[50,60,70,80,85], colors="k",
                  linewidths=.6)
  ax.clabel(cs, inline=True, fontsize=8)
  star = (4, .66) if kind == "growkeep" else (5, 50)
  ax.plot(*star, "*", color="black", markersize=16)
  ax.set(title=title, xlabel=xlab, ylabel=ylab)
  fig.colorbar(im, label="mean best-win")
  fig.savefig(os.path.expanduser(out), dpi=120, bbox_inches="tight")
  print("wrote", out)

if __name__ == "__main__":
  F.the.leaf = 3
  cmd = sys.argv[1] if sys.argv[1:] else "csv"
  if cmd == "csv": gen_csv()
  elif cmd == "farbc":
    gen_heat("far", "~/gists/sand-box/far_bc.png",
             "far: mean best-win, grow=4 keep=.66 leaf=3",
             "check", "budget", [0.5,10.5,10,200], 10, 19)
  elif cmd == "ezrbc":
    gen_heat("ezr", "~/gists/sand-box/ezr_bc.png",
             "ezr: mean best-win, start=8 leaf=3",
             "check", "budget", [0.5,10.5,10,200], 10, 19)
  elif cmd == "growkeep":
    gen_heat("growkeep", "~/gists/sand-box/far_growkeep.png",
             "far: mean best-win, check=5 budget=50 leaf=3",
             "grow", "keep", [0.5,10.5,.50,.95], 10, 9)
  elif cmd == "bcifan":
    gen_heat("ifan", "~/gists/sand-box/far_bc_ifan.png",
             "far+ifan FFT: mean best-win, grow=4 keep=.66",
             "check", "budget", [0.5,10.5,10,200], 10, 19)
