#!/usr/bin/env python3 -B
"""active.py: greedy active learner on a quantile-pruned spine.

Label `start` rows. Each level: on the region's labelled rows,
pick the best min-variance feature; keep the best `keep` fraction
of the WHOLE region by that feature (drop the worst rest as an
exit leaf); label `grow` fresh rows in what stays; repeat -- until
the region is too small or the label `budget` runs out. Keeping
75% (not a 50/50 cut) decays slowly, so the budget buys a deep
spine.

Two models: the pruning spine (elite), and a normal min-variance
tree fit on the acquired labels (standard). Scored by ezr's hold-
out win: split rows in half, sort the held-out half by the model,
check the top `check`, score the best.

Flags are `-<key> val` (see `the`); commands: --spine, --tree.
 eg: python3 -B active.py -file ../optimiz/config_SS-N.csv --spine
"""
import sys, random
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent/"nuff"))
from nuff import (o, csv, Data, clone, disty, norm, Num, Sym,
                  add, mix, isa)

the = o(seed=1234567891, bins=7, start=8, grow=4, keep=0.75,
        budget=50, check=5, leaf=3, repeats=20,
        file="../optimiz/auto93.csv")
BIG = 1e32

# ---- cuts: min-variance splits over the x-columns -------------
def memo(fn):
  c = {}
  def f(r):
    if (k := id(r)) not in c: c[k] = fn(r)
    return c[k]
  return f

def has(v, lo, hi): return v == "?" or lo <= v <= hi

def cuts(data, rows, y):
  "Yield (score, at, lo, hi, bin-Num) candidate splits."
  ys = [y(r) for r in rows]
  for at in data.x:
    col, tot, bins, hi = data.cols[at], Num(), {}, {}
    for r, z in zip(rows, ys):
      if (v := r[at]) == "?": continue
      k = v if isa(col, Sym) else int(the.bins * norm(col, v))
      bins[k] = add(bins.get(k) or Num(), z)
      tot, hi[k] = add(tot, z), (v if isa(col, Sym)
                                 else max(hi.get(k, -BIG), v))
    if isa(col, Sym):
      for k, b in bins.items():
        yield b[2] + mix(tot, b, -1)[2], at, hi[k], hi[k], b
    else:
      left = Num()
      for k in sorted(bins)[:-1]:
        left = mix(left, bins[k])
        yield left[2]+mix(tot,left,-1)[2], at, -BIG, hi[k], left

def bestCut(data, rows, y):
  "Lowest-variance cut whose bin holds >= leaf rows."
  cs = [c for c in cuts(data, rows, y) if c[4][0] >= the.leaf]
  return min(cs, key=lambda c: c[0])[1:4] if cs else None

# ---- elite: a quantile-pruned acquisition spine ---------------
def active(data):
  "Acquire labels down the kept-best region: spine + labels."
  y = memo(lambda r: disty(data, r))
  seen = set()
  def label(r): seen.add(id(r)); return y(r)
  def mu(rs):
    z = [y(r) for r in rs if id(r) in seen]
    return sum(z)/len(z) if z else BIG
  pool = data.rows[:]; random.shuffle(pool)
  for r in pool[:the.start]: label(r)
  node, spine = pool, []
  while len(seen) < the.budget and len(node) >= 2*the.leaf:
    lab = [r for r in node if id(r) in seen]
    if len(lab) < 2*the.leaf: break
    if not (cut := bestCut(data, lab, y)): break
    s, good = keepers(data, node, cut, mu)
    if len(good) < the.leaf or len(good) == len(node): break
    spine += [s]
    for r in [x for x in good if id(x) not in seen][:the.grow]:
      if len(seen) >= the.budget: break
      label(r)
    node = good
  return o(spine=spine, final=mu(node)), \
         [r for r in pool if id(r) in seen]

def keepers(data, node, cut, mu):
  "Keep best `keep` of node by the feature; leaf + kept rows."
  at, lo, hi = cut
  yes = lambda r: has(r[at], lo, hi)
  good = mu([r for r in node if yes(r)]) <= \
         mu([r for r in node if not yes(r)])
  if isa(data.cols[at], Sym):                 # keep good category
    keep = [r for r in node if yes(r) == good]
  else:                                       # keep best `keep`%
    asc = sorted((r for r in node if r[at] != "?"),
                 key=lambda r: r[at] if good else -r[at])
    keep = asc[:max(the.leaf, int(the.keep*len(node)))]
    edge = keep[-1][at]
    lo, hi, good = (-BIG, edge, 1) if good else (edge, BIG, 1)
  kept = set(map(id, keep))
  drop = [r for r in node if id(r) not in kept]
  return o(at=at, lo=lo, hi=hi, yes=good, exit=mu(drop)), keep

def elite(model, row):
  "Predicted disty: exit the spine into a leaf, else the final."
  for s in model.spine:
    if has(row[s.at], s.lo, s.hi) != s.yes: return s.exit
  return model.final

# ---- standard: a normal binary min-variance tree --------------
def grow(data, rows, y, lvl=0):
  z = [y(r) for r in rows]
  t = o(at=None, mu=sum(z)/len(z), n=len(rows))
  if len(rows) >= 2*the.leaf and lvl < 12 and \
     (cut := bestCut(data, rows, y)):
    at, lo, hi = cut
    yes = [r for r in rows if has(r[at], lo, hi)]
    no  = [r for r in rows if not has(r[at], lo, hi)]
    if len(yes) >= the.leaf and len(no) >= the.leaf:
      t.at, t.lo, t.hi = at, lo, hi
      t.left  = grow(data, yes, y, lvl+1)
      t.right = grow(data, no,  y, lvl+1)
  return t

def leafmu(t, row):
  while t.at is not None:
    t = t.left if has(row[t.at], t.lo, t.hi) else t.right
  return t.mu

# ---- hold-out win (ezr metric) --------------------------------
def wins(data):
  ys = sorted(disty(data, r) for r in data.rows)
  ten = len(ys)//10
  lo, med, sd = ys[0], ys[5*ten], (ys[9*ten]-ys[ten])/2.56
  def f(row):
    x = disty(data, row)
    if x < lo + 0.35*sd: x = lo
    return max(-100, int(100*(1-(x-lo)/(med-lo+1e-32))))
  return f

def pick(hold, score, full):
  "Sort hold by model, check top `check`, best by true disty."
  return min(sorted(hold, key=score)[:the.check],
             key=lambda r: disty(full, r))

def holdout(data):
  win, eW, sW, rW = wins(data), Num(), Num(), Num()
  for _ in range(the.repeats):
    rows = data.rows[:]; random.shuffle(rows)
    h = len(rows)//2
    d, hold = clone(data, rows[:h]), rows[h:]
    y = memo(lambda r: disty(d, r))
    model, lab = active(d)
    std = grow(d, lab, y)
    rr = d.rows[:]; random.shuffle(rr)
    rnd = grow(d, rr[:the.budget], y)
    eW = add(eW, win(pick(hold, lambda r: elite(model, r), data)))
    sW = add(sW, win(pick(hold, lambda r: leafmu(std, r), data)))
    rW = add(rW, win(pick(hold, lambda r: leafmu(rnd, r), data)))
  return eW[1], sW[1], rW[1]

# ---- printers + start-up --------------------------------------
def showSpine(data, model, lab):
  print("# elite spine: %s  (%d labels, depth %d)"
        % (the.file, len(lab), len(model.spine)))
  for s in model.spine:                       # the EXIT cue
    nm = data.names[s.at]
    if   s.lo == s.hi: c = f"{nm} {'!=' if s.yes else '=='} {s.lo}"
    elif s.lo == -BIG: c = f"{nm} > {round(s.hi, 2)}"
    else:              c = f"{nm} < {round(s.lo, 2)}"
    print("  if %-22s then d2h %.3f" % (c, s.exit))
  print("  %-25s then d2h %.3f  <- best"
        % ("(else)", model.final))

def showTree(data, t, lvl=0, tag=""):
  pad = "|  " * lvl
  if t.at is None:
    print(f"{pad}{tag}d2h {t.mu:.3f}  n={t.n}"); return
  nm = data.names[t.at]
  c = (f"{nm} == {t.lo}" if t.lo == t.hi
       else f"{nm} <= {round(t.hi, 2)}")
  print(f"{pad}{tag}{c} ?   (n={t.n} d2h {t.mu:.3f})")
  showTree(data, t.left,  lvl+1, "yes  ")
  showTree(data, t.right, lvl+1, "no   ")

def main():
  data = Data(csv(the.file))
  if "--spine" in sys.argv:
    showSpine(data, *active(data))
  elif "--tree" in sys.argv:
    _, lab = active(data)
    print("# standard tree: %s (%d labels)" % (the.file, len(lab)))
    showTree(data, grow(data, lab, memo(lambda r: disty(data, r))))
  else:
    print("elite %.0f  standard %.0f  random %.0f  (ezr ~94)"
          % holdout(data))

if __name__ == "__main__":
  for f, v in zip(sys.argv, sys.argv[1:]):
    if f[:1] == "-" and (k := f[1:]) in vars(the):
      old = getattr(the, k)
      setattr(the, k, v if isinstance(old, str) else type(old)(v))
  random.seed(the.seed)
  main()
