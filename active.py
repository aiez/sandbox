#!/usr/bin/env python3 -B
"""active.py: tree-guided greedy active learner (nuff-based).

Label `start` rows; find the best (min-variance) split on the
labelled rows; pump ALL rows down it; descend the child whose
labelled disty-mean is best; label `grow` more unlabelled rows
there; split again. Stop when the region < `leaf` or the label
budget runs out. Two models come back:
  elite     the acquisition spine itself (good child continues,
            the other side is an exit leaf).
  standard  a normal min-variance tree fit on the labelled rows.

Test: ezr's hold-out win -- split rows in half, sort the held-out
half by the model, check the top `check`, score the best one.

Options:
 -s seed    seed=1234567891
 -b bins    numeric bins  bins=7
 -f file    file=../optimiz/auto93.csv
 commands:  (none) hold-out win table; --spine print one spine
"""
import sys, random
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent/"nuff"))
from nuff import (o, csv, Data, clone, disty, norm, Num, Sym,
                  add, mix, isa)

the = o(seed=1234567891, p=2, bins=7, start=8, grow=12,
        budget=50, check=5, leaf=3, repeats=20,
        file="../optimiz/auto93.csv")
BIG = 1e32

# ---- memo + cuts (ported from fft, nuff columns) --------------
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
    for r, y1 in zip(rows, ys):
      if (v := r[at]) == "?": continue
      k = v if isa(col, Sym) else int(the.bins * norm(col, v))
      bins[k] = add(bins.get(k) or Num(), y1)
      tot = add(tot, y1)
      hi[k] = v if isa(col, Sym) else max(hi.get(k, -BIG), v)
    if isa(col, Sym):
      for k, b in bins.items():
        yield (b[2] + mix(tot, b, -1)[2], at, hi[k], hi[k], b)
    else:
      left = Num()
      for k in sorted(bins)[:-1]:
        left = mix(left, bins[k])
        yield (left[2] + mix(tot, left, -1)[2],
               at, -BIG, hi[k], left)

def bestCut(data, rows, y):
  "Lowest-variance cut whose bin holds >= leaf rows."
  cs = [c for c in cuts(data, rows, y) if c[4][0] >= the.leaf]
  return min(cs, key=lambda c: c[0])[1:4] if cs else None

# ---- elite: greedy acquisition spine --------------------------
def active(data):
  "Acquire labels down a greedy best-region spine."
  y = memo(lambda r: disty(data, r))
  used = set()
  def label(r): used.add(id(r)); return y(r)
  def muLab(rs):
    ls = [y(r) for r in rs if id(r) in used]
    return sum(ls)/len(ls) if ls else BIG
  pool = data.rows[:]; random.shuffle(pool)
  for r in pool[:the.start]: label(r)
  node, spine = pool, []
  while len(used) < the.budget:
    lab = [r for r in node if id(r) in used]
    if len(lab) < 2*the.leaf: break
    if not (cut := bestCut(data, lab, y)): break
    at, lo, hi = cut
    yes = [r for r in node if has(r[at], lo, hi)]
    no  = [r for r in node if not has(r[at], lo, hi)]
    if len(yes) < the.leaf or len(no) < the.leaf: break
    goodYes = muLab(yes) <= muLab(no)
    good, bad = (yes, no) if goodYes else (no, yes)
    spine.append(o(at=at, lo=lo, hi=hi, goodYes=goodYes,
                   exit=muLab(bad)))
    fresh = [r for r in good if id(r) not in used]
    for r in fresh[:the.grow]:
      if len(used) >= the.budget: break
      label(r)
    node = good
  model = o(spine=spine, final=muLab(node))
  return model, [r for r in pool if id(r) in used]

def elite(model, row):
  "Predicted disty: fall off the spine into an exit leaf, else final."
  for s in model.spine:
    if has(row[s.at], s.lo, s.hi) != s.goodYes: return s.exit
  return model.final

# ---- standard: a normal min-variance tree ---------------------
def grow(data, rows, y, depth=0):
  ys = [y(r) for r in rows]
  node = o(at=None, mu=sum(ys)/len(ys), n=len(rows))
  if len(rows) >= 2*the.leaf and depth < 12 and (
      cut := bestCut(data, rows, y)):
    at, lo, hi = cut
    yes = [r for r in rows if has(r[at], lo, hi)]
    no  = [r for r in rows if not has(r[at], lo, hi)]
    if len(yes) >= the.leaf and len(no) >= the.leaf:
      node.at, node.lo, node.hi = at, lo, hi
      node.left  = grow(data, yes, y, depth+1)
      node.right = grow(data, no,  y, depth+1)
  return node

def leafmu(node, row):
  while node.at is not None:
    node = node.left if has(row[node.at], node.lo, node.hi) \
           else node.right
  return node.mu

def showTree(data, t, depth=0, tag=""):
  pad = "|  " * depth
  if t.at is None:
    print(f"{pad}{tag}d2h {t.mu:.3f}  n={t.n}"); return
  nm = data.names[t.at]
  cut = (f"{nm} == {t.lo}" if t.lo == t.hi
         else f"{nm} <= {round(t.hi, 2)}")
  print(f"{pad}{tag}{cut} ?   (n={t.n} d2h {t.mu:.3f})")
  showTree(data, t.left,  depth + 1, "yes  ")
  showTree(data, t.right, depth + 1, "no   ")

# ---- hold-out win harness (ezr metric) ------------------------
def wins(data):
  ys = sorted(disty(data, r) for r in data.rows)
  ten = len(ys)//10
  lo, med, sd = ys[0], ys[5*ten], (ys[9*ten] - ys[ten])/2.56
  def f(row):
    x = disty(data, row)
    if x < lo + 0.35*sd: x = lo
    return max(-100, int(100*(1 - (x-lo)/(med-lo + 1e-32))))
  return f

def pick(hold, score, full):
  "Sort hold by the model, check top `check`, return best by disty."
  ranked = sorted(hold, key=score)
  return min(ranked[:the.check], key=lambda r: disty(full, r))

def holdout(data):
  win = wins(data)
  eW, sW, rW = Num(), Num(), Num()
  for _ in range(the.repeats):
    rows = data.rows[:]; random.shuffle(rows)
    half = len(rows)//2
    d = clone(data, rows[:half]); hold = rows[half:]
    model, lab = active(d)
    yd = memo(lambda r: disty(d, r))
    std = grow(d, lab, yd)
    rrows = d.rows[:]; random.shuffle(rrows)
    rnd = grow(d, rrows[:the.budget], yd)
    eW = add(eW, win(pick(hold, lambda r: elite(model, r), data)))
    sW = add(sW, win(pick(hold, lambda r: leafmu(std, r), data)))
    rW = add(rW, win(pick(hold, lambda r: leafmu(rnd, r), data)))
  return eW[1], sW[1], rW[1]

# ---- start-up -------------------------------------------------
def main():
  data = Data(csv(the.file))
  if "--spine" in sys.argv:
    model, lab = active(data)
    print("# elite spine: %s  (%d labels, depth %d)"
          % (the.file, len(lab), len(model.spine)))
    for s in model.spine:
      nm = data.names[s.at]
      if s.lo == s.hi:                          # Sym cue
        c = f"{nm} {'!=' if s.goodYes else '=='} {s.lo}"
      else:                                      # Num cue (lo=-BIG)
        c = f"{nm} {'>' if s.goodYes else '<='} {round(s.hi, 2)}"
      print("  if %-22s then d2h %.3f" % (c, s.exit))
    print("  %-25s then d2h %.3f  <- best region"
          % ("(else)", model.final))
    return
  if "--tree" in sys.argv:
    model, lab = active(data)
    std = grow(data, lab, memo(lambda r: disty(data, r)))
    print("# standard tree: %s  (%d acquired labels)"
          % (the.file, len(lab)))
    showTree(data, std)
    return
  e, s, r = holdout(data)
  print("elite %.0f  standard %.0f  random %.0f  (ezr acquire20 ~94)"
        % (e, s, r))

if __name__ == "__main__":
  for f, v in zip(sys.argv, sys.argv[1:]):
    for k in vars(the):
      if f == "-" + k[0]:
        old = getattr(the, k)
        setattr(the, k, v if isinstance(old, str) else type(old)(v))
  random.seed(the.seed)
  main()
