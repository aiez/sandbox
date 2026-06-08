#!/usr/bin/env python3 -B
"""tree.py: min-variance regression tree.
(c) 2025 T. Menzies, MIT. semble tree + de2 data.

Cols are bare structs: a Num is a sorted reservoir
list, a Sym is a {value:count} dict. The tree bins
each x-col, accumulates a transient (n,mu,m2,hi)
moment tuple per bin, then sweeps for the min child-
variance cut via additive prefix/suffix stats (no
un-merge, so no catastrophic cancellation).

Options:
 -s --seed   random seed     seed=1234567891
 -p --p      distance exp     p=2
 -R --Round  repr decimals    Round=2
 -b --bins   numeric bins     bins=7
 -K --K      reservoir cap    K=256
 -S --stop   leaf size        stop=0
 -f --file   data file
   file=/Users/timm/gits/moot/optimize/misc/auto93.csv
"""
import sys, re
from math import inf
from itertools import accumulate
import random
from random import seed
from random import randrange as randin

BIG = inf

class o(dict):
  __getattr__=dict.get; __setattr__=dict.__setitem__
  def __repr__(i):
    return "{"+" ".join(f":{k} {qty(v)}"
                        for k,v in i.items()
                        if str(k)[0]!="_")+"}"

nump = lambda c: isinstance(c, list)   # Num = list
symp = lambda c: isinstance(c, dict)   # Sym = dict

def qty(v):
  if isinstance(v, float):
    return int(v) if int(v)==v else round(v,the.Round)
  return v

# ## data -------------------------------------------------
def Data(src):
  data = o(x=[], y=[], goal={}, cols={}, rows=[],
           stale=False)
  src = iter(src)
  dataHead(data, next(src))
  for v in src: dataAdd(data, v)
  return data

def dataHead(data, row):
  data.names = row
  for at, s in enumerate(row):
    data.cols[at] = [] if s[0].isupper() else {}
    if s[-1] in "-+!":
      data.y += [at]
      data.goal[at] = 0 if s[-1]=="-" else 1
    elif s[-1] != "X": data.x += [at]

def dataKeep(col, v, n=None):
  if symp(col): col[v] = col.get(v, 0) + 1
  elif len(col) < the.K: col.append(v)
  else:
    j = randin(n or len(col))
    if j < the.K: col[j] = v

def dataAdd(data, row):
  data.stale = True
  data.rows += [row]
  for at, v in enumerate(row):
    if v != "?":
      dataKeep(data.cols[at], v, len(data.rows))

def clone(data, rows):
  return Data([data.names] + rows)

# ## status -----------------------------------------------
def ok(data):
  if data.stale:
    for col in data.cols.values():
      if nump(col): col.sort()
    data.stale = False
  return data

def norm(data, at, v):
  if v == "?": return v
  num = ok(data).cols[at]
  return where(num, v) / (len(num) or 1)

def disty(data, row):
  p, s, n = the.p, 0, 0
  for at in data.y:
    n += 1
    s += abs(norm(data,at,row[at]) - data.goal[at])**p
  return (s/n)**(1/p) if n else 0

# ## y-stat: (n,mu,m2,hi) tuple; hi = max real x in bin ---
S = (0, 0, 0, -inf)              # empty stat sentinel

def num1(v, x, n=0, mu=0, m2=0, hi=-inf):  # add y at x
  n += 1; d = v - mu
  return (n, mu + d/n, m2 + d*(v - mu), max(hi, x))

def merge(a, b):                 # additive parallel Welford
  (an,amu,am2,ahi), (bn,bmu,bm2,bhi) = a, b
  n = an + bn
  if n <= 0: return S
  d = bmu - amu
  return (n, (an*amu + bn*bmu)/n,
          am2 + bm2 + d*d*an*bn/n, max(ahi, bhi))

# ## cut (min child-variance) -----------------------------
def bin(data, at, v):            # numeric -> bin index
  if symp(data.cols[at]): return v
  b = the.bins
  return min(b - 1, int(b * norm(data, at, v)))

def cutgo(data, at, v, cut):     # does v go left?
  return True if v=="?" else (
          v==cut if symp(data.cols[at]) else v<=cut)

def cuts(data, at, rows, yfun):  # yield impurity,cut
  num, ys = nump(data.cols[at]), {}
  for r in rows:
    if (v := r[at]) == "?": continue
    k = bin(data, at, v)
    x = v if num else -inf       # hi only meaningful numeric
    ys[k] = num1(yfun(r), x, *ys.get(k, ()))
  yield from sweep(data, at, ys)

def scan(ks, ys):             
  return dict(zip(ks, accumulate((ys[k] for k in ks),merge)))

def sweep(data, at, ys):
  ks  = sorted(ys)
  suf = scan(ks[::-1], ys)
  if symp(data.cols[at]):
    pre = scan(ks, ys)
    for i, k in enumerate(ks):
      R = merge(pre.get(ks[i-1]) if i else S,
                suf.get(ks[i+1]) if i+1<len(ks) else S)
      if ys[k][0] and R[0]:
        yield ys[k][2] + R[2], k
  else:
    L = S
    for i, k in enumerate(ks[:-1]):
      L = merge(L, ys[k])
      R = suf[ks[i+1]]
      if L[0] and R[0]:
        yield L[2] + R[2], ys[k][3]

# ## grow -------------------------------------------------
def bestCut(data, rows, yfun):      # best (at,cut) over x
  lo, out = BIG, None
  for at in data.x:
    for imp, v in cuts(data, at, rows, yfun):
      if imp < lo: lo, out = imp, (at, v)
  return out

def part(data, rows, at, v):     # split rows on a cut
  yes, no = [], []
  for r in rows:
    side = yes if cutgo(data,at,r[at],v) else no
    side.append(r)
  return yes, no

def tree(data, yfun=None, stop=None):
  yfun = yfun or (lambda r: disty(data, r))
  stop = stop or the.stop or len(data.rows)**.5
  def grow(rows):
    if len(rows)>stop and (cut:=bestCut(data,rows,yfun)):
      yes, no = part(data, rows, *cut)
      if yes and no:
        return o(at=cut[0], cut=cut[1],
                 left=grow(yes), right=grow(no))
    return o(rows=rows)
  return grow(data.rows)

# ## use --------------------------------------------------
def leaf(t): return "left" not in t

def leaves(t):
  if leaf(t): yield t
  else:
    yield from leaves(t.left)
    yield from leaves(t.right)

def subrows(t):
  if leaf(t): return t.rows
  return subrows(t.left) + subrows(t.right)

def treeLeaf(data, t, row):      # route row -> leaf
  while not leaf(t):
    t = (t.left if cutgo(data,t.at,row[t.at],t.cut)
         else t.right)
  return t

def show(data, t):               # y-goal means per node
  ys  = data.y
  lvs = list(leaves(t))
  def dmu(rs): return sum(disty(data,r) for r in rs)/len(rs)
  def mu(rs, at):
    vs = [r[at] for r in rs if r[at] != "?"]
    return qty(sum(vs)/len(vs)) if vs else "?"
  k = lambda lf: dmu(lf.rows)
  best, worst = min(lvs, key=k), max(lvs, key=k)
  out = [["", "n", "d2h", *(data.names[a] for a in ys), "tree"]]
  def walk(t, lvl, label):
    mark = ""
    if leaf(t):
      mark = "+" if t is best else "-" if t is worst else ""
    rs = subrows(t)
    out.append([mark, len(rs), qty(dmu(rs)),
                *(mu(rs,a) for a in ys), "|  "*(lvl-1) + label])
    if not leaf(t):
      nm = data.names[t.at]
      op = ("==","!=") if symp(data.cols[t.at]) else ("<=",">")
      walk(t.left,  lvl+1, f"{nm} {op[0]} {t.cut}")
      walk(t.right, lvl+1, f"{nm} {op[1]} {t.cut}")
  walk(t, 0, "")
  print2d(out)

# ## lib --------------------------------------------------
def print2d(rows):               # left-justify all columns
  rows = [[str(x) for x in r] for r in rows]
  w = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
  for r in rows:
    print("  ".join(x.ljust(w[c]) for c, x in enumerate(r)))

def shuffle(lst): random.shuffle(lst); return lst

def where(num, v):               # rank of v (bisect)
  lo, hi = 0, len(num)
  while lo < hi:
    m = (lo + hi) // 2
    if num[m] < v: lo = m + 1
    else: hi = m
  return lo

def of(z):
  for f in (int, float):
    try: return f(z)
    except: pass
  z = z.strip()
  return {'True':True,'False':False,
          'None':None}.get(z, z)

def csv(file):
  for ln in open(file):
    ln = ln.strip()
    if ln and ln[0] != "#":
      yield [of(x) for x in ln.split(",")]

def settings(doc):
  return o(**{k: of(v)
              for k,v in re.findall(r'(\w+)=(\S+)',doc)})

def cli(the, doc, egs):
  flags = {}
  for s, l in re.findall(r"(-\w) (--\w+)", doc):
    name = l.lstrip("-")
    flags.setdefault(s, name); flags.setdefault(l, name)
  for j, s in enumerate(sys.argv):
    if fn := egs.get("test_" + s.lstrip("-")):
      seed(the.seed); fn()
    elif k := flags.get(s):
      v = the[k]
      the[k] = ((not v) if isinstance(v,bool)
                else of(sys.argv[j+1]))
  return the

# ## egs --------------------------------------------------
def test_tree():
  data1= Data(csv(the.file))
  data2 = clone(data1, shuffle(data1.rows)[:50])
  show(data2, tree(data2))

the = settings(__doc__)
seed(the.seed)
if __name__ == "__main__":
  cli(the, __doc__, globals())
