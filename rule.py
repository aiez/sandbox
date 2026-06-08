#!/usr/bin/env python3 -B
"""rule.py: covering rules over weighted stats.
(c) 2025 T. Menzies, MIT. de2 data + weighted ystat.

One stat, two shapes: a Sym is a {value:weight} hist,
a Num is a (n,mu,m2,hi) moment. add(c,v,w) takes w=+1
to grow or w=-1 to shrink, so rows leave without any
rebuild. rules(): greedily take the bin of lowest mean
d2h, emit it, prune its rows, recurse on the rest -> an
ordered decision list, no tree.

Options:
 -s --seed   random seed     seed=1234567891
 -p --p      distance exp     p=2
 -R --Round  repr decimals    Round=2
 -b --bins   numeric bins     bins=7
 -M --Min    min rule support Min=2
 -S --stop   stop rows left   stop=0
 -f --file   data file
   file=/Users/timm/gits/moot/optimize/misc/auto93.csv
"""
import sys, re, random
from math import inf, exp
from random import seed

BIG, TINY = inf, 1e-30

class o(dict):
  __getattr__=dict.get; __setattr__=dict.__setitem__
  def __repr__(i):
    return "{"+" ".join(f":{k} {qty(v)}"
                        for k,v in i.items()
                        if str(k)[0]!="_")+"}"

symp = lambda c: isinstance(c, dict)   # Sym=dict; Num=tuple

def qty(v):
  if isinstance(v, float):
    return int(v) if int(v)==v else round(v,the.Round)
  return v

# ## data -------------------------------------------------
def Data(src):
  data = o(x=[], y=[], goal={}, cols={}, rows=[])
  src = iter(src)
  data0(data, next(src))
  for v in src: adds(data, v)
  return data

def data0(data, row):
  data.names = row
  for at, s in enumerate(row):
    data.cols[at] = {} if s[0].islower() else (0, 0, 0)
    if s[-1] in "-+!":
      data.y += [at]
      data.goal[at] = 0 if s[-1]=="-" else 1
    elif s[-1] != "X": data.x += [at]

def adds(data, row):
  data.rows += [row]
  for at, v in enumerate(row):
    data.cols[at] = add(data.cols[at], v)

def clone(data, rows):
  return Data([data.names] + rows)

# ## norm -------------------------------------------------
def norm(data, at, v):           # 0..1 logistic of z (~CDF)
  if v == "?": return v
  n, mu, m2 = data.cols[at]
  sd = (m2/(n-1))**.5 if n > 1 else 0
  z  = (v - mu) / (sd + TINY)
  return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))

def disty(data, row):            # d2h: distance to heaven
  p, s, n = the.p, 0, 0
  for at in data.y:
    n += 1
    s += abs(norm(data,at,row[at]) - data.goal[at])**p
  return (s/n)**(1/p) if n else 0

# ## stat: weighted, sym=hist {v:w}, num=(n,mu,m2,hi) -----
def Stat(col):                   # empty stat matching col type
  return {} if symp(col) else (0, 0, 0)

def add(c, v, w=1):              # w=+1 grow, w=-1 shrink
  if v == "?": return c
  if isinstance(c, dict):
    c[v] = c.get(v, 0) + w
    return c
  n, mu, m2 = c
  n += w
  if n <= 0: return (0, 0, 0)
  d   = v - mu
  mu += w * d / n
  m2 += w * d * (v - mu)
  return (n, mu, m2)

def mid(c):                      # mode (sym) | mean (num)
  return max(c, key=c.get) if isinstance(c, dict) else c[1]

# ## bins -------------------------------------------------
def bin(data, at, v):            # sym -> value, num -> index
  if symp(data.cols[at]): return v
  b = the.bins
  return min(b - 1, int(b * norm(data, at, v)))

# ## covering ---------------------------------------------
def d2hMu(data, rows):           # mean d2h over rows
  return sum(disty(data, r) for r in rows) / len(rows)

def bestBin(data, rows, d2h):    # (at,bin) of lowest mean d2h
  acc = {}                       # (at,k) -> d2h Num
  for r in rows:
    for at in data.x:
      if (v := r[at]) == "?": continue
      key = (at, bin(data, at, v))
      acc[key] = add(acc.get(key, (0,0,0)), d2h[id(r)])
  good = [(s[1], k) for k, s in acc.items() if s[0] >= the.Min]
  return min(good, key=lambda x: x[0])[1] if good else None

def covers(data, key, rows):     # rows matching a condition
  at, k = key
  return [r for r in rows
          if r[at] != "?" and bin(data, at, r[at]) == k]

def rules(data, stop=None):      # decision list + leftovers
  d2h  = {id(r): disty(data, r) for r in data.rows}
  rows = data.rows
  stop = stop or the.stop or len(rows)**.5
  out  = []
  while len(rows) > stop:
    key = bestBin(data, rows, d2h)
    if not key: break
    cov = covers(data, key, rows)
    out.append((key, cov))
    ids = {id(r) for r in cov}             # prune covered...
    rows = [r for r in rows if id(r) not in ids]  # ...recurse
  return out, rows

# ## show -------------------------------------------------
def cond(data, key):             # human-readable condition
  at, k = key
  nm = data.names[at]
  return f"{nm} == {k}" if symp(data.cols[at]) \
         else f"{nm} ~ {k}/{the.bins}"

def summ(data, rows, at):        # stat of col `at` over rows
  c = Stat(data.cols[at])
  for r in rows: c = add(c, r[at])
  return c

def showRules(data, out, left):
  ys  = data.y
  tab = [["rule", "n", "d2h", *(data.names[a] for a in ys)]]
  for key, cov in out + ([(None, left)] if left else []):
    row = ["..." if key is None else cond(data, key),
           len(cov), qty(d2hMu(data, cov))]
    row += [qty(mid(summ(data, cov, a))) for a in ys]
    tab.append(row)
  print2d(tab)

# ## lib --------------------------------------------------
def print2d(rows):               # left-justify all columns
  rows = [[str(x) for x in r] for r in rows]
  w = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
  for r in rows:
    print("  ".join(x.ljust(w[c]) for c, x in enumerate(r)))

def shuffle(lst): random.shuffle(lst); return lst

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
def test_rules():
  data = Data(csv(the.file))
  out, left = rules(data)
  showRules(data, out, left)

the = settings(__doc__)
seed(the.seed)
if __name__ == "__main__":
  cli(the, __doc__, globals())
