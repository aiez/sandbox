#!/usr/bin/env python3 -B
"""lib.py: shared de2 data, (n,mu,m2) stats, distance.
(c) 2025 T. Menzies, MIT. import *, then opts(__doc__).

Cols: a Sym is a {value:weight} dict, a Num is an
(n,mu,m2) moment. add(c,v,w) grows (w=1) or shrinks
(w=-1). norm = logistic of z (no reservoir). disty =
distance to heaven. opts(doc) reads `key=val` defaults
from a docstring, lets `-k val` (first letter) override.
"""
import math, random, re, sys

BIG, TINY = math.inf, 1e-30

class o(dict):
  __getattr__=dict.get; __setattr__=dict.__setitem__
  def __repr__(i):
    return "{"+" ".join(f":{k} {qty(v)}"
                        for k,v in i.items()
                        if str(k)[0]!="_")+"}"

the  = o()                       # filled by opts(__doc__)
symp = lambda c: isinstance(c, dict)   # Num = tuple

def qty(v):
  if isinstance(v, float):
    return int(v) if int(v)==v else round(v, the.Round)
  return v

# ## options ----------------------------------------------
def coerce(z):
  for f in (int, float):
    try: return f(z)
    except: pass
  z = z.strip()
  return {'True':True,'False':False,'None':None}.get(z, z)

def opts(doc):                   # key=val defaults; -k override
  for k, v in re.findall(r"(\w+)=(\S+)", doc):
    the[k] = coerce(v)
  for k in list(the):
    if ("-" + k[0]) in sys.argv:
      the[k] = coerce(sys.argv[sys.argv.index("-"+k[0]) + 1])
  return the

# ## data -------------------------------------------------
def Data(src):
  data = o(x=[], y=[], goal={}, cols={}, rows=[])
  src = iter(src)
  data0(data, next(src))
  for v in src: adds(data, v)
  return data

def data0(data, row):            # init cols from header row
  data.names = row
  for at, s in enumerate(row):
    data.cols[at] = {} if s[0].islower() else (0, 0, 0)
    if s[-1] in "-+!":
      data.y += [at]
      data.goal[at] = 0 if s[-1]=="-" else 1
    elif s[-1] != "X": data.x += [at]

def adds(data, row):             # add one row to a Data
  data.rows += [row]
  for at, v in enumerate(row):
    data.cols[at] = add(data.cols[at], v)

def clone(data, rows):
  return Data([data.names] + rows)

# ## stat -------------------------------------------------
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

# ## distance ---------------------------------------------
def norm(data, at, v):           # 0..1 logistic of z (~CDF)
  if v == "?": return v
  n, mu, m2 = data.cols[at]
  sd = (m2/(n-1))**.5 if n > 1 else 0
  z  = (v - mu) / (sd + TINY)
  return 1 / (1 + math.exp(-1.7 * max(-3, min(3, z))))

def disty(data, row):            # d2h: distance to heaven
  p, s, n = the.p, 0, 0
  for at in data.y:
    n += 1
    s += abs(norm(data,at,row[at]) - data.goal[at])**p
  return (s/n)**(1/p) if n else 0

# ## io ---------------------------------------------------
def csv(file):
  for ln in open(file):
    ln = ln.strip()
    if ln and ln[0] != "#":
      yield [coerce(x) for x in ln.split(",")]

def print2d(rows):               # left-justify all columns
  rows = [[str(x) for x in r] for r in rows]
  w = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
  for r in rows:
    print("  ".join(x.ljust(w[c]) for c, x in enumerate(r)))

def shuffle(lst): random.shuffle(lst); return lst
