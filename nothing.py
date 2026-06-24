import re, sys, random, traceback
from random import random as rand
from math import log2, log, exp, sqrt, pi
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o   # o(a=1).a == 1
isa = isinstance
BIG = 1e32
TINY = 1e-32

the = o(keep=1024, bins=16, N=8, Min=8, stack=32, rounds=64,
        grow=4, budget=50, leaf=3, keepf=0.66,
        seed=1, file="../optimiz/misc_auto93.csv")

#-- Cols --------------------------------------------------------
Sym = dict
def Num(n=0, mu=0, m2=0): return (n, mu, m2)

def n_(num)  : return num[0]
def mu_(num) : return num[1]
def m2_(num) : return num[2]

def welford(v, n, mu, m2):
  n += 1; d  = v - mu; mu += d / n
  return (n, mu, m2 + d * (v - mu))

def entropy(d):                      
  N = sum(d.values()) or 1
  return -sum(v/N*log2(v/N) for v in d.values() if v)

def mix(i, j, inc=1):
  if isa(i, Sym):
    return {k: i.get(k, 0) + inc * j.get(k, 0) for k in i | j}
  (ni, mui, m2i), (nj, muj, m2j) = i, j
  n = ni + inc * nj
  if n <= 0: return Num()
  d  = muj - mui
  mu = (ni * mui + inc * nj * muj) / n
  m2 = m2i + inc * m2j + inc * d * d * ni * nj / n
  return Num(n, mu, m2)

#-- Data -------------------------------------------------------
def Data(src):
  src  = iter(src)
  data = o(names=next(src), cols={}, x=[], y=[], goal={},
           klass=None, protect=[], rows=[])
  return adds(src, roles(data))

def roles(data):
  for at, s in enumerate(data.names):
    data.cols[at] = Num() if s[0].isupper() else Sym()
    if s[-1] == "X": continue
    if s[-1] in "+-!":
      data.y += [at]; data.goal[at] = s[-1] == "+"   # +max -min
      if s[-1] == "!": data.klass = at
    else:
      data.x += [at]                       # predictor...
      if s[-1] == "~": data.protect += [at]   # ...also sensitive
  return data

#-- Dist --------------------------------------------------------
def sd(num): n,mu,m2 = num; return 0 if n<2 else (m2/(n-1))**.5

def norm(num, v):                     # v -> 0..1 logistic z
  if v == "?": return v
  z = (v - mu_(num)) / (sd(num) + 1e-32)
  return 1 / (1 + exp(-1.7 * max(-3, min(3, z))))

def minkowski(vals, p=2):             # p-norm of per-item dists
  tot = nn = 0
  for v in vals: tot += v**p; nn += 1
  return (tot / (nn or 1)) ** (1/p)

def gap(col, u, v):                   # 0..1 dist of two values
  if u == v == "?": return 1
  if isa(col, Sym): return u != v
  u, v = norm(col, u), norm(col, v)
  if u == "?": u = 1 if v < .5 else 0
  if v == "?": v = 1 if u < .5 else 0
  return abs(u - v)

def disty(data, row, **kw):           # row -> goals, 0=best
  return minkowski(
    (abs(norm(data.cols[at], row[at]) - data.goal[at])
     for at in data.y if row[at] != "?"), **kw)

def distx(data, r1, r2, **kw):        # row<->row over x-cols
  return minkowski((gap(data.cols[at], r1[at], r2[at])
                    for at in data.x), **kw)

def wins(data):                       # -> fn(rows) % gap to best
  ys = sorted(disty(data,r) for r in data.rows)
  lo, b4 = ys[0], ys[ len(ys)//2 ]
  return lambda sel: 100 * (1 - (mu_(adds(
    disty(data,r) for r in sel)) - lo) / ((b4-lo) or 1e-32))

#-- Landscape ---------------------------------------------------
def shuffle(lst): return random.sample(lst, len(lst))

def memo(fn):                         # cached fn + cache dict
  cache = {}
  def f(r):
    if r not in cache: cache[r] = fn(r)
    return cache[r]
  return f, cache

def project(rows, d, y):              # row -> east-west pos
  far  = lambda r: max(rows, key=lambda z: d(z, r))
  east = far(rows[0]); west = far(east)
  if y(east) < y(west): east, west = west, east
  c = d(east, west) + TINY
  return lambda r: (d(east,r)**2 + c*c - d(west,r)**2) / (2*c)

def landscape(data):                  # active-learn by disty
  d = lambda r1, r2: distx(data, r1, r2)
  y, ys = memo(lambda r: disty(data, r))
  pool = shuffle(data.rows)
  while len(ys) < the.budget-the.grow and len(pool)>=2*the.leaf:
    lab, k = [], 0
    for r in pool:
      if r in ys: lab.append(r)
      elif k < the.grow: y(r); lab.append(r); k += 1
    n = max(1, int((1-the.keepf)*len(pool)))
    pool = sorted(pool, key=project(lab, d, y))[n:]
  return sorted(ys, key=y)

def adds(src, i=None):
  i = i or Num()
  for v in src: i = add(i,v)
  return i

def add(i,v):
  if isa(i,o):
    for at,col in i.cols.items(): i.cols[at] = add(col,v[at]) 
    i.rows += [v]
  elif v != "?":
    if isa(i,Sym): i[v] = i.get(v,0) + 1
    else: i = welford(v, *i)
  return i

#-- Tree --------------------------------------------------------
def maybe(n): 
  return lambda r : -BIG if r[n]=="?" else r[n]

def impurity(col):                        
  if not isa(col, Sym): return m2_(col)
  return entropy(col) * sum(col.values()) 

def split(data,at,Y):
  xs  = [r for r in data.rows if r[at] != "?"]
  tot = adds(Y(r) for r in xs)
  cut = lambda l,k: (impurity(l)+impurity(mix(tot,l,-1)), at, k)
  if isa(data.cols[at], Sym):              
    for k in {r[at] for r in xs}:
      yield cut(adds(Y(r) for r in xs if r[at]==k), k)
  else:                                 
    xs.sort(key=maybe(at)); n=len(xs); l=Num()
    for j,row in enumerate(xs):
      l = add(l, Y(row))
      if j+1 < n and j*the.bins//n != (j+1)*the.bins//n:
        yield cut(l, row[at])

#-- Which -------------------------------------------------------
# rule = set of ranges; (at,lo,hi). Sym: lo==hi==value.
def ranges(data, at):                  
  vs = [r[at] for r in data.rows if r[at] != "?"]
  if isa(data.cols[at], Sym): return [(at,v,v) for v in set(vs)]
  lo, hi = min(vs), max(vs); w = (hi-lo)/the.N or 1
  return [(at, lo+i*w, lo+(i+1)*w) for i in range(the.N)]

def cover(v, lo, hi): return v != "?" and lo <= v <= hi

def covers(rule, r):           # OR within attr, AND across attrs
  by = {}
  for at,lo,hi in rule: by[at] = by.get(at,[]) + [(lo,hi)]
  return all(any(cover(r[at], lo, hi) for lo,hi in v)
             for at,v in by.items())

def score(data, rule, Y):                
  ys = adds(Y(r) for r in data.rows if covers(rule, r))
  return BIG if n_(ys) < the.Min else mu_(ys)

def front(pop):                         # bias to best (index 0)
  return pop[int(len(pop) * rand()**2)]

def which(data, Y):                      # grow good from good
  pop = sorted((score(data,[c],Y), [c])
               for at in data.x for c in ranges(data, at))
  for _ in range(the.rounds):
    rule = sorted(set(front(pop)[1]) | set(front(pop)[1]))
    new  = (score(data, rule, Y), rule)
    pop  = sorted(pop + [new])[:the.stack]
  return pop[0]

#-- Misc --------------------------------------------------------
def thing(s):
  if (s[1:] if s[:1] == "-" else s).isdigit(): return int(s)
  try: return float(s)
  except ValueError: return s=="True" or (s!="False" and s)

def csv(file, clean=lambda s: s.partition("#")[0].split(",")):
  with open(file, encoding="utf-8") as f:
    for line in f:
      row = [x.strip() for x in clean(line)]  
      if any(row):                           
        yield tuple(thing(x) for x in row)  

#-- Main --------------------------------------------------------
def main(file):
  data = Data(csv(file))
  Y    = lambda r: disty(data, r)
  sc, rule = which(data, Y)
  sel  = [r for r in data.rows if covers(rule, r)]
  show = lambda a,lo,hi: (data.names[a], round(lo,2),round(hi,2))
  print("rule  ", [show(*r) for r in rule])
  print("cover %d/%d  wins=%.1f%%" % (
        len(sel), len(data.rows), wins(data)(sel)))

if __name__ == "__main__":
  random.seed(the.seed)
  main(sys.argv[1] if len(sys.argv) > 1 else the.file)

