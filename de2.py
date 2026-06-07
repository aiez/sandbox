#!/usr/bin/env python3 -B
"""de2: diff-evo, reservoir cols. (c) 2025 T. Menzies, MIT.

Options:
 -s --seed    random seed       seed=1234567891
 -p --p       distance exponent p=2
 -R --Round   repr decimals     Round=2
 -b --budget  eval budget       budget=50
 -G --gens    number of gens    gens=5
 -N --NP      population size   NP=10
 -C --CR      crossover ratio   CR=0.9
 -F --F       mutation factor   F=0.8
 -K --K       reservoir cap     K=256
 -O --O       oracle size       O=128
 -f --file    data file         file=../optimiz/auto93.csv
"""
import sys, re
from random import sample, choice, choices, seed
from random import randrange as randin
from random import random as rand

class o(dict):
  __getattr__=dict.get; __setattr__=dict.__setitem__
  def __repr__(i):
    return "{"+" ".join(f":{k} {qty(v)}"
                        for k,v in i.items())+"}"

nump = lambda c: isinstance(c, list)
symp = lambda c: isinstance(c, dict)

def qty(v):
  if isinstance(v, float):
    return int(v) if int(v)==v else round(v, the.Round)
  return v

# ## data -------------------------------------------------------
def Data(src):
  data = o(x=[], y=[], goal={}, cols={}, rows=[], stale=False)
  dataHead(data, next(src := iter(src)))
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

def dataKeep(col, v, n):
  if symp(col): col[v] = col.get(v, 0) + 1
  elif len(col) < the.K: col.append(v)
  else:
    j = randin(n)
    if j < the.K: col[j] = v

def dataAdd(data, row):
  data.stale = True
  data.rows += [row]
  for at, v in enumerate(row):
    if v != "?": dataKeep(data.cols[at], v, len(data.rows))

# ## status ---------------------------------------------------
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

# ## distance ---------------------------------------------------
def disty(data, row):
  p, s, n = the.p, 0, 0
  for at in data.y:
    n += 1
    s += abs(norm(data,at,row[at]) - data.goal[at])**p
  return (s/n)**(1/p) if n else 0

def distx(data, row1, row2):
  p, s, n = the.p, 0, 0
  for at in data.x:
    n += 1; v1, v2 = row1[at], row2[at]
    if v1=="?" and v2=="?": s += 1; continue
    if symp(data.cols[at]):
      s += 0 if v1==v2 else 1
    else:
      v1, v2 = norm(data,at,v1), norm(data,at,v2)
      v1 = v1 if v1!="?" else (0 if v2>.5 else 1)
      v2 = v2 if v2!="?" else (0 if v1>.5 else 1)
      s += abs(v1-v2)**p
  return (s/n)**(1/p) if n else 0

def nearest(data, rows, row):
  return min(rows, key=lambda row2: distx(data, row, row2))

def guess(data):
  return [choices(list(c),list(c.values()))[0]
          if symp(c) else choice(c)
          for c in data.cols.values()]

def mate(data):
  r1, r2 = choice(data.rows), choice(data.rows)
  return [r1[at] if rand()<.5 else r2[at]
          for at in range(len(data.names))]

# ## de ---------------------------------------------------------
def mutate(a, b, c):
  if "?" in (a,b,c): return a
  if isinstance(a,(int,float)): return a + the.F*(b-c)
  return b if rand() < .5 else c

def de(xs, pop, y):
  cache, score = memo(y)
  for k in range(the.gens * len(pop)):
    if len(cache) > the.budget: break
    a, b, c = choice(pop), choice(pop), choice(pop)
    r, new = choice(xs), a[:]
    for j in xs:
      if j==r or rand() < the.CR:
        new[j] = mutate(a[j], b[j], c[j])
    i = k % len(pop)
    if score(new) < score(pop[i]): pop[i] = new
  return min(pop, key=score)

# ## lib ---------------------------------------------------
def mu(lst): return sum(lst)/len(lst)

def where(num, v):
  lo, hi = 0, len(num)
  while lo < hi:
    m = (lo + hi) // 2;
    if num[m] < v: lo = m + 1
    else: hi = m
  return lo

def memo(fn):
  cache = {}
  def wrapper(x):
    k = id(x)
    if k not in cache: cache[k] = fn(x)
    return cache[k]
  return cache, wrapper

def of(z):
  for f in (int, float):
    try: return f(z)
    except: pass
  z = z.strip()
  return {'True':True,'False':False,'None':None}.get(z, z)

def csv(file):
  for ln in open(file):
    ln = ln.strip()
    if ln and ln[0] != "#":
      yield [of(x) for x in ln.split(",")]

def settings(doc):
  return o(**{k: of(v)
              for k,v in re.findall(r'(\w+)=(\S+)', doc)})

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
      the[k] = (not v) if isinstance(v,bool) else of(
                 sys.argv[j+1])
  return the

# ## egs --------------------------------------------------------
def test_de():
  data = Data(csv(the.file))
  a, b, c = [], [], []
  for _ in range(the.budget):
    ref = sample(data.rows, min(the.O, len(data.rows)))
    y = lambda r: disty(data, nearest(data, ref, r))
    popA = [mate(data) for _ in range(the.NP)]
    popB = sample(data.rows, min(the.NP, len(data.rows)))
    a += [y(de(data.x, popA, y))]
    b += [y(de(data.x, popB, y))]
    c += [min(disty(data, r) for r in ref)]
  print(qty(mu(a)), qty(mu(b)), qty(mu(c)), the.file)

the = settings(__doc__)
seed(the.seed)
if __name__ == "__main__":
  cli(the, __doc__, globals())
