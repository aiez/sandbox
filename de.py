#!/usr/bin/env python3 -B
"""
de, random-cluster forest engine + confusion (library)
(c) 2025, Tim Menzies <timm@ieee.org>, MIT license

Generic services: Data, disty, tree (random axis-cut cluster),
treeLeaf (router), treeShow (printer), confused (pd/pf/.. from
(want,got) pairs), cli/the. No task knowledge -- see compas.py.

Options:
 -s --seed    random seed        seed=1234567891
 -p --p       distance exponent  p=2
 -R --Round   repr decimals      Round=2
 -b --budget  eval budget        budget=50
 -G --gens    number of gens     gens=10
 -N --NP      population size    NP=30
 -C --CR      crossover ration   CR=0.9
 -F --F       mutation factor    F=0.8
 -f --file    data file          file=../optimiz/auto93.csv
"""
import math, sys, re
from random import shuffle,sample,choice,seed
from random import random as rand
from random import randrange as randin
BIG = 1E32

# ## constructors -----------------------------------------------
def Num(txt="", at=0):
  return o(it=Num, at=at, txt=txt, n=0, mu=0, m2=0, sd=0,
           lo=BIG, hi=-BIG, goal=0 if txt.endswith("-") else 1)

def Sym(txt="", at=0):
  return o(it=Sym, at=at, txt=txt, n=0, has={})

def Data(src=[]):
  return adds(src, o(it=Data, cols=None, rows=[]))

def Cols(names):
  cols,x,y,klass = [],[],[],None
  for at, s in enumerate(names):
    cols += [col := (Num if s[0].isupper() else Sym)(s, at)]
    if   s[-1] in "-+!" : y += [col]      
    elif s[-1] != "X"   : x += [col]   
    if   s[-1] == "!"   : klass = col
  return o(it=Cols, all=cols, x=x,y=y, names=names, klass=klass)

def add(i, v):
  if i.it is Data:
    if not i.cols: i.cols = Cols(v)
    else:
      i.rows += [v]
      for c in i.cols.all: add(c, v[c.at])
  elif v == "?": pass
  elif i.it is Sym:
    i.n += 1; i.has[v] = i.has.get(v, 0) + 1
  else:                                # add a number
    i.n += 1; d = v - i.mu
    i.mu += d / i.n
    i.m2 += d * (v - i.mu)
    i.sd = (i.m2/(i.n-1))**0.5 if i.n > 1 else 0
    if v < i.lo: i.lo = v
    if v > i.hi: i.hi = v
  return v

def adds(src, it=None):
  for x in iter(src): add((it := it or Num()), x)
  return it

def clone(root, rows):
  return adds(rows, adds([root.cols.names],Data()))

def memo(fn):
  b4 = {}
  def go(x):
    k = id(x)
    if k in b4: return b4[k]
    out = b4[k] = fn(x)
    return out
  return b4,go

def de(data, pop):
  lab, err = memo(lambda r: disty(data,nearest(data, pop, r)))
  xs  = [col.at for col in data.cols.x]
  for k in range(the.gens * len(pop)):
    if len(lab) > the.budget: break
    a, b, c = choice(pop), choice(pop), choice(pop)
    r, new  = choice(xs), a[:]              # r = forced-change dim
    for j in xs:
      if j == r or rand() < the.CR:
        new[j] = mutate(a[j], b[j], c[j])
    j = k % len(pop)
    if err(new) < err(pop[j]):
      print("+",end="");pop[j] = new
  return min(pop, key=err)

def mutate(a,b,c):
  if a=="?" or b=="?" or c=="?": return a
  if isinstance(a,(float,int)): return a + the.F*(b - c)
  return b if rand() < 0.5 else c

# ## metrics ----------------------------------------------------
def norm(num, v):
  if v=="?": return v
  z = (v - num.mu) / (num.sd + 1/BIG)
  return 1 / (1 + math.exp(-1.702 * max(-3, min(3, z))))

def disty(data, row):
  s, n, p = 0, 0, the.p
  for col in data.cols.y:
    n += 1; s += abs(norm(col, row[col.at]) - col.goal)**p
  return (s/n)**(1/p) if n else 0

def distx(data, row1, row2):               
  s, n, p = 0, 0, the.p
  for col in data.cols.x:
    n += 1
    v1, v2 = row1[col.at], row2[col.at]
    if v1=="?" and v2=="?": s += 1; continue
    if col.it is Sym: s += 0 if v1==v2 else 1
    else:
      v1, v2 = norm(col, v1), norm(col, v2)
      v1 = v1 if v1!="?" else (0 if v2>.5 else 1)
      v2 = v2 if v2!="?" else (0 if v1>.5 else 1)
      s += abs(v1-v2)**p
  return (s/n)**(1/p)

def nearest(data,rows,row1):
  return min(rows, key = lambda row2: distx(data,row1,row2))

# ## lib -------------------------------------------------------
class o(dict):  
  __getattr__ = dict.get;__setattr__ = dict.__setitem__;
  def __repr__(i):
    return "{" + " ".join(":%s %s" % (k, onum(i[k])) for k in i
                          if str(k)[0]!="_") + "}"
def onum(v):
  if isinstance(v,float):
    return int(v) if v==int(v) else round(v, the.Round)
  return v

def csv(file):
  for ln in open(file):
    ln = ln.strip()
    if ln and ln[0] != "#":
      yield [of(x.strip()) for x in ln.split(",")]

def of(z):
  for f in (int, float):
    try: return f(z)
    except: pass
  z = z.strip()
  return {'True':True,'False':False,'None':None}.get(z,z)

def settings(doc):              # key=val defaults from doc
  return o(**{k: of(v)
              for k, v in re.findall(r'(\w+)=(\S+)', doc)})

# ## cli -------------------------------------------------------
def cli(the, doc, egs={}):      # --x runs test_x()
  flags = {f: l.lstrip("-")
           for s,l in re.findall(r"(-\w) (--\w+)",doc)
           for f in (s,l)}
  for j, s in enumerate(sys.argv):
    if fn := egs.get("test_" + s.lstrip("-")):
      seed(the.seed); fn()
    elif k := flags.get(s):
      v = the[k]
      if isinstance(v, bool): v = not v
      elif j+1 < len(sys.argv): v = of(sys.argv[j+1])
      the[k] = v
    elif re.match(r"-\D", s):
      sys.exit("bad flag: %s\n%s" % (s, doc))
  return the

# ## egs (run via --name) --------------------------------------
def test_the():                 # show the config
  print(the)

def test_de():
  d=Data(csv(the.file))
  a=Num()
  b=Num()
  for _ in range(the.budget):
     pop = sample(d.rows, min(the.NP, the.budget))
     add(a, disty(d,de(d,pop)))
     add(b, min(disty(d,r) for r in pop))
  print(onum(a.mu),round(a.mu- b.mu,2))

# ## main -------------------------------------------------------
the = settings(__doc__)
seed(the.seed)
if __name__ == "__main__":
  cli(the, __doc__, globals())
