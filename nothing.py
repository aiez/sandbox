import re, sys, random, traceback
from math import log2, log, exp, sqrt, pi
from bisect import bisect_left, bisect_right
from types import SimpleNamespace as o   # o(a=1).a == 1
isa = isinstance
BIG = 1e32                     

the = o(file="../optimiz/misc_auto93.csv")

def thing(s):
  if (s[1:] if s[:1] == "-" else s).isdigit(): return int(s)
  try: return float(s)
  except ValueError: return s=="True" or (s!="False" and s)

def csv(file, clean=lambda s: s.partition("#")[0].split(",")):
  with open(file, encoding="utf-8") as f:
    for line in f:
      row = [x.strip() for x in clean(line)]   # strip once, here
      if any(row):                             # skip blank/comment lines
        yield tuple(thing(x) for x in row)     # hashable: rows key caches

def nth(n): lambda x: x[n]

def xy(rows,X,Y):
  ok =lambda r: X(r) != "?" and Y(r) != "?"
  return sorted((X(r),at,Y(r)) for r in rows if ok(r))
    
cols,rows=None,[]

def head(names):
def body(x): rows += [x]

for row in csv(the.file):
  body(row) if cols else (cols := row)
