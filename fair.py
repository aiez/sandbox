import sys, random, glob
from collections import Counter
from nothing import Data, csv, covers, isa, Sym
sys.path.insert(0, "../nuff")
from nuff import confuse

random.seed(1)

def randrange(rows, at, sym):           # one (lo,hi) condition
  while True:
    v = random.choice(rows)[at]
    if v != "?": break
  if sym: return (v, v)
  vs = [r[at] for r in rows if r[at] != "?"]
  d  = random.choice([1, 3, 10])        # whole / third / tenth span
  w  = (max(vs) - min(vs)) / d / 2
  return (v - w, v + w)

def randrule(data):                     # 1..3 random conditions
  ats = random.sample(data.x, min(random.randint(1,3), len(data.x)))
  return [(at, *randrange(data.rows, at, isa(data.cols[at], Sym)))
          for at in ats]

def evalrule(rows, rule, klass, pos, sens):
  got  = [1 if covers(rule, r) else 0 for r in rows]
  want = [1 if r[klass] == pos else 0 for r in rows]
  c    = confuse(list(zip(want, got)))
  rec  = c[1].pd                         # recall of positive class
  pf   = c[1].pf                         # false alarm
  spd  = 0                               # worst statistical parity diff
  for at in sens:
    cnt = Counter(r[at] for r in rows if r[at] != "?")
    if len(cnt) < 2: continue
    (a,_), (b,_) = cnt.most_common(2)
    ga = [g for g,r in zip(got,rows) if r[at] == a]
    gb = [g for g,r in zip(got,rows) if r[at] == b]
    if ga and gb:
      spd = max(spd, abs(sum(ga)/len(ga) - sum(gb)/len(gb)))
  d2h = (((1-rec)**2 + pf**2 + spd**2) / 3) ** .5   # recall^,pf_,spd_
  return d2h, rec, pf, spd

def pct(xs, p): return sorted(xs)[min(len(xs)-1, int(p/100*len(xs)))]

def main(file, N=1000, sub=100):
  data  = Data(csv(file))
  klass = [at for at,s in enumerate(data.names) if s[-1]=="!"][0]
  sens  = [at for at,s in enumerate(data.names) if s[-1]=="~"]
  data.x = [a for a in data.x if a != klass]   # never split on klass
  rows  = data.rows[:]; random.shuffle(rows)
  train = rows[:sub]; test = rows[sub:]
  data.rows = train                      # ranges built from train only
  pos   = Counter(r[klass] for r in train).most_common()[-1][0]
  print("file ", file.split("/")[-1],
        " train", len(train), " test", len(test), " pos", pos)
  # build + score 1000 rules on TRAIN
  pool  = [(evalrule(train, ru, klass, pos, sens), ru)
           for ru in (randrule(data) for _ in range(N))]
  pool.sort(key=lambda x: x[0][0])       # by train d2h
  hdr = "%-6s %7s %7s %7s %7s" % ("","d2h","recall","pf","max_spd")
  def row(tag, m): print("%-6s %7.3f %7.3f %7.3f %7.3f" % (tag,*m))
  print("\nbest rule (lowest train d2h):")
  best = pool[0][1]
  rnd = lambda v: round(v,2) if isinstance(v,(int,float)) else v
  print(" ", [(data.names[a],rnd(lo),rnd(hi)) for a,lo,hi in best])
  print("\n"+hdr)
  row("train", pool[0][0])
  row("test ", evalrule(test, best, klass, pos, sens))
  # also: top-5 train rules, each on test, to see the gap
  print("\ntop-5 train rules: train vs test\n"+hdr)
  for sc,ru in pool[:5]:
    row("train", sc)
    row("test ", evalrule(test, ru, klass, pos, sens))

if __name__ == "__main__":
  main(sys.argv[1] if len(sys.argv)>1 else "../fairnez/compas.csv")
