import glob, random, nothing as n
from nothing import (Data, csv, disty, adds, ranges, score,
                     front, covers, the, sd)

random.seed(1)
BIG = 1e32

def whichpop(data, Y):                  # like which() but return stack
  pop = sorted((score(data,[c],Y), [c])
               for at in data.x for c in ranges(data, at))
  for _ in range(the.rounds):
    rule = sorted(set(front(pop)[1]) | set(front(pop)[1]))
    if any(rule == r for _,r in pop): continue   # no duplicates
    pop  = sorted(pop + [(score(data, rule, Y), rule)])[:the.stack]
  return pop

def winsT(train, test, sel):            # % gap to best closed, on test
  ds = [disty(train, r) for r in test]
  lo, b4 = min(ds), sum(ds)/len(ds)
  now = sum(disty(train, r) for r in sel)/len(sel)
  return 100 * (1 - (now-lo)/((b4-lo) or 1e-32))

def trial(f):
  g = csv(f); names = next(g); rows = list(g)
  if len(rows) > 2000: rows = random.sample(rows, 2000)
  random.shuffle(rows)
  k = len(rows)//2
  tr, te = rows[:k], rows[k:]
  train = Data(iter([names] + tr))
  if not train.y or len(te) < 10: return None
  Y   = lambda r: disty(train, r)
  pop = whichpop(train, Y)
  top = pop[:5]
  # current approach: best rule, applied to test
  best = [r for r in te if covers(top[0][1], r)] or te
  w_rule = winsT(train, te, best)
  # top5 vote: predict test row by mean covering-rule train-score
  def pred(r):                          # row as good as its best rule
    ss = [s for s,rule in top if covers(rule, r)]
    return min(ss) if ss else BIG
  sel = sorted(te, key=pred)[:len(best)]   # match rule's sample size
  w_top5 = winsT(train, te, sel)
  return w_rule, w_top5

files = random.sample(glob.glob("../optimiz/*.csv"), 10)
print("%-42s %8s %8s" % ("dataset", "rule", "top5"))
R = T = nok = 0
for f in files:
  try: out = trial(f)
  except Exception as e: out = None
  nm = f.split("/")[-1][:42]
  if out is None: print("%-42s %8s %8s" % (nm, "skip", "skip")); continue
  wr, wt = out; R += wr; T += wt; nok += 1
  print("%-42s %8.1f %8.1f" % (nm, wr, wt))
if nok:
  print("%-42s %8.1f %8.1f" % ("MEAN", R/nok, T/nok))
