#!/usr/bin/env python3 -B
"""shorten.py FILE.csv: trim the last column (dataset name) to the
shortest token -- strip a category prefix, keep full only on collision.
"""
import sys
from collections import Counter

PREF = ("binary_config_", "config_", "hpo_Health-", "hpo_", "systems_",
        "sales_data_", "financial_data_", "behavior_data_",
        "health_data_", "process_", "misc_", "rl_", "test_")

def strip(n):
  for p in PREF:
    if n.startswith(p): return n[len(p):]
  return n

f = sys.argv[1]
lines = open(f).read().splitlines()
head, rows = lines[0], lines[1:]
names = [r.rsplit(",", 1)[1] for r in rows]
base = [strip(n) for n in names]
seen = Counter(base)
short = [b if seen[b] == 1 else n for n, b in zip(names, base)]
with open(f, "w") as fp:
  fp.write(head + "\n")
  for r, s in zip(rows, short):
    fp.write(r.rsplit(",", 1)[0] + "," + s + "\n")
print(f"shortened {len(rows)} names in {f}")
