#!/usr/bin/env python3 -B
"""tree.py: show nuff's min-variance tree on a 50-row sample.

The tree itself lives in nuff (tree, treeCut, treeCuts, treeShow,
treePredict). This is just a demo runner over a sampled dataset.

 eg: python3 -B tree.py ../optimiz/auto93.csv   (needs ../nuff)
"""
import sys, random
from nuff import Data, csv, tree, treeShow

if __name__ == "__main__":
  random.seed(1)
  f = sys.argv[1] if sys.argv[1:] else "../optimiz/auto93.csv"
  rows = list(csv(f))
  d = Data([rows[0]] + random.choices(rows[1:], k=50))
  print(f"# {f}")
  treeShow(d, tree(d))
