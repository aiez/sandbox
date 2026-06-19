# fft.nim -- fft.lisp (lithp) ported to Nim. MIT, T.Menzies.
# Min-impurity fast-and-frugal trees over CSV.  nim r fft.nim
import std/[math, tables, strutils, sequtils, algorithm]

const                                      # settings
  P = 2.0
  Bins = 7
  Depth = 4
  Big = 1e32
  File = "../optimiz/auto93.csv"

type
  Cell = object                            # one row value
    case skip: bool
    of true: discard
    of false:
      f: float
      s: string
  Col = object                             # num or sym summary
    case isNum: bool
    of true:
      n, mu, m2: float
    of false:
      counts: Table[string, float]
  Cut = object                             # a split + its leaf
    at: int
    lo, hi: float
    sv: string
    leaf: Col
  Tree = ref object                        # FFT: leaf, or cut+rest
    cut: Cut
    rest: Tree                             # nil rest => leaf
  Data = object
    names: seq[string]
    x, y: seq[int]
    goal: Table[int, float]
    cols: Table[int, Col]
    rows: seq[seq[Cell]]
  YFun = proc(r: seq[Cell]): float

# --- cells & columns -----------------------------------------
func num(): Col = Col(isNum: true)
func sym(): Col = Col(isNum: false)
func f(x: float): Cell = Cell(skip: false, f: x)
func skip(): Cell = Cell(skip: true)

func mu(c: Col): float = (if c.isNum: c.mu else: 0.0)
func n(c: Col): float =
  if c.isNum: c.n else: sum(toSeq c.counts.values)

func sd(c: Col): float =
  if c.isNum and c.n >= 2: sqrt(max(0.0, c.m2)/(c.n-1)) else: 0

func add(c: Col, v: Cell, w = 1.0): Col =
  result = c
  if v.skip: return
  if c.isNum:
    let m = c.n + w
    if m < 1: return num()
    let d = v.f - c.mu
    result.n = m
    result.mu = c.mu + w*d/m
    result.m2 = c.m2 + w*d*(v.f - result.mu)
  else:
    result.counts[v.s] = c.counts.getOrDefault(v.s) + w

func norm(c: Col, x: float): float =
  let z = (x - c.mu)/(sd(c) + 1e-32)
  1.0/(1.0 + exp(-1.7*max(-3.0, min(3.0, z))))

func mix(i, j: Col, w = 1.0): Col =
  if i.isNum:
    let m = i.n + w*j.n
    if m < 1: return num()
    let d = j.mu - i.mu
    result = Col(isNum: true, n: m,
        mu: (i.n*i.mu + w*j.n*j.mu)/m,
        m2: i.m2 + w*j.m2 + w*d*d*i.n*j.n/m)
  else:
    result = i
    for k, v in j.counts:
      result.counts[k] = i.counts.getOrDefault(k) + w*v

# --- read a CSV into a Data ----------------------------------
func thing(s: string): Cell =
  if s == "?": skip()
  else:
    try: f(parseFloat s)
    except ValueError: Cell(skip: false, s: s)

proc readCsv(path: string): seq[seq[string]] =
  for ln in readFile(path).splitLines:
    let l = ln.strip
    if l.len > 0 and l[0] != '#':
      result.add l.split(',').mapIt(it.strip)

func role(d: var Data, s: string, at: int) =
  d.cols[at] = if s[0] in {'A'..'Z'}: num() else: sym()
  case s[^1]
  of 'X': discard
  of '+', '-', '!':
    d.y.add at
    d.goal[at] = if s[^1] == '+': 1.0 else: 0.0
  else: d.x.add at

func build(names: seq[string], rows: seq[seq[Cell]]): Data =
  result.names = names
  result.rows = rows
  for at, s in names: role(result, s, at)
  for row in rows:
    for at, v in row:
      result.cols[at] = add(result.cols[at], v)

proc data(path: string): Data =
  let raw = readCsv(path)
  build(raw[0], raw[1..^1].mapIt(it.mapIt(thing it)))

# --- distance to ideal ---------------------------------------
func at(row: seq[Cell], i: int): Cell =
  if i < row.len: row[i] else: skip()

func disty(d: Data, row: seq[Cell]): float =
  var s = 0.0
  for i in d.y:
    let c = row.at(i)
    let g = d.goal[i]
    s += pow(abs((if c.skip: 0.0 else: norm(d.cols[i], c.f)) - g), P)
  pow(s/float(d.y.len), 1.0/P)

# --- candidate cuts per x-column -----------------------------
func bin(c: Col, x: float): int = int floor(float(Bins)*norm(c, x))

func cutsAt(c: Col, rows: seq[seq[Cell]],
            ys: seq[float], at: int): seq[Cut] =
  if c.isNum:
    var leaves: Table[int, Col]
    var hi: Table[int, float]
    for i, r in rows:
      let v = r.at(at)
      if not v.skip:
        let k = bin(c, v.f)
        leaves[k] = add(leaves.getOrDefault(k, num()), f(ys[i]))
        hi[k] = max(hi.getOrDefault(k, -Big), v.f)
    var l = num()
    for k in toSeq(leaves.keys).sorted[0..^2]:   # butlast
      l = mix(l, leaves[k])
      result.add Cut(at: at, lo: -Big, hi: hi[k], leaf: l)
  else:
    var leaves: Table[string, Col]
    for i, r in rows:
      let v = r.at(at)
      if not v.skip:
        leaves[v.s] = add(leaves.getOrDefault(v.s, num()), f(ys[i]))
    for s, leaf in leaves:
      result.add Cut(at: at, sv: s, leaf: leaf)

func has(cut: Cut, v: Cell): bool =
  if v.skip: true
  elif cut.sv.len > 0: v.s == cut.sv
  else: cut.lo <= v.f and v.f <= cut.hi

# --- grow every FFT, keep the most accurate ------------------
proc grows(d: Data, y: YFun, root: Data,
           left: int): seq[(string, Tree)] =
  if left > 0:
    let enough = pow(float(root.rows.len), 0.33)
    let ys = d.rows.mapIt(y(it))
    var cs: seq[Cut]
    for i in d.x:
      for c in cutsAt(d.cols[i], d.rows, ys, i):
        if n(c.leaf) > enough: cs.add c
    if cs.len > 0:
      for big in [false, true]:                  # least, then most
        var cut = cs[0]
        for c in cs:
          if (mu(c.leaf) > mu(cut.leaf)) == big: cut = c
        let no = d.rows.filterIt(not has(cut, it.at(cut.at)))
        if no.len > 0:
          for (bias, r) in grows(build(d.names, no), y, root, left-1):
            result.add ($int(big) & bias,
                        Tree(cut: cut, rest: r))
  if result.len == 0:
    var leaf = num()
    for r in d.rows: leaf = add(leaf, f(y(r)))
    result = @[("", Tree(cut: Cut(leaf: leaf), rest: nil))]

func predict(t: Tree, row: seq[Cell]): float =
  if t.rest == nil: mu(t.cut.leaf)
  elif has(t.cut, row.at(t.cut.at)): mu(t.cut.leaf)
  else: predict(t.rest, row)

proc err(t: Tree, rows: seq[seq[Cell]], y: YFun): float =
  var s = 0.0
  for r in rows: s += abs(y(r) - predict(t, r))
  s/float(rows.len)

# --- show the chosen tree ------------------------------------
func rule(d: Data, cut: Cut): string =
  let nm = d.names[cut.at]
  if cut.sv.len > 0: nm & " == " & cut.sv
  elif cut.lo == -Big: nm & " <= " & cut.hi.formatFloat(ffDecimal, 2)
  else: nm & " >= " & cut.lo.formatFloat(ffDecimal, 2)

proc show(d: Data, t: Tree) =
  let l = t.cut.leaf
  if t.rest == nil:
    echo "leaf  d2h ", mu(l).formatFloat(ffDecimal, 2), " n=", int n(l)
  else:
    echo "if ", rule(d, t.cut), " then d2h ",
         mu(l).formatFloat(ffDecimal, 2), " n=", int n(l)
    show(d, t.rest)

proc main() =
  let d = data(File)
  let y: YFun = proc(r: seq[Cell]): float = disty(d, r)
  let trees = grows(d, y, d, Depth).mapIt(it[1])
  show d, trees.foldl(if err(b, d.rows, y) < err(a, d.rows, y): b
                      else: a)

main()
