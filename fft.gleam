//// fft.gleam -- port of fft.lisp (lithp) to Gleam.
//// Min-impurity FFT (fast-and-frugal) trees over CSV data.
//// (c) 2026 Tim Menzies timm@ieee.org, MIT license.
////
//// UNTESTED: no gleam toolchain on the porting host. To run:
////   gleam new fftproj && cd fftproj
////   gleam add simplifile
////   cp fft.gleam src/fftproj.gleam   (rename module main)
////   gleam run
//// Needs the `simplifile` package for file IO; rest is stdlib.
//// Lisp's defmethod num/hash dispatch -> the `Col` variant.
//// Lisp's mixed row cells (num | str | ?) -> the `V` variant.
//// A tree is the FFT chain that `grows` builds: each Node is one
//// cut whose "yes" side exits to a leaf, "no" side continues.

import gleam/dict.{type Dict}
import gleam/float
import gleam/int
import gleam/io
import gleam/list
import gleam/option.{type Option, None, Some}
import gleam/string
import simplifile

// ---- settings ------------------------------------------------
const p = 2.0

const bins = 7

const depth = 4

const big = 1.0e32

const file = "../optimiz/auto93.csv"

// ---- core types ----------------------------------------------
/// A cell value: number, symbol, or missing ("?").
pub type V {
  Num(Float)
  Sym(String)
  Skip
}

/// A column summary: a numeric (n, mu, m2) or a symbol counts dict.
pub type Col {
  NumC(n: Float, mu: Float, m2: Float)
  SymC(Dict(String, Float))
}

/// A split candidate carrying the y-summary of its "yes" group.
pub type Cut {
  NumCut(at: Int, lo: Float, hi: Float, leaf: Col)
  SymCut(at: Int, val: String, leaf: Col)
}

/// An FFT: a leaf y-summary, or a cut whose no-side continues.
pub type Tree {
  Leaf(Col)
  Node(Cut, Tree)
}

pub type Data {
  Data(
    names: List(String),
    x: List(Int),
    y: List(Int),
    goal: Dict(Int, Float),
    cols: Dict(Int, Col),
    rows: List(List(V)),
  )
}

// ---- erlang math (no exp/pow/sqrt in gleam stdlib) -----------
@external(erlang, "math", "exp")
fn exp(x: Float) -> Float

@external(erlang, "math", "pow")
fn pow(x: Float, y: Float) -> Float

@external(erlang, "math", "sqrt")
fn sqrt(x: Float) -> Float

// ---- tiny helpers --------------------------------------------
fn num() -> Col {
  NumC(0.0, 0.0, 0.0)
}

fn sym() -> Col {
  SymC(dict.new())
}

fn mu(c: Col) -> Float {
  case c {
    NumC(_, m, _) -> m
    SymC(_) -> 0.0
  }
}

fn n_of(c: Col) -> Float {
  case c {
    NumC(n, _, _) -> n
    SymC(d) -> list.fold(dict.values(d), 0.0, fn(a, v) { a +. v })
  }
}

fn at_of(c: Cut) -> Int {
  case c {
    NumCut(a, _, _, _) -> a
    SymCut(a, _, _) -> a
  }
}

fn leaf_of(c: Cut) -> Col {
  case c {
    NumCut(_, _, _, l) -> l
    SymCut(_, _, l) -> l
  }
}

fn get(row: List(V), at: Int) -> V {
  case list.drop(row, at) {
    [v, ..] -> v
    [] -> Skip
  }
}

fn nth(xs: List(a), at: Int, default: a) -> a {
  case list.drop(xs, at) {
    [v, ..] -> v
    [] -> default
  }
}

fn butlast(xs: List(a)) -> List(a) {
  case list.reverse(xs) {
    [_, ..t] -> list.reverse(t)
    [] -> []
  }
}

fn r2(x: Float) -> Float {
  int.to_float(float.round(x *. 100.0)) /. 100.0
}

// ---- 1. columns ----------------------------------------------
fn sd(c: Col) -> Float {
  case c {
    NumC(n, _, m2) ->
      case n <. 2.0 {
        True -> 0.0
        False -> sqrt(float.max(0.0, m2) /. { n -. 1.0 })
      }
    SymC(_) -> 0.0
  }
}

fn welford(c: Col, v: Float, w: Float) -> Col {
  case c {
    NumC(n0, mu0, m20) -> {
      let n = n0 +. w
      case n <. 1.0 {
        True -> num()
        False -> {
          let d = v -. mu0
          let mu1 = mu0 +. w *. d /. n
          NumC(n, mu1, m20 +. w *. d *. { v -. mu1 })
        }
      }
    }
    SymC(_) -> c
  }
}

fn add_w(c: Col, v: V, w: Float) -> Col {
  case v, c {
    Skip, _ -> c
    Num(x), NumC(_, _, _) -> welford(c, x, w)
    Sym(s), SymC(d) ->
      SymC(dict.upsert(d, s, fn(o) {
        case o {
          Some(k) -> k +. w
          None -> w
        }
      }))
    _, _ -> c
  }
}

fn add(c: Col, v: V) -> Col {
  add_w(c, v, 1.0)
}

fn norm(c: Col, v: Float) -> Float {
  case c {
    NumC(_, m, _) -> {
      let z = { v -. m } /. { sd(c) +. 1.0e-32 }
      1.0 /. { 1.0 +. exp(-1.7 *. float.max(-3.0, float.min(3.0, z))) }
    }
    SymC(_) -> v
  }
}

fn mix(i: Col, j: Col, w: Float) -> Col {
  case i, j {
    NumC(ni, mui, m2i), NumC(nj, muj, m2j) -> {
      let m = ni +. w *. nj
      let d = muj -. mui
      case m <. 1.0 {
        True -> num()
        False ->
          NumC(
            m,
            { ni *. mui +. w *. nj *. muj } /. m,
            m2i +. w *. m2j +. w *. d *. d *. ni *. nj /. m,
          )
      }
    }
    SymC(a), SymC(b) ->
      SymC(dict.fold(b, a, fn(acc, k, v) {
        dict.upsert(acc, k, fn(o) {
          case o {
            Some(x) -> x +. w *. v
            None -> w *. v
          }
        })
      }))
    _, _ -> i
  }
}

// ---- 2. data -------------------------------------------------
fn col(d: Data, at: Int) -> Col {
  let assert Ok(c) = dict.get(d.cols, at)
  c
}

fn goal_get(d: Data, at: Int) -> Float {
  let assert Ok(g) = dict.get(d.goal, at)
  g
}

fn first_char(s: String) -> String {
  case string.pop_grapheme(s) {
    Ok(#(c, _)) -> c
    Error(_) -> ""
  }
}

fn last_char(s: String) -> String {
  string.slice(s, string.length(s) - 1, 1)
}

fn is_upper(ch: String) -> Bool {
  string.uppercase(ch) == ch && string.lowercase(ch) != ch
}

fn role(d: Data, s: String, at: Int) -> Data {
  let c = case is_upper(first_char(s)) {
    True -> num()
    False -> sym()
  }
  let cols = dict.insert(d.cols, at, c)
  case last_char(s) {
    "X" -> Data(..d, cols: cols)
    "+" ->
      Data(
        ..d,
        cols: cols,
        y: list.append(d.y, [at]),
        goal: dict.insert(d.goal, at, 1.0),
      )
    "-" | "!" ->
      Data(
        ..d,
        cols: cols,
        y: list.append(d.y, [at]),
        goal: dict.insert(d.goal, at, 0.0),
      )
    _ -> Data(..d, cols: cols, x: list.append(d.x, [at]))
  }
}

fn build(names: List(String), rows: List(List(V))) -> Data {
  let init = Data(names, [], [], dict.new(), dict.new(), [])
  let d = list.index_fold(names, init, fn(acc, name, at) { role(acc, name, at) })
  let cols =
    list.fold(rows, d.cols, fn(cs, row) {
      list.index_fold(row, cs, fn(cc, v, at) {
        case dict.get(cc, at) {
          Ok(c) -> dict.insert(cc, at, add(c, v))
          Error(_) -> cc
        }
      })
    })
  Data(..d, cols: cols, rows: rows)
}

fn thing(s: String) -> V {
  case s {
    "?" -> Skip
    _ ->
      case float.parse(s) {
        Ok(f) -> Num(f)
        Error(_) ->
          case int.parse(s) {
            Ok(k) -> Num(int.to_float(k))
            Error(_) -> Sym(s)
          }
      }
  }
}

fn cells(line: String) -> List(String) {
  string.split(line, ",") |> list.map(string.trim)
}

fn read_csv(path: String) -> List(List(String)) {
  let assert Ok(txt) = simplifile.read(path)
  string.split(txt, "\n")
  |> list.map(string.trim)
  |> list.filter(fn(l) { l != "" && !string.starts_with(l, "#") })
  |> list.map(cells)
}

fn data(path: String) -> Data {
  let assert [header, ..body] = read_csv(path)
  build(header, list.map(body, fn(r) { list.map(r, thing) }))
}

// ---- 3. discretization ---------------------------------------
fn bin(c: Col, v: Float) -> Int {
  float.truncate(int.to_float(bins) *. norm(c, v))
}

fn cuts_at(c: Col, rows: List(List(V)), ys: List(Float), at: Int) -> List(Cut) {
  case c {
    NumC(_, _, _) -> {
      let #(b, hi) =
        list.fold(list.zip(rows, ys), #(dict.new(), dict.new()), fn(acc, ry) {
          let #(bmap, himap) = acc
          let #(r, y1) = ry
          case get(r, at) {
            Num(v) -> {
              let k = bin(c, v)
              let cur = case dict.get(bmap, k) {
                Ok(cc) -> cc
                Error(_) -> num()
              }
              let oldhi = case dict.get(himap, k) {
                Ok(h) -> h
                Error(_) -> 0.0 -. big
              }
              #(
                dict.insert(bmap, k, add(cur, Num(y1))),
                dict.insert(himap, k, float.max(oldhi, v)),
              )
            }
            _ -> acc
          }
        })
      let keys = dict.keys(b) |> list.sort(int.compare)
      let #(_, out) =
        list.fold(butlast(keys), #(num(), []), fn(st, k) {
          let #(l, acc) = st
          let leaf = mix(l, nth_col(b, k), 1.0)
          let h = case dict.get(hi, k) {
            Ok(v) -> v
            Error(_) -> 0.0
          }
          #(leaf, [NumCut(at, 0.0 -. big, h, leaf), ..acc])
        })
      list.reverse(out)
    }
    SymC(_) -> {
      let b =
        list.fold(list.zip(rows, ys), dict.new(), fn(bmap, ry) {
          let #(r, y1) = ry
          case get(r, at) {
            Sym(s) -> {
              let cur = case dict.get(bmap, s) {
                Ok(cc) -> cc
                Error(_) -> num()
              }
              dict.insert(bmap, s, add(cur, Num(y1)))
            }
            _ -> bmap
          }
        })
      dict.fold(b, [], fn(acc, s, leaf) { [SymCut(at, s, leaf), ..acc] })
    }
  }
}

fn nth_col(d: Dict(Int, Col), k: Int) -> Col {
  case dict.get(d, k) {
    Ok(c) -> c
    Error(_) -> num()
  }
}

fn cuts(d: Data, rows: List(List(V)), y: fn(List(V)) -> Float) -> List(Cut) {
  let ys = list.map(rows, y)
  list.flat_map(d.x, fn(at) { cuts_at(col(d, at), rows, ys, at) })
}

// ---- 4. grow trees -------------------------------------------
fn mink(xs: List(Float)) -> Float {
  let count = int.to_float(list.length(xs))
  pow(
    list.fold(xs, 0.0, fn(a, x) { a +. pow(float.absolute_value(x), p) })
      /. count,
    1.0 /. p,
  )
}

fn disty(d: Data, row: List(V)) -> Float {
  mink(
    list.map(d.y, fn(at) {
      let g = goal_get(d, at)
      case get(row, at) {
        Num(x) -> norm(col(d, at), x) -. g
        _ -> 0.0 -. g
      }
    }),
  )
}

fn has(cut: Cut, v: V) -> Bool {
  case cut, v {
    _, Skip -> True
    NumCut(_, lo, hi, _), Num(x) -> lo <=. x && x <=. hi
    SymCut(_, val, _), Sym(s) -> s == val
    _, _ -> False
  }
}

fn pick(cs: List(Cut), keep: fn(Float, Float) -> Bool) -> Cut {
  let assert [head, ..] = cs
  list.fold(cs, head, fn(best, c) {
    case keep(mu(leaf_of(c)), mu(leaf_of(best))) {
      True -> c
      False -> best
    }
  })
}

fn splits(
  d: Data,
  root: Data,
  y: fn(List(V)) -> Float,
) -> List(#(String, Cut)) {
  let enough = pow(int.to_float(list.length(root.rows)), 0.33)
  let cs =
    cuts(d, d.rows, y)
    |> list.filter(fn(c) { n_of(leaf_of(c)) >. enough })
  case cs {
    [] -> []
    _ ->
      [#("0", fn(a, b) { a <. b }), #("1", fn(a, b) { a >. b })]
      |> list.filter_map(fn(bp) {
        let #(bit, keep) = bp
        let cut = pick(cs, keep)
        let no =
          list.filter(d.rows, fn(r) { !has(cut, get(r, at_of(cut))) })
        case no {
          [] -> Error(Nil)
          _ -> Ok(#(bit, cut))
        }
      })
  }
}

fn adds_y(rows: List(List(V)), y: fn(List(V)) -> Float) -> Col {
  list.fold(rows, num(), fn(c, r) { add(c, Num(y(r))) })
}

fn grows(
  d: Data,
  y: fn(List(V)) -> Float,
  root: Data,
  d_left: Int,
) -> List(#(String, Tree)) {
  let sub = case d_left > 0 {
    True ->
      list.flat_map(splits(d, root, y), fn(s) {
        let #(bit, cut) = s
        let no = list.filter(d.rows, fn(r) { !has(cut, get(r, at_of(cut))) })
        let kid = build(d.names, no)
        list.map(grows(kid, y, root, d_left - 1), fn(bt) {
          let #(bias, r) = bt
          #(bit <> bias, Node(cut, r))
        })
      })
    False -> []
  }
  case sub {
    [] -> [#("", Leaf(adds_y(d.rows, y)))]
    _ -> sub
  }
}

// ---- 5. use trees --------------------------------------------
fn predict(t: Tree, row: List(V)) -> Float {
  case t {
    Leaf(c) -> mu(c)
    Node(cut, rest) ->
      case has(cut, get(row, at_of(cut))) {
        True -> mu(leaf_of(cut))
        False -> predict(rest, row)
      }
  }
}

fn err(t: Tree, rows: List(List(V)), y: fn(List(V)) -> Float) -> Float {
  list.fold(rows, 0.0, fn(a, r) {
    a +. float.absolute_value(y(r) -. predict(t, r))
  })
  /. int.to_float(list.length(rows))
}

fn tune(
  cands: List(Tree),
  rows: List(List(V)),
  y: fn(List(V)) -> Float,
) -> Tree {
  let assert [head, ..] = cands
  list.fold(cands, head, fn(best, t) {
    case err(t, rows, y) <. err(best, rows, y) {
      True -> t
      False -> best
    }
  })
}

fn rule(d: Data, cut: Cut) -> String {
  let name = nth(d.names, at_of(cut), "")
  case cut {
    SymCut(_, val, _) -> name <> " == " <> val
    NumCut(_, lo, hi, _) ->
      case lo == 0.0 -. big {
        True -> name <> " <= " <> float.to_string(r2(hi))
        False -> name <> " >= " <> float.to_string(r2(lo))
      }
  }
}

fn show(d: Data, t: Tree) -> Nil {
  case t {
    Leaf(c) ->
      io.println(
        "leaf  d2h "
        <> float.to_string(r2(mu(c)))
        <> " n="
        <> int.to_string(float.truncate(n_of(c))),
      )
    Node(cut, rest) -> {
      let l = leaf_of(cut)
      io.println(
        "if "
        <> rule(d, cut)
        <> " then d2h "
        <> float.to_string(r2(mu(l)))
        <> " n="
        <> int.to_string(float.truncate(n_of(l))),
      )
      show(d, rest)
    }
  }
}

// ---- 6. main -------------------------------------------------
pub fn main() {
  let d = data(file)
  let y = fn(r) { disty(d, r) }
  let trees = grows(d, y, d, depth) |> list.map(fn(bt) { bt.1 })
  show(d, tune(trees, d.rows, y))
}
