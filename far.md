# Far.py: related work

Far.py optimizes by *peeling*: project examples best-to-worst
along a FastMap axis[^faloutsos1995fastmap], drop the worst
fraction, keep the survivors, repeat. It is **pool-based** (a
fixed set of unlabeled rows; the algorithm chooses which few to
label), **label-frugal** (only survivors pay the cost of a `y`
evaluation), and **mixed-type** (FastMap distance handles numeric
and symbolic columns alike).  The methods below share Far's
*drop-worst-keep-survivors* skeleton but each differs on at least
one of those three axes. None is a fair empirical baseline; they
are cited to position the work, not to benchmark against.

## The methods, in brief

**PRIM** (Patient Rule Induction Method)[^friedman1999bump].
Bump-hunting: finds a high-mean "box" by peeling a small fraction
α (≈0.05–0.1) off one axis-aligned face per step, then optionally
"pastes" back. Closest ancestor — Far's per-pass drop *is* PRIM's
α. But PRIM peels attribute boundaries one column at a time and
assumes every label is free.

**Cross-Entropy Method** (CEM)[^rubinstein2004cem]. Keep the
elite ρ-quantile, refit a sampling distribution, resample,
repeat. Chases the good region like Far, but *synthesizes* fresh
samples each round (membership-query) and assumes free
evaluations.

**Successive Halving[^jamieson2016sha] /
Hyperband[^li2017hyperband].** Sample many configs, give each a
small compute budget, keep the top fraction, give survivors more
budget, repeat. The thing peeled is *compute per config*, not a
region of data. Vanilla Hyperband is modelless and samples
configs from the space (query synthesis), not from a pool.
BOHB[^falkner2018bohb] / DEHB[^awad2021dehb] add a surrogate
model on top.

**Racing (irace[^lopezibanez2016irace], Hoeffding
races[^maron1994hoeffding]).** Eliminate inferior candidates as
statistical evidence accumulates; survivors race on. Like Far it
discards losers early, but candidates are algorithm configs
evaluated on free instances, not pool members bought under a
label budget.

**Truncation selection in (μ,λ)-ES / CMA-ES[^hansen2001cmaes].**
Each generation keep the top fraction, discard the rest, mutate
survivors. Hardwired to continuous numeric search (Gaussian
mutation, covariance adaptation) — no native mixed/symbolic
types, and labels (fitness calls) are assumed cheap.

## How Far differs

| Axis | Others | Far.py |
|------|--------|--------|
| Label cost | free / cheap | frugal — only survivors labeled |
| Query mode | synthesis or config-space | pool-based selection |
| Cut geometry | axis-aligned box / numeric mutation | FastMap projection hyperplane |
| Data types | mostly numeric | numeric + symbolic |

One-line story: *we revive PRIM's peeling but make it label-cheap,
pool-based, and geometry-driven via a FastMap projection.*

## Citations (MLA)

[^awad2021dehb]: Awad, Noor, Neeratyoy Mallik, and Frank Hutter. "DEHB:
Evolutionary Hyperband for Scalable, Robust and Efficient Hyperparameter
Optimization." *Proceedings of IJCAI*, 2021, pp. 2147–2153.

[^faloutsos1995fastmap]: Faloutsos, Christos, and King-Ip Lin. "FastMap: A Fast
Algorithm for Indexing, Data-Mining and Visualization of Traditional and
Multimedia Datasets." *Proceedings of ACM SIGMOD*, 1995, pp. 163–174.

[^falkner2018bohb]: Falkner, Stefan, Aaron Klein, and Frank Hutter. "BOHB:
Robust and Efficient Hyperparameter Optimization at Scale." *Proceedings of
ICML*, 2018, pp. 1437–1446.

[^friedman1999bump]: Friedman, Jerome H., and Nicholas I. Fisher. "Bump Hunting
in High-Dimensional Data." *Statistics and Computing*, vol. 9, no. 2, 1999, pp.
123–143.

[^hansen2001cmaes]: Hansen, Nikolaus, and Andreas Ostermeier. "Completely
Derandomized Self-Adaptation in Evolution Strategies." *Evolutionary
Computation*, vol. 9, no. 2, 2001, pp. 159–195.

[^jamieson2016sha]: Jamieson, Kevin, and Ameet Talwalkar. "Non-stochastic Best
Arm Identification and Hyperparameter Optimization." *Proceedings of AISTATS*,
2016, pp. 240–248.

[^li2017hyperband]: Li, Lisha, et al. "Hyperband: A Novel Bandit-Based Approach
to Hyperparameter Optimization." *Journal of Machine Learning Research*, vol.
18, no. 1, 2017, pp. 6765–6816.

[^lopezibanez2016irace]: López-Ibáñez, Manuel, et al. "The irace Package:
Iterated Racing for Automatic Algorithm Configuration." *Operations Research
Perspectives*, vol. 3, 2016, pp. 43–58.

[^maron1994hoeffding]: Maron, Oden, and Andrew W. Moore. "Hoeffding Races:
Accelerating Model Selection Search for Classification and Function
Approximation." *Advances in Neural Information Processing Systems (NeurIPS)*,
1994, pp. 59–66.

[^rubinstein2004cem]: Rubinstein, Reuven Y., and Dirk P. Kroese. *The
Cross-Entropy Method: A Unified Approach to Combinatorial Optimization,
Monte-Carlo Simulation and Machine Learning.* Springer, 2004.

## Citations (BibTeX)

```bibtex
@article{friedman1999bump,
  author  = {Friedman, Jerome H. and Fisher, Nicholas I.},
  title   = {Bump Hunting in High-Dimensional Data},
  journal = {Statistics and Computing},
  volume  = {9},
  number  = {2},
  pages   = {123--143},
  year    = {1999}
}

@book{rubinstein2004cem,
  author    = {Rubinstein, Reuven Y. and Kroese, Dirk P.},
  title     = {The Cross-Entropy Method: A Unified Approach to Combinatorial
               Optimization, Monte-Carlo Simulation and Machine Learning},
  publisher = {Springer},
  year      = {2004}
}

@article{li2017hyperband,
  author  = {Li, Lisha and Jamieson, Kevin and DeSalvo, Giulia and
             Rostamizadeh, Afshin and Talwalkar, Ameet},
  title   = {Hyperband: A Novel Bandit-Based Approach to Hyperparameter
             Optimization},
  journal = {Journal of Machine Learning Research},
  volume  = {18},
  number  = {1},
  pages   = {6765--6816},
  year    = {2017}
}

@inproceedings{jamieson2016sha,
  author    = {Jamieson, Kevin and Talwalkar, Ameet},
  title     = {Non-stochastic Best Arm Identification and Hyperparameter
               Optimization},
  booktitle = {Proceedings of AISTATS},
  pages     = {240--248},
  year      = {2016}
}

@inproceedings{falkner2018bohb,
  author    = {Falkner, Stefan and Klein, Aaron and Hutter, Frank},
  title     = {{BOHB}: Robust and Efficient Hyperparameter Optimization at Scale},
  booktitle = {Proceedings of ICML},
  pages     = {1437--1446},
  year      = {2018}
}

@inproceedings{awad2021dehb,
  author    = {Awad, Noor and Mallik, Neeratyoy and Hutter, Frank},
  title     = {{DEHB}: Evolutionary Hyperband for Scalable, Robust and Efficient
               Hyperparameter Optimization},
  booktitle = {Proceedings of IJCAI},
  pages     = {2147--2153},
  year      = {2021}
}

@article{lopezibanez2016irace,
  author  = {L{\'o}pez-Ib{\'a}{\~n}ez, Manuel and Dubois-Lacoste, J{\'e}r{\'e}mie
             and P{\'e}rez C{\'a}ceres, Leslie and Birattari, Mauro and
             St{\"u}tzle, Thomas},
  title   = {The irace Package: Iterated Racing for Automatic Algorithm
             Configuration},
  journal = {Operations Research Perspectives},
  volume  = {3},
  pages   = {43--58},
  year    = {2016}
}

@inproceedings{maron1994hoeffding,
  author    = {Maron, Oden and Moore, Andrew W.},
  title     = {Hoeffding Races: Accelerating Model Selection Search for
               Classification and Function Approximation},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  pages     = {59--66},
  year      = {1994}
}

@article{hansen2001cmaes,
  author  = {Hansen, Nikolaus and Ostermeier, Andreas},
  title   = {Completely Derandomized Self-Adaptation in Evolution Strategies},
  journal = {Evolutionary Computation},
  volume  = {9},
  number  = {2},
  pages   = {159--195},
  year    = {2001}
}

@inproceedings{faloutsos1995fastmap,
  author    = {Faloutsos, Christos and Lin, King-Ip},
  title     = {{FastMap}: A Fast Algorithm for Indexing, Data-Mining and
               Visualization of Traditional and Multimedia Datasets},
  booktitle = {Proceedings of ACM SIGMOD},
  pages     = {163--174},
  year      = {1995}
}
```
