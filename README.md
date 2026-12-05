# KF-Classification-Application

Apply the Holder failure-set classification to scalar OU / Kalman filters:
a classifier tool, third-party filter audits, and application pilots.

## What the tool does

Take a scalar stationary linear filter of an Ornstein–Uhlenbeck signal,
described by a gain family `theta -> G(theta)`, and a fixed error-variance
tolerance `R2`. As the swept parameter `theta` varies, the filter's
steady-state error variance traces a curve `sigma2(theta)`. The **failure
set** is

```
F(R2) = { theta : sigma2(theta) > R2 }
```

— the parameter values at which the filter fails its tolerance.

This tool returns the **shape** of that failure set, computed from the
curve's finite signature (endpoint limits, turning-point values, and the
two approach directions), using the Theorem 1.2 construction of the
thesis:

- **Empty** — the filter meets its tolerance everywhere
- **All** — it fails everywhere
- **lower ray** — it fails for small `theta`, up to a crossing
- **upper ray** — it fails for large `theta`, from a crossing on
- **two rays** — it fails at both ends and passes in the middle
- **window** — it fails only inside a bounded interval: it can pass a
  spot check on both sides of the window and still fail in between
- **mixed** — a ray combined with one or more bounded windows

It also returns the failure components (the actual `theta` intervals),
the turning points, and the endpoint limits with their approach
directions.

The underlying model, for a constant gain `G` and precision `Pi`, is

```
sigma2(G, Pi) = (sig + G^2 / (2 * Pi)) / (lam + G)
```

with the thesis worked-example defaults `lam = 1`, `sig = 0.01`.

### Sweeps included

| sweep      | swept parameter | gain family                          |
|------------|-----------------|--------------------------------------|
| `prior`    | `Pi_0`          | `G = c * Pi / (Pi + Pi_0)`           |
| `coupling` | `c`             | `G = c * Pi / (Pi + Pi_0)`           |
| `hill`     | `Pi_0`          | Hill-type gain                       |
| `tanh`     | `Pi_0`          | tanh-saturating gain                 |
| `exp`      | `Pi_0`          | exponential-saturating gain          |
| `precision`| `Pi`            | `G = c * Pi / (Pi + Pi_0)`           |

## Install and run

Requires Python 3 with `numpy` and `scipy` (`pytest` for the tests):

```sh
pip install -r requirements.txt
```

Classify a failure set:

```sh
python -m kfclass.cli classify --sweep prior --Pi 60 --R2 0.008610330811826106
```

Print only the finite signature of a sweep curve:

```sh
python -m kfclass.cli signature --sweep prior --Pi 60
```

Add `--json` to `classify` (or `signature`) for machine-readable output.

### Worked example (verified output)

The command above is Proposition 4.2, case P2 of the thesis, at the
recorded tolerance `R2 = 0.008610330811826106`. Its actual output:

```
sweep: prior  (Pi=60, Pi0=1, c=1)
R2 = 0.008610330812
class: two rays
failure components (theta):
  (1e-250, 12.02343302)
  (239.733999, 1e+250)
L_minus (theta -> 0)   : 0.009166666667  (approach: below)
L_plus  (theta -> inf) : 0.01  (approach: below)
limit check            : [True, True]
turning points:
  min at theta = 64.16198487, sigma2 = 0.008053994957
critical values: 0.009166666667, 0.01, 0.008053994957
```

Reading it: at this tolerance the filter fails for small `Pi_0` and for
large `Pi_0`, and passes in between — a two-ray failure set. The failure
components match the verification record (`t8_3.json`) for this case.

### Reproduction and tests

```sh
python examples/prop42_reproduction.py   # Prop 4.2 P1/P2/P3 + Prop 5.2 rows vs the verification record
python -m pytest tests/                  # the same rows as pytest cases, plus model sanity tests
```

At v0 the reproduction script matches the verification record on
27/27 rows, and the test suite passes 17/17. With the v0.2 audits
(Epstein 2008, Sinopoli 2004, Mo & Sinopoli 2008) the full suite is
now 125 tests, all passing.

## Source and credit

- Thesis: John Holder (2026). Concept DOI:
  [10.5281/zenodo.23439074](https://doi.org/10.5281/zenodo.23439074)
- Verification repository (the classifier code in `kfclass/core.py` is
  adapted from its Task 8 classifier, `classification/t8_common.py`, and
  the test rows come from its `classification/results/t8_3.json`):
  https://github.com/RedWing-Duck/Bounded-Failure-Window

## Applications

- **Filter audit / diagnostic.** Run the classifier over a published or
  in-house scalar filter model across a parameter sweep. A window,
  two-ray, or mixed class is a concrete, checkable finding about where
  that filter fails — including failures that spot checks at single
  parameter values would miss.
- **Tuning.** The class tells an engineer more than pass/fail at one
  setting: a threshold says where the safe side is, a window says which
  band to avoid or jump over, and two rays say the safe region is in
  the middle.
- **Benchmark for new filter methods.** New scalar filter designs can be
  run through the same classification, so their failure behaviour is
  reported in a common, comparable form instead of a single error number.

## Status and scope

Honest limits, stated plainly:

- **Scalar only.** The classification covers scalar stationary linear
  OU filters. Real systems are usually multivariate; the honest use
  here is on genuinely scalar channels or subsystems, or on scalar
  reductions used as a diagnostic — not as a claim about a full
  multivariate system.
- The classes are computed by the thesis Theorem 1.2 construction from
  the curve's finite signature, located numerically (root-finding on a
  pre-registered grid, as in the source verification work).
- **Some class sets in the thesis rest on numerical evidence, not
  proof** — in particular the class sets of sampled relays and
  two-stage gains. This tool computes; it does not by itself prove.
- v0 is a command-line tool and a small Python package. There is no
  GUI and no plotting yet.

## Roadmap

- **v0.2 — third-party model audits.** Apply the classifier to
  published scalar filter models by other authors and publish short,
  checkable audit notes (the pattern already used for the DSM Kalman
  filter benchmark in the thesis work).
  - ✅ First audit complete: Epstein, Shi, Tiwari & Murray (2008),
    Example 14 — the paper's published `Pbar = 1.519`, `kmin = 2`,
    `kmax = 3`, and `X* = 1.7174` at tolerance `M = 6.25` all
    reproduced from its published parameters, with an honest
    analogue reading in classification terms:
    [audits/EPSTEIN-2008-AUDIT.md](audits/EPSTEIN-2008-AUDIT.md)
    (code in `audits/epstein2008.py`, runnable check
    `python audits/run_epstein2008.py`).
  - ✅ Second audit complete: Sinopoli, Schenato, Franceschetti,
    Poolla, Jordan & Sastry (2004), scalar case — the published
    critical arrival probability `lam_c = 0.36` for `A = −1.25`,
    `C = 1`, `Q = 1`, `R = 2.5` reproduced exactly, the MARE bound
    curve and Monte Carlo of the random recursion computed, and
    the finite-tolerance classification edges `lam*(R2)` shown
    decreasing to `lam_c` as `R2` grows:
    [audits/SINOPOLI-2004-AUDIT.md](audits/SINOPOLI-2004-AUDIT.md)
    (code in `audits/sinopoli2004.py`, runnable check
    `python audits/run_sinopoli2004.py`).
  - ✅ Counterexample harness set up, first-run verdict
    **established**: Mo & Sinopoli (2008), Section V — for
    `A = diag(2, −2)` with rank-one `C = [[1,1],[1,1]]`, the
    published critical value `pc = 15/16` (not the naive `3/4`)
    was tested against a `C = I` control; the deterministic MARE
    pattern and a Monte Carlo probe both reproduce the published
    contrast:
    [audits/MO-SINOPOLI-2008-SETUP.md](audits/MO-SINOPOLI-2008-SETUP.md)
    (code in `audits/mo_sinopoli2008.py`, runnable harness
    `python audits/run_mo_sinopoli2008.py`).
- **v0.3 — a real-data pilot.** One real scalar dataset, end to end:
  fit the OU/filter model, sweep, classify, and report what the
  failure-set shape says about that system.

## License

License: to be decided by the author.
