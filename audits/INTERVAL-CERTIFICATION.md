# Interval certification of the turning-point scan

**Status:** design note written before the code (2026-12-09); the
results section at the end is filled in after the build, from the
runs actually made. Code: `kfclass/interval.py`; tests:
`tests/test_interval_certification.py`.

## Why

The classifier of `kfclass/core.py` finds turning points by sampling
the derivative's sign on a floating-point grid. The 2026-12-09 review
showed what that costs: a narrow window can fall between grid points,
 and at `Pi = 1e80` the derivative underflows to exactly 0.0 on every
grid point, which (before the Phase 1 fix) silently produced a
false-safe **Empty**. Phase 1 made the scan *honest* — undetermined
pieces are flagged in `unresolved` instead of silently trusted — but
a flag is not a proof. This note designs, and the module implements,
the stronger statement, for the sweep families listed below:

> **Guarantee (exact wording, used everywhere it is claimed).**
> For a supported sweep family and parameters, the certified scan's
> turning-point list is complete **within the scanned log range**
> `x = log10(theta) in [grid_lo, grid_hi]`: every sub-range reported
> as *certified empty* provably contains no turning point, and every
> turning point in the scanned range lies in one of the returned
> enclosures or in a region explicitly reported as *unresolved*.
> The guarantee is conditional on the interval implementations of
> the families' derivatives in `kfclass/interval.py` being correct
> interval extensions of the same closed-form derivatives the float
> code evaluates, and on the libm elementary functions meeting the
> error bounds stated below. The endpoint limits `L_minus` /
> `L_plus` are **not** certified: they remain the asymptotic float
> evaluations of `kfclass.core._lim`, exactly as in `analyse()`.

No certification is claimed for any family, parameter set, or
sub-range that the scan returns as unresolved.

## Method, from the sources opened for this note

Sources actually opened and read for this design (not cited from
memory):

1. "Interval arithmetic", *Algorithm* (algorithm.tamnd.com) —
   interval operations with the lower end rounded toward -inf and
   the upper toward +inf (IEEE 754 directed rounding); the
   fundamental theorem of interval arithmetic (Moore): if every
   operation is inclusion-isotone, the natural interval extension
   `F(X)` contains the whole range `{f(x) : x in X}`; the dependency
   problem (repeated occurrences of one variable are treated as
   independent, so enclosures overestimate, e.g. `X - X != 0`); the
   portable outward-rounding fallback — round to nearest, then step
   one ulp outward with `nextafter`, valid because a
   round-to-nearest result is within half an ulp of the exact one —
   and its caveat that this "requires that math.exp is accurate to
   within one ulp; that is an assumption about the C library, not a
   consequence of IEEE 754". Also: subdivision reduces the natural
   extension's overestimation, and IEEE 1788-2015 standardises the
   set-based interval model. The page's reference list points to
   Moore, Kearfott & Cloud, *Introduction to Interval Analysis*
   (SIAM, 2009) and Rump, "Verification methods" (Acta Numerica
   19, 2010).
2. "Interval Newton method", *Algorithm* (algorithm.tamnd.com) —
   the operator `N(X) = m - f(m)/F'(X)`; every zero in `X` lies in
   `N(X)`; if `N(X) subseteq X` and `0 not in F'(X)` the zero in
   `X` exists and is unique; the exclusion test (its line L4): if
   `0 not in F(X)` then `f` has no zero in `X`; boxes that cannot
   be decided are bisected; multiple/degenerate zeros end up in
   boxes labelled only "possible" — the method never claims
   uniqueness wrongly, but cannot always prove it. Its correctness
   section proves the no-zero-is-lost lemma from the mean value
   theorem and states the same libm caveat for `exp`.
3. Gau & Stadtherr, "Nonlinear parameter estimation using interval
   analysis" and "Computation of reactive azeotropes" (AIChE/FOCAPO
   1998, academicweb.nd.edu) — the interval Newton / generalised
   bisection method of Kearfott (1987), implemented in INTBIS
   (Kearfott & Novoa, 1990): computed endpoints are rounded outward
   to guarantee the enclosure; if `N(k) subseteq X(k)` there is a
   unique zero in `X(k)` (Neumaier 1990; Kearfott 1996); otherwise
   the box is bisected. This is the classical branch-and-bound
   pattern the scan below follows.
4. IntervalArithmetic.jl API documentation (docs.juliahub.com) —
   a production validated-numerics library: IEEE 1788-2015
   set-based flavour, correct rounding of interval operations by
   default. (Read for practice, not used: this project adds no
   third-party dependency, per the design constraint below.)

### The design that follows from them

- **Interval type.** A pair of binary64 floats `[lo, hi]`, every
  operation computed in round-to-nearest and then widened outward
  with `math.nextafter`: one ulp for `+`, `-`, `*`, `/` and `sqrt`
  (IEEE 754 correctly rounded, so the float result is within half
  an ulp of exact and one step covers it); two ulps for `exp`,
  `pow10` and `log10`, and four for `tanh` (libm functions are not
  IEEE-required to be correctly rounded; the widening covers a
  documented-assumption error of at most that many ulps — the same
  assumption the sources make explicit for `exp`). `tanh` and the
  `sech^2` factor are in fact evaluated through `exp` (monotone
  formulas), so their enclosures rest on the `exp` assumption plus
  the widened rational operations. Overflow is not an error:
  endpoints may become `+/-inf`, which stays a valid (looser)
  enclosure; a NaN anywhere collapses the result to the whole line,
  which is conservative and can never certify anything.
- **Exclusion test.** The scan works on cells in
  `x = log10(theta)`. For a cell `X`, the theta-cell is the
  outward-rounded `10**X`, and the family's interval derivative
  `Df` is evaluated on it. If `0 not in Df`, the cell is
  **certified empty**: by the fundamental theorem the enclosure
  contains the derivative's whole range on the cell, so the
  derivative never vanishes there — no turning point. This is the
  exclusion test of source 2, applied to the derivative.
- **Bisection, then enclosure.** A cell whose enclosure straddles 0
  is bisected, down to a stated minimum width (`min_width`,
  default 1e-8 dex). A maximal run
  of undecided cells flanked by certified cells of *opposite*
  derivative sign brackets at least one turning point (the
  derivative is continuous on `theta > 0` for every supported
  family — each is a composition of elementary functions there);
  the bracket is then shrunk by certified bisection — the sign at
  each midpoint is itself certified by a point interval
  evaluation — to a stated tolerance (`tol`, default 1e-9 dex),
  or reported at whatever width the bisection reached. Existence
  is certified by the intermediate value theorem from the two
  certified endpoint signs; no interval Newton step is needed in
  one dimension with a sign bracket, and none is claimed. (Source
  2's `N(X) subseteq X` existence/uniqueness test would need an
  interval *second* derivative of the sweep curve, which this
  project does not have; uniqueness inside an enclosure is
  therefore **not** claimed — two turning points closer than the
  enclosure width would be reported as one enclosure. In the
  supported families the float scan and the analytic form of the
  derivatives — a single factor `dsigma2_dG` that vanishes at most
  once, times a gain factor of fixed sign, plus for the precision
  family a sum analysed the same way — make that a stated
  limitation, not a hidden one.)
- **Unresolved is a result, not a failure.** A cell that still
  straddles 0 at the minimum width is reported in `unresolved`
  with its reason, never dropped and never certified. Two reasons
  occur in practice:
  - *Genuine ambiguity at the floor:* the enclosure is too loose
    to decide at `min_width` (dependency-problem overestimation).
  - *Underflow (representational):* the enclosure has an endpoint
    that is exactly `0.0`. This happens when the true derivative
    magnitude falls below the binary64 subnormal range
    (~5e-324): e.g. the `exp` family's gain factor
    `exp(-Pi/theta) * Pi/theta**2` for `Pi/theta >~ 745`. The
    tightest binary64 enclosure of such a quantity necessarily
    has 0 as an endpoint, so its sign — though mathematically
    strict — cannot be certified in binary64 interval arithmetic.
    Such cells are subdivided only to a coarser floor
    (`UNDERFLOW_FLOOR`, 0.01 dex) and then reported unresolved
    with this reason. A scaled (log-magnitude) interval
    representation could certify them; it is a different number
    system and out of scope here.

## Scope decision

Certified families, all built beside (not by modifying) the float
builders in `kfclass/core.py`, each derivative factoring as the
float one does:

- the fixed-`Pi` gain families — **prior, coupling, tanh, exp,
  hill** — whose derivative is
  `dsigma2_dG(G(theta), Pi) * dgain(theta)`, both factors
  interval-evaluable with `+`, `-`, `*`, `/`, `sqrt`-free rational
  operations plus `exp`/`tanh` for the saturating families;
- **precision** — assessed as the task required: its derivative is
  the chain-rule sum
  `dsigma2_dG(G(p), p) * dG/dp - G(p)**2 / (2 p**2 (lam + G(p)))`,
  the *same* elementary operations on the *same* machinery (the
  swept variable simply occurs in both factors). **Included.**
  The dependency overestimation is larger (the variable occurs
  more often), which costs bisection depth, not correctness;
- **hill_precision** — the showcase's fourth shape (Hill gain,
  n = 2, inside the precision sweep, `showcase/make_figures.py`):
  same chain-rule structure, `r = (Pi0/p)**2` by an interval
  square. **Included**, so all four showcase shapes are in the
  equivalence gate.

Algebraically equivalent, overflow-scaled forms are used where the
naive form overflows before it can certify: the Hill family's
interval gain/derivative divide through by `Pi**2` (resp. `Pi**4`)
when `theta <= Pi` and use the direct form otherwise. Each form is
an interval extension of the same function on the cell where it is
used; switching forms per cell does not affect validity.

The certified API refuses everything else loudly:
`analyse_certified` accepts only the registered family names (or a
builder registered in `kfclass.interval.CERTIFIED_FAMILIES`) and
raises `ValueError` otherwise. There is no silent fallback to the
float scan.

## What is not certified

- The endpoint limits `L_minus`, `L_plus` (asymptotic float
  evaluations at `theta = 10**(+/-250)`; no interval evaluation of
  a limit at infinity is possible, and none is pretended).
- Turning-point *values* `sigma2` at the enclosed points, and the
  failure components: float evaluations, with exactly the status
  they have in `core.analyse()`. What certification adds is the
  completeness of the turning-point *locations* within the scanned
  range, on the certified region.
- Anything outside `[grid_lo, grid_hi]`, and anything in a region
  reported `unresolved`.
- Uniqueness of a turning point inside one enclosure (above).

## Results (2026-12-09, from the runs actually made)

Full suite after this work: **197 tests, all passing** (174 before
+ 23 new in `tests/test_interval_certification.py`). No existing
test was weakened or deleted.

**Equivalence gate — passed.** For every case the suite exercises
for the supported families, the certified scan agrees with the
float `analyse()`: same turning points (the float location inside
the certified bracket in every case), same kinds, and the same
classes at the Prop 4.2 rows (prior at Pi = 500 / 60 / 1), the
Prop 5.2 rows (coupling), the showcase four-shapes parameters
(coupling → upper ray; precision → window; prior Pi = 60 → two
rays; hill_precision Pi0 = 20 → mixed (1, 0, 1)), and at interior
tolerances sampled between every pair of consecutive critical
values for the tanh / exp / hill families at Pi = 1.

**Per-family certification status on the battery:**

- **prior (Pi = 500, 60, 1), coupling, precision,
  hill_precision, hill (Pi = 1): fully certified** over the whole
  scanned range [-60, 60]. Every turning point is verified, with
  refined brackets <= ~1e-9 dex wide inside enclosure runs
  <= ~1.2e-7 dex wide. (Prior at Pi = 500 certifiably has *no*
  turning point: its gain range (0, 1] never reaches
  g_star(500) ≈ 2.32, and the scan proves the derivative never
  vanishes instead of merely not sampling one.)
- **tanh and exp (Pi = 1): the turning point is certified**
  (min at x ≈ 2.002 and x ≈ 2.000 respectively), and everything
  from there rightward is certified — but the deep-underflow tail
  is **unresolved**, reported as a single region
  ([-60, -2.57] for tanh, [-60, -2.87] for exp) with the underflow
  reason of the design section: where `Pi/theta >~ 745` the gain
  factor's magnitude is below the binary64 subnormal range, its
  tightest enclosure has an exact 0.0 endpoint, and the
  derivative's sign there — though mathematically strict — is not
  certifiable in binary64 interval arithmetic. No part of the
  tail is certified empty, and no turning point is claimed or
  excluded there. This is the representational limit the design
  predicted, met in practice exactly where it predicted it.

**Adversarial cases:**

- **(a) The narrow peak** (the Phase 1 construction, sigma =
  0.0004 dex at x = 0.0125, run through `certified_scan` with an
  interval derivative built from the same primitives): the peak
  is **enclosed as a verified max** — enclosure run
  [0.0125000000, 0.0125000060], refined bracket of width
  7.5e-10 — and the shallow min that follows it (x ≈ 0.01397,
  where the bump's falling edge hands back to the background
  slope) is enclosed and verified too. The peak's cell is never
  certified empty, and on [-1, 1] nothing is left unresolved.
- **(b) Pi = 1e80.** For **exp and tanh** the certified scan
  certifies *nothing* on [-60, 60]: no turning point, no
  certified-empty cell — the whole range is one unresolved region
  with the underflow reason, as required (the transition the
  float scan's Phase 1 fix now flags sits at theta ≈ Pi = 1e80,
  outside the scanned range, and inside the range the derivative
  magnitude is far below the subnormal floor). For **hill** at
  the same Pi, the overflow-scaled interval form does not
  underflow, and the scan **fully certifies the range: there is
  provably no turning point in it** (120.0 dex of certified-empty
  coverage). The float scan's upper-ray classification of all
  three at R2 = 0.006 / 0.008 rests on the endpoint limit
  L_plus = 0.01, which remains, as stated, an uncertified float
  evaluation.

**Runtime** (median of 5 runs, this machine; the float column is
`core.analyse`, which includes its Phase 1 refinement):

| sweep | float analyse | certified scan | ratio |
|---|---|---|---|
| prior, Pi = 60 | 155 ms | 0.17 s | ~1x |
| coupling, Pi = 1, Pi0 = 1 | 156 ms | 0.17 s | ~1x |
| precision, Pi0 = 1 | 161 ms | 0.38 s | ~2x |
| exp, Pi = 1 | 234 ms | 0.76 s | ~3x |
| exp, Pi = 1e80 | 169 ms | 1.45 s | ~9x |
| hill, Pi = 1e80 | 153 ms | 0.21 s | ~1x |

Certification is the same order of cost as the float scan, not
orders of magnitude slower — the worst case is the fully
underflowed exp sweep at Pi = 1e80, where every base cell
subdivides to the underflow floor before being reported.

**What remains uncertified after this work** is exactly the list
in "What is not certified" above, plus the tanh/exp underflow
tails. Nothing in this note claims otherwise.
