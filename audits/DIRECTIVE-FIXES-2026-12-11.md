# Directive fixes, 2026-12-11

Two defects, both in code that had already survived two review
rounds, were reported on 2026-12-11 with exact reproductions and
prescribed fix directions. Each was verified against the code before
any fix was attempted, and only then implemented.

Directives by John Holder (drafted with ChatGPT at his direction,
Dec 11, 2026); verified by reproduction before application.

**Post-fix: the full suite is 329 tests, of which 328 pass.** The one
exception is pre-existing and is discussed openly in the last
section: `tests/test_hill_precision_sweep.py::
test_certified_agrees_with_float[20.0]`, whose expectation was being
met before only because the tolerance decided both sides to the same
answer. No existing test was weakened, edited, or deleted by this
pass.

## Fix 1 — classify() decided equality by tolerance. CONFIRMED, fixed.

Verified repro (against the unmodified code): the bump
`f(theta) = exp(-(theta-1)^2 / (2 * 0.5^2))`, a function of theta with
peak value exactly 1.0 at theta = 1. `analyse()` finds the peak
correctly (`turns[0]["value"] == 1.0`, `unresolved == []`). But
`classify(A, 1 - 5e-13)` returned **Empty** with no flag of any kind,
where the true class is **window**: `classify()`'s piece tests used
`_eq(R2, hi_v)` with `EQ_RTOL = 1e-12`, so a tolerance 5e-13 below
the peak counted as *equal* to the peak and the piece contributed
nothing. At `R2 = 1 - 5e-10` (outside the band) the same analysis
correctly returned window. This was not a grid-resolution failure --
the peak was found; the equality tolerance then overruled it.

The fix, in `kfclass/core.py`:

- The piece decisions in classify are now **strict float
  comparisons**: `R2 >= hi_v` contributes nothing, `R2 <= lo_v` lies
  entirely in the failure set. Exact float equality keeps the
  previous boundary convention (the failure set `{sigma2 > R2}` is
  open, so a piece whose maximum equals R2 contributes nothing, and a
  piece whose minimum equals R2 is in the set apart from the touching
  point).
- A decision that would flip if the deciding boundary value moved by
  `EQ_RTOL * max(|value|, |R2|)` is recorded in a new `borderline`
  list in the result: piece index and range, boundary (`"hi"` /
  `"lo"`), boundary value, `R2`, the signed gap `value - R2`, and the
  boundary's source (turning point or endpoint limit). The tolerance
  now triggers a flag, never a decision.
- `separate_borderline(A, R2, result)` (new, exported) attempts to
  separate each turning-point borderline: the turning value is
  recomputed by a fresh brentq solve of `df` at xtol = 1e-14 and `f`
  re-evaluated there. If the refined value differs from R2 by more
  than the EQ_RTOL band the entry is marked `separated: True`; if a
  separated value changes its piece's decision, the classification
  is recomputed with the refined value in place and the entry is
  marked `decision_changed: True`. Otherwise `separated: False` and
  the flag stands. classify() calls it automatically for
  turning-point borderlines. Endpoint-limit borderlines are not
  attempted -- a limit is the value of `f` at the scan's asymptotic
  probes, not the root of a local equation, so there is nothing to
  re-solve -- and stay flagged. To make the re-solve possible,
  `analyse()` now also returns the `df` it was given (an additive
  key; analyses without one, e.g. from `kfclass.interval`, simply
  keep their flags).
- The component-join test in the same function also used `_eq`
  (`turn value > R2 and not _eq(turn value, R2)`). The regression
  test below proves it shared the defect: with the piece tests made
  strict but that clause kept, the bump at `R2 = 1 - 5e-13` came back
  as two touching components ("multi-window (2)") instead of one
  window, because the clause refused to join across a peak that
  clears R2 by less than the tolerance. The clause was removed; the
  strict `>` alone encodes the boundary convention (at exact
  equality the turning point is not in the open failure set, so the
  components stay separate). The other `_eq` use -- `analyse()`'s
  endpoint `limit_check` -- is a consistency flag, not a
  classification decision, and was left alone deliberately.
- `kfclass/cli.py` prints a warning when a classification carries
  borderline entries ("the decision is within the equality
  tolerance of a critical value and should be treated as unresolved
  unless a higher-precision or interval check separates them"), and
  the list is exposed in the `--json` output under `"borderline"`.

Regression tests: `tests/test_borderline_tolerance.py` (6 tests).
The bump at `R2 = 1 - 5e-13` is now **window** with borderline
entries on both pieces adjacent to the peak; the refined re-solve
returns 1.0, which does not separate beyond the band, so the entries
stand flagged with `separated: False` -- the class comes from the
strict comparison, and the flag says how close it was. The mirrored
case (`R2 = 1 + 5e-13`) is Empty, flagged. At `R2 = 1 - 5e-10` the
window is unflagged. Classifying a built-in sweep at exactly a
computed critical value (the same float) preserves the boundary
convention and does not crash; the CLI warning and the JSON exposure
are covered by smoke tests.

## Fix 2 — overflow in the section 6.2 closed-form window. CONFIRMED, fixed.

Verified repro: `window_matched_variance(1e-90)` with the defaults
(lam = Sig = v = 1) returned `(0.0, inf)`. A 60-digit evaluation
gives the true edges `(2.5e-181, 4.0e180)` -- both representable in
float64. The overflow is in the large root,
`sqrt(A_req * (A_req + 4 lam))`: the required coefficient
`A_req ~ 4e180` fits, its square does not.

The fix, in `applications/correlated_noise.py`: `A_req` is formed by
staged division, `((C - B R2) / R2) / R2`, and the large root is
evaluated in the factored form

    tau_+ = (A_req / (2 lam^2)) * ((1 + 2 lam / A_req)
                                   + sqrt(1 + 4 lam / A_req)),

which is the same expression with `A_req` factored out of the root;
it never squares `A_req`. `tau_minus` still follows from the product
of the roots, `tau_- * tau_+ = 1 / lam^2`. The docstring's
closed-form paragraph now describes the scaled form.

Regression tests: `tests/test_correlated_noise_overflow.py`
(8 tests). At R2 = 1e-90 the edges are finite and match
(2.5e-181, 4.0e180) to 1e-9 relative (in fact exactly, in float64).
At R2 = 1e-7 the edges still sit at (2.5e-15, 4.0e14) per the
docstring. An identity check compares the factored form against the
unfactored expression at moderate values (including R2 = 1e-30):
agreement is exact or within 1 ulp, far inside the 1e-12 relative
bound the tests assert. All pre-existing correlated-noise tests pass
unchanged, with their original tolerances.

## The one existing test whose outcome changed

`tests/test_hill_precision_sweep.py::test_certified_agrees_with_float[20.0]`
now fails, and the failure is a direct, expected consequence of
Fix 1 -- reported here rather than silently absorbed.

The test classifies both the float analysis and the certified
analysis of `hill_precision` at Pi0 = 20 at nine tolerances taken
from the *float* analysis's band edges, including R2 exactly equal
to the float max, M = 0.01086521443827912, and asserts the two class
names agree. The certified analysis's computed max is
0.010865214438279121 -- **one ulp (1.7e-18) above** that R2. Under
the old code, `_eq` treated both maxima as equal to R2 and both
sides returned Empty. Under strict comparisons the float side
returns Empty (boundary convention, gap exactly 0.0) and the
certified side returns window (its peak is, strictly, above R2).
Neither answer is wrong at float precision -- the true max cannot
be placed relative to that R2 from either computed value -- and,
crucially, **both results now carry borderline entries** (gap 0.0 on
the float side, 1.7e-18 on the certified side, both
`separated: False`) saying exactly that. The disagreement the test
trips over is a decision both classifiers declare unresolved within
the tolerance; before the fix, the tolerance hid it by deciding both
sides the same way.

The test itself was not modified. Whether its assertion should
become "agree, or disagree only where both sides flag the decision
borderline" is a judgement call for the maintainer; the failing
assertion is left visible until then.
