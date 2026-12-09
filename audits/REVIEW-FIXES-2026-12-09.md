# Review fixes, 2026-12-09

An external reviewer filed five findings against this repository on
2026-12-09. Each finding was verified against the code before any fix
was attempted (verdicts below), regression tests were written first
and run against the unmodified code, and only then were the fixes
implemented. This note is the record.

**Pre-fix regression record.** `tests/test_review_fixes_20261209.py`
(20 tests) was written before the fixes. Against the unmodified code:
**18 failed, 2 passed**. The failures:

- finding 1: all six `Pi = 1e80` upper-ray cases (exp/tanh/hill at
  R2 = 0.006 and 0.008), the unresolved-exposure test, and the CLI
  warning test;
- finding 2: the narrow-peak window test, the default-grid
  never-silent test, and the swamped-peak test;
- finding 3: the NaN-limit test, the scalar-df test, and the
  scalar-zero-df test;
- finding 4: the extreme-tau overflow test;
- finding 5: both CLI strict-JSON tests and the JSON sanitiser test.

The two pre-fix passes were guard tests, expected to pass both before
and after: a genuine infinite endpoint limit still evaluates, and
`p_matched_power` mid-range values are unchanged.

**Post-fix: the full suite is 174 tests, all passing** (154 baseline +
20 new). No existing test was weakened or deleted; no existing test
encoded the buggy behaviour.

## Finding 1 (CRITICAL) — dir == 0 false-safe. CONFIRMED, fixed.

Verified repro: `exp_sweep(1e80)`, `tanh_sweep(1e80)` and
`hill_sweep(1e80)` all classified as **Empty** at R2 = 0.006 and
0.008, with `limit_check` reporting `[True, True]`. The correct class
is **upper ray**: `L_plus = 0.01 > R2`. The transition lies outside
the scan grid [-60, 60], the derivative underflows to exactly 0.0 on
every grid point, the single piece gets `dir == 0`, and `classify()`
treated it as decreasing, swapping `(lo_v, hi_v)`.

Fixes (`kfclass/core.py`):

- `classify()`: a `dir == 0` (or mixed-sign) piece is never treated as
  monotone. Its value range is `min(a, b)` to `max(a, b)`; in the
  straddle branch the touch flags come from the endpoint values
  relative to R2, not from a presumed direction; the brentq crossing
  search on such a piece is guarded and raises a clear `ValueError`
  naming the piece if it cannot bracket, instead of crashing or
  inventing a crossing.
- `analyse()` now returns two additional fields: `unresolved` (a list
  of `{"lo", "hi", "reason"}` regions whose direction could not be
  determined) and `df_underflow_count` (grid points where `df` is
  exactly 0.0). The CLI prints a warning to stderr whenever
  `unresolved` is non-empty.

Acceptance: the three sweeps at Pi = 1e80 now classify as upper ray
at R2 = 0.006 and 0.008, with the component touching the right end,
and the analysis flags the piece as unresolved — the classification
is correct *and* labelled as not certified there.

## Finding 2 (HIGH) — the fixed grid steps over narrow windows. CONFIRMED, fixed (with a stated floor).

Verified mechanism: a genuine peak ~0.003 dex wide centred between
grid points returned `turns == []` and was missed entirely.

Fix (`analyse()`): value-based suspicious-cell refinement. After the
base scan, every grid cell whose midpoint value escapes the range of
its endpoint values (beyond a 1e-9 relative tolerance) is re-scanned
on a finer derivative grid inside the cell, and subdivided if that
still decides nothing, down to a floor of **1e-4 dex**
(`REFINE_MIN_WIDTH`). Cells still undecided at the floor are reported
in `unresolved` instead of being silently trusted.

Acceptance: a synthetic curve with a single narrow Gaussian peak
(sigma 0.0004 dex, centred mid-cell at x = 0.0125, above the test
tolerance with both sides below) is now classified as a **window**;
on the default wide grid the peak is either found or its cell is
flagged unresolved; and a swamped-slope construction (peak slope
everywhere dominated by the background slope at grid points) no
longer passes silently either.

One honest correction during the work: the first version of the
narrow-peak test used an unbounded linear background, and the fixed
classifier reported a mixed class — correctly, because that
background crosses the tolerance at the domain ends. The test's
background was wrong, not the classifier; the test now uses a bounded
tanh ramp. Recorded here because that is the kind of detail that
matters.

**Remaining limit, stated plainly:** features narrower than the
1e-4 dex refinement floor can still be missed. A proof that no
turning point has been missed requires interval certification; that
is future work and is *not* claimed by this fix.

## Finding 3 (HIGH) — NaN limits and scalar derivatives. CONFIRMED, fixed.

`_lim()` mapped any non-finite value, including NaN, to `+inf`,
fabricating an infinite endpoint limit for an undefined curve. A
scalar-returning `df` crashed `analyse()` with `IndexError`
(reproduced on NumPy 1.26).

Fixes: `_lim()` distinguishes `+inf` (or a value above `BIG`) from
NaN; on NaN, `analyse()` raises a `ValueError` naming the endpoint.
`analyse()` broadcasts a scalar `df` result to the grid shape.
Unit tests cover both, plus a guard that a genuine infinite limit
still evaluates as `+inf`.

## Finding 4 (HIGH) — correlated-noise overflow. PARTIALLY CONFIRMED; the confirmed part is fixed.

Confirmed: `p_matched_power` in `applications/correlated_noise.py`
overflowed float64 at tau = 1e160 — `(1 + nu*t)**2 -> inf`,
RuntimeWarning, value collapse.

Fix: the square root is now computed as
`np.hypot(1 + nu*t, sqrt(nu) * (1 - t))`, the same root evaluated
without squaring into overflow. Values at moderate tau are unchanged
(1e-12 relative against the direct form; the thesis worked values
0.0098039 and 0.0067813 still reproduce).

Precision note: at tau = 1e160 the true value is approximately
1.23e-161 (checked against a longdouble evaluation of the textbook
formula), *not* literally 0.0 — 0 is the tau -> inf limit. The fix
returns the true value, warning-free; it does not round it to zero.

**Not verified, either way:** the reviewer's two specific instances —
a bogus finite root at 1e160, and `p_matched_power(1e-12)` falsely
returning None at large lambda — could not be reproduced (at
lam = 1e6, R2 = 0.001, None is correct because the whole curve sits
below R2). They are recorded here as **UNVERIFIED pending the
reviewer's exact parameters**: not claimed fixed, not claimed
refuted.

## Finding 5 (MEDIUM) — CLI `--json` emitted raw `Infinity`. CONFIRMED, fixed.

`json.dumps` serialises float infinity natively as the token
`Infinity`, which is not valid RFC 8259 JSON, and its `default=` hook
never fires for floats, so the existing hook was dead code for exactly
the values it was meant to catch.

Fix (`kfclass/cli.py`): a `_clean_json()` sanitiser replaces
non-finite floats with `None` (JSON null) recursively before dumping,
in both the `classify` and `signature` JSON paths; the dead
`default=` hook is removed. Acceptance: the coupling classify output
parses under a strict parser that rejects `Infinity`/`NaN` constants,
with class and components unchanged apart from nulls where infinities
were (e.g. `L_plus: null` for the coupling sweep, whose limit is
genuinely infinite).

## License change, 2026-12-09

At John Holder's direction, this repository's license changed from
MIT to the **GNU Affero General Public License v3.0 (AGPL-3.0)** on
2026-12-09. `LICENSE` now carries the full AGPL-3.0 text and the
README license statement was updated to match.

## Follow-up fix: approach direction on directionless pieces

The Tier 3 verification (below) found one residual on our side:
`analyse()` derived `approach_minus` / `approach_plus` from the end
pieces' `dir` alone, so a directionless (`dir == 0`) end piece
defaulted to `"below"`. On the Pi = 1e80 exp / tanh / hill sweeps
the curve in fact lies above `L_minus` on that piece, as
DarkSnail's reference vectors encode. The derivation now reads the
sampled curve values on the end piece (`_approach_side` in
`kfclass/core.py`): `"above"` / `"below"` when the samples decide
the side, `"undetermined"` when they lie on both sides or none
clears the sampling tolerance — never a defaulted direction. On a
64-case battery over all sweep families the new labels agree with
the old dir-based labels on every piece with `dir != 0`; the only
changes are the three Pi = 1e80 `approach_minus` values, now
`"above"`, with those pieces still flagged in `unresolved`.
Regression tests: `tests/test_approach_direction.py` (9 tests).

## Tier 3 acceptance: DarkSnail bridge material, 2026-12-09

Accepted into this repository from DarkSnail's `kf_wasm_bridge`
patch, after independent verification here:

- `audits/darksnail_netsnail_lob.py`,
  `audits/run_darksnail_netsnail_lob.py`,
  `audits/DARKSNAIL-NETSNAIL-LOB-AUDIT.md`,
  `tests/test_darksnail_netsnail_lob.py` — the reciprocal audit of
  the `netsnail` / `lob-triad` EMA gains and burst horizons.
- `bridges/generate_reference_vectors.py`,
  `bridges/kf_reference_vectors.json`,
  `bridges/verify_rust_wasm_port.py`,
  `bridges/verify_wasm_node.mjs`,
  `tests/test_reference_vectors.py` — the contract reference
  vectors and verifiers.

Bridge code and reference vectors are DarkSnail's, released
CC0-1.0; this repository remains AGPL-3.0. The accepted documents
carry dated acceptance annotations (2026-12-09) recording that
their 216ff2a pinning is historical: Phase 1 (174 tests) and
Phase 2 (197 tests) landed after that commit, and current Python
matches the vectors' `expected_mathematical` fields on all 13
regression classifications (classes and components) — the
216ff2a regression split is closed.

Verification before acceptance: the reciprocal audit reproduces
(25/25 tests; the runnable check prints `AUDIT PASSED`; the
closed-form EMA MSE agrees with the discrete Lyapunov solution to
at most 1.67e-16; the two-rays certification reproduces; the
gated-EMA shrinkage reproduces, its ~24.5% figure being the Monte
Carlo number against 12.6% from 1-step theory). The WASM32
contract rows of DarkSnail's verdict were reproduced under
Node.js (0 host imports, 19 exports, binary 36,366 bytes, all
suites matching to the last printed digit); the native Windows
DLL rows are unverified on Linux and stand as DarkSnail's report.
The exact speedup ratios are DarkSnail's machine's numbers.

**Not accepted:** the showcase live-classifier panel
(`showcase/index.html` hunk), `showcase/kf_wasm_demo.html`, and
`showcase/assets/kf_wasm_bridge.wasm` — public-page changes held
for John Holder's separate explicit go. The bridges verifiers
therefore reference a `.wasm` that is not yet in this repository.

Suite after acceptance: **235 tests, all passing** (197 Phase 2
baseline + 9 approach-direction regression tests + 25 audit tests
+ 4 reference-vector tests). Still open, unchanged: finding 4's
two unreproduced sub-claims (awaiting the reviewer's exact
parameters), the tanh / exp binary64 underflow tails (unresolved
by design in the Phase 2 certification), and the showcase items
above, including the showcase footer test count.

## What did not change

The mathematics of the classifier and of every audit is untouched:
the Prop 4.2 / 5.2 reproduction still matches 27/27, and all eight
audit modules' published-vs-computed numbers are unchanged. The
fixes change how the scan handles what it cannot see — it now says
so — and how results are serialised, not what the verified results
are.
