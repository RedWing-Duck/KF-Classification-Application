# Standards benchmark for the failure-set classification

**Brief written 2026-12-17, before any benchmark code was run.**
The pass criteria below are pre-registered: definitions, exact
sweeps, tolerances, and what would make each claim false are stated
first. The results section at the end is appended after the runs and
reports the numbers as they came out, including any failure. The
benchmark lives in the test suite as `tests/test_benchmark.py`; the
machine-readable numbers are in `benchmark_results.json`.

The benchmark has three checks:

1. **Envelope and floor identities** — the classification's own
   formulas agree with the Riccati solution and with the floor `F`.
2. **Consistency cross-check** — NEES/NIS consistency diagnostics
   (reported-covariance family) are compared against the
   classification's verdicts (actual-error family) at shared
   operating points. The two families are kept visibly distinct
   throughout: they are never blended into one number.
3. **Literature constant** — the Dec 4 Sinopoli et al. (2004) audit,
   formalised as a permanent regression test: the classification
   edge on the paper's MARE curve limits to the published critical
   value `lambda_c = 0.36`.

## Definitions (from `kfclass/core.py`)

Defaults throughout unless stated: `lam = 1`, `sig = 0.01`.

- Steady-state error variance at constant gain `G` and precision
  `Pi`: `sigma2(G, Pi) = (sig + G**2 / (2 Pi)) / (lam + G)`.
- Optimal gain: `g_star(Pi) = -lam + sqrt(lam**2 + 2 sig Pi)`.
- The floor: `F = sig / lam` (`= 0.01` at the defaults). ** `F` is
  the zero-gain / no-observation reference line: it is the error
  variance of a filter that applies no gain at all. It is never the
  Riccati value.**
- The Riccati value `P(Pi)`: the positive root of
  `Pi P^2 + 2 lam P - 2 sig = 0`, i.e.
  `P = (-lam + sqrt(lam^2 + 2 sig Pi)) / Pi`, evaluated in code by
  the algebraically identical, cancellation-free form
  `P = 2 sig / (lam + sqrt(lam^2 + 2 sig Pi))`.
- A *sweep* is a gain family `theta -> G(theta)`; the failure set at
  tolerance `R2` is `{theta : sigma2(G(theta), Pi) > R2}`, classified
  by `kfclass.analyse` / `kfclass.classify`.

## Check 1 — envelope and floor

### 1a. Envelope identity

**Claim.** For every `Pi` on the grid,
`sigma2(g_star(Pi), Pi) = P(Pi)`.

**What this is.** An identity check on the implementation, stated
exactly as such. In exact arithmetic the two sides are the same
quantity computed two ways: `sigma2(g_star(Pi), Pi) = g_star(Pi)/Pi`
(direct substitution, using `2 sig Pi = g_star^2 + 2 lam g_star`),
and `g_star(Pi)/Pi` is the positive root of the Riccati quadratic
above. A failure therefore indicts the code, not the mathematics.

**Grid.** `Pi = 10^k`, `k = 0..10`, at the defaults; the same grid
at `(lam, sig) = (2.0, 0.05)` and `(0.5, 0.002)` as a structural
guard (the identity must not be a coincidence of the defaults).

**Tolerance (stated in advance).** Relative difference
`<= 1e-12` at every grid point. Justification: the dominant
floating-point error is the cancellation in
`g_star = -lam + sqrt(lam^2 + 2 sig Pi)`; its absolute rounding
error is `~eps * lam`, giving a relative error in `g_star` of
`~eps * lam / g_star(Pi)`, which is `~1e-14` at `Pi = 1` and only
shrinks as `Pi` grows (`g_star` grows like `sqrt(2 sig Pi)`).
`sigma2`'s own arithmetic adds a few ulps. `1e-12` is therefore
about two orders of magnitude above the supported error level,
and a breach means a real defect. The grid starts at `Pi = 1`
because below it the `g_star` cancellation grows like `1/Pi` and
would need a looser, separately justified tolerance; the small-`Pi`
regime is covered by the floor limit in 1b instead, through the
stable root formula.

**Falsifier.** Any grid point with relative difference `> 1e-12`.

### 1b. Floor identity and the `P/F` table

**Claims.**

(i) `F = sigma2(0, Pi)` for every `Pi` on the grid
`Pi = 10^k`, `k = -6..10`. This is expected to hold **exactly**
(bitwise): `sigma2(0, Pi)` computes `(sig + 0) / (lam + 0)`, the
same floating-point operations as `sig / lam`. The test asserts
exact equality.

(ii) `F = lim_{Pi -> 0} P(Pi)`, checked numerically with the stable
root formula at `Pi = 10^-2, 10^-4, ..., 10^-12`. The expansion
`P(Pi) = F * (1 - sig Pi / (2 lam^2) + O(Pi^2))` predicts the
relative gap `F - P` over `F` is `~0.005 * Pi` at the defaults:
about `5e-5` at `Pi = 1e-2`, `5e-11` at `Pi = 1e-8`,
`5e-15` at `Pi = 1e-12`, always from below (`P < F` for `Pi > 0`).
Pass criteria: the gap is positive and strictly decreasing across
the sequence down to `Pi = 1e-10`; the relative gap at
`Pi = 1e-8` is `<= 1e-9`; the relative gap at `Pi = 1e-12` is
`<= 1e-11`.

(iii) The ratio table `P/F` at
`Pi in {1, 10, 100, 1000, 10000, 100000, 1000000}`. Expected
values at three points, **to be verified by the computation, not
copied**: `0.995` at `Pi = 1`, `0.732` at `Pi = 100`, `0.132` at
`Pi = 10000`. The test asserts the computed ratios match these to
three decimal places (`<= 5e-4`); the results section prints the
full-precision table.

**Falsifiers.** (i) any grid point with `sigma2(0, Pi) != F`;
(ii) a non-positive or non-decreasing gap, or a gap breaching the
stated bounds; (iii) any of the three ratios off by more than
`5e-4` from its expected value.

## Check 2 — consistency cross-check (NEES/NIS vs classification)

### The two quantity families, kept distinct

- **Reported-covariance consistency (NEES/NIS).** Bar-Shalom's
  normalised estimation error squared and normalised innovation
  squared, computed from a Monte Carlo simulation against the
  filter's **reported** covariance. These ask: *does the filter's
  own covariance describe its actual errors?*
- **Actual-error tolerance (the classification).** `sigma2(G, Pi)`
  against the fixed tolerance `R2`, via `kfclass`. This asks:
  *is the actual steady-state error variance within tolerance?*

A filter can fail either test while passing the other; that is the
point of the cross-check. The claims below relate the two families
at shared operating points without merging them.

### The simulated filter

Scalar stationary filter, simulated in discrete time with the
exact OU discretisation at `dt = 0.01`:

- `a = exp(-lam dt)`; process noise variance per step
  `Q_d = (sig/lam) (1 - a^2)` (so the signal's stationary variance
  is `sig/lam = F`); truth `x_0 ~ N(0, F)`, `x <- a x + sqrt(Q_d) xi`.
- Observation each step: `z = x + v`, `v ~ N(0, R_dt)` with
  `R_dt = 1 / (Pi dt)` — the per-step average of the continuous
  white-noise observation of intensity `1/Pi`, with the step
  average of `x` approximated by `x_k` (an `O(dt)` modelling
  error, stated here so it is not discovered later).
- Filter: predict `xhat^- = a xhat`; update
  `xhat = xhat^- + K (z - xhat^-)` with `K = G dt`, the discrete
  form of the continuous constant gain `G`. Its steady-state
  actual error variance tends to `sigma2(G, Pi)` as `dt -> 0`;
  at `dt = 0.01` an `O(dt)` (~1%) discrepancy is expected and is
  reported as a harness diagnostic (simulated variance next to
  `sigma2`), never blended into either scored family.
- **Reported quantities.** The filter reports the Riccati
  covariance of the optimal filter at the true `Pi`:
  `P_rep = sigma2(g_star(Pi), Pi) = P(Pi)` (check 1's quantity),
  predicted reported covariance `P^-_rep = a^2 P_rep + Q_d`, and
  innovation covariance `S_rep = P^-_rep + R_dt`. I.e. the filter
  believes its applied gain is the optimal gain for `Pi`; the
  applied gain is the sweep's `G(theta)`. NEES/NIS measure
  exactly the gap this belief creates.
- `NEES = (x - xhat)^2 / P_rep`, `NIS = (z - xhat^-)^2 / S_rep`
  (scalar Bar-Shalom: `e' P^-1 e`, `nu' S^-1 nu`).

### Monte Carlo design

- `N = 500` independent runs per operating point; horizon 500
  burn-in steps plus 20 sample times spaced 100 steps. The
  statistic at a point is the mean of NEES (resp. NIS) over runs
  and sample times.
- **Acceptance band (95%, two-sided).** Under consistency, the
  cross-run average at one time is `chi2_N / N` distributed
  (scalar state, `N` runs), so the band is
  `[chi2.ppf(0.025, N)/N, chi2.ppf(0.975, N)/N]`, approximately
  `[0.876, 1.124]` at `N = 500` (exact values computed in code).
  The reported statistic also averages over 20 sample times, so
  its null spread is narrower than this band: **the band is
  conservative — an exit is decisive; a non-exit is reported as
  "no exit at this Monte Carlo size", never as proof of
  consistency.**
- Seeds: `numpy.random.default_rng(20261216 + point_index)`, one
  per operating point in the order the points are listed below.
- Expected steady-state values (pre-registered expectations, from
  the closed forms, to orient the reading — the scored criteria
  are the band exits, not these numbers): mean NEES at a point is
  approximately `sigma2(G, Pi) / P(Pi)`; mean NIS is approximately
  `(a^2 sigma2(G, Pi) + Q_d + R_dt) / S_rep`, which is much closer
  to 1 than NEES when `R_dt` is large (small `Pi`). The claims
  therefore say "NEES **or** NIS".

### The scored sweep (fixed in advance; no redesign after results)

All at the defaults `lam = 1`, `sig = 0.01`. For the two
precision-type window cases the tolerance is set by the rule
`R2 = (F + M)/2`, where `M` is the sweep curve's maximum turning
value from `kfclass.analyse` — a rule, fixed here, not a number
tuned per case.

**Windows (for claim (a)).** Interior operating points are the
`Pi` values at fractions `0.25, 0.5, 0.75` of the window's width
in `log10(Pi)`, taken from the `classify` component. Exterior
controls (reported, not scored): one `Pi` a decade below the
window's lower edge and one a decade above its upper edge.

- **W1.** `precision_sweep(Pi0 = 20, c = 3)`, `R2 = (F + M)/2`.
  Expected class: window `(0, 0, 1)`. Pre-registered expectation:
  mean NEES up to about 2.9 near the window's centre.
- **W2.** `precision_sweep(Pi0 = 20, c = 1)`, `R2 = (F + M)/2`.
  Expected class: window. Expected mean NEES up to about 1.22.
- **W3.** `hill_precision_sweep(Pi0 = 20, n = 2, c = 1)`,
  `R2 = (F + M)/2`. Expected class: window. Expected mean NEES
  up to about 1.18.

**Threshold-type cases (for claim (b)).**

- **B1.** `precision_sweep(Pi0 = 20, c = 3)`, `R2 = 0.008`
  (below `F`, so the left endpoint limit `F` itself fails and the
  failure set is a ray, not a window). Expected class: lower ray
  `(1, 0, 0)`. Operating points `Pi in {5, 10, 20}`, all inside
  the failure set (checked against `sigma2 > R2` in the results).
- **B2.** `prior_sweep(Pi = 1000, c = 1)` (sweep parameter
  `theta = Pi_0`, the assumed prior precision; true precision
  fixed at `Pi = 1000`; applied gain `G = 1000 / (1000 + Pi_0)`;
  reported covariance `P(1000)`), `R2 = 0.006`. Expected class:
  upper ray `(0, 1, 0)`. Operating points `Pi_0 in {3000, 10000}`,
  both inside the failure set.

**Harness validation points (scored as harness checks, not as
claim evidence).** Applied gain exactly optimal, `G = g_star(Pi)`,
at `Pi in {20, 100}`: NEES and NIS must both lie **inside** the
band. If either exits, the harness is invalid and check 2 is
reported as failed/invalid rather than reinterpreted.

### The claims and their falsifiers

- **Claim (a).** For each window W1, W2, W3: NEES or NIS exits
  its acceptance band at at least one of the window's three
  interior operating points. *Falsifier:* a window whose three
  interior points all keep both statistics inside the band. The
  verdict is reported per window and overall
  (holds / fails / holds-with-exceptions, exceptions named).
  A window case whose `classify` result is not a window breaks
  the design assumption and is reported plainly as such.
- **Claim (b).** There exist threshold-type cases where NEES/NIS
  fail with no window present: at least one of B1, B2 — whose
  classification is a ray, not a window — shows a NEES or NIS
  band exit at one of its operating points. *Falsifier:* neither
  case exits, or a case's classification comes out as a window
  (design assumption broken, reported plainly).

Any additional sweep run after seeing these results is
exploratory, is labelled exploratory, and is kept separate from
the scored sweep above.

## Check 3 — literature constant (Sinopoli et al. 2004)

**Source.** The Dec 4 audit, `audits/SINOPOLI-2004-AUDIT.md` and
`audits/sinopoli2004.py`. Its construction is reproduced exactly,
including its stated qualification: Sinopoli et al.'s model is a
discrete-time intermittent-observation filter, the Holder
classification is proved for continuous-time OU filters, and the
`kfclass` classifier does not apply there. What carries over is
the failure-set shape language applied to the paper's MARE
surrogate curve `P_mare(lam_arr)` — the paper's deterministic
upper bound on the limiting expected covariance. The edges below
are MARE-curve edges; the true `E[P]` edges lie at or below them.
That qualification is part of the check, not a footnote.

**The quantity computed.** For the paper's scalar Section IV
example (`A = -1.25`, `C = 1`, `Q = 1`, `R = 2.5`), the failure
set `{lam_arr : P_mare(lam_arr) > R2}` is a lower ray with the
single edge

    lam*(R2) = ((A^2 - 1) R2 + Q) (R2 + R) / (A^2 R2^2)

(`audits.sinopoli2004.edge_lambda`). The benchmark computes
`lam*(R2)` at `R2 in {10, 50, 200, 1000, 1e4, 1e5, 1e6}` and the
paper's critical value `critical_value() = 1 - 1/A^2`.

**What counts as matching `lambda_c = 0.36` (stated in advance).**

1. The anchor: `critical_value()` equals the published `0.36` to
   `1e-12` (the audit's own tolerance).
2. Every finite-tolerance edge lies strictly above `0.36` and the
   edges strictly decrease in `R2` — the phase transition is what
   the lower-ray failure set leaves behind as the tolerance is
   removed; no finite tolerance's edge touches `lambda_c`.
3. The limit, at the rate the closed form gives exactly:
   `lam*(R2) - 0.36 = 1.54/R2 + 1.6/R2^2` (the coefficients are
   `((A^2 - 1) R + Q)/A^2 = 1.54` and `Q R / A^2 = 1.6` for the
   paper's parameters), checked to `1e-12` absolute at each `R2`;
   and `lam*(1e6)` within `2e-6` of `0.36` (the closed form
   predicts a gap of `1.54e-6`).
4. Inversion spot checks, the audit's own verification: at
   `R2 in {50, 200, 1000}`, feeding `lam*(R2)` back into the MARE
   fixed-point solve recovers `R2` to relative `0.005`.
5. The audit's tabulated edges are reproduced:
   `lam*(10) = 0.530000`, `lam*(50) = 0.391440`,
   `lam*(200) = 0.367740`, `lam*(1000) = 0.361542`, each to
   `1e-6`.

**Falsifier.** Any of 1–5 failing: the anchor off by more than
`1e-12`, an edge at or below `0.36`, a non-monotone edge
sequence, a gap off its closed form, the `1e6` edge more than
`2e-6` from `0.36`, or an inversion off by more than the stated
relative tolerance.

## Results

Correction note (2026-12-17, independent once-over corrections):
five prose items in this section were corrected after an
independent once-over re-derived every number from
`benchmark_results.json` — the provenance of the claim (a)
expectation figures, one over-strong sentence in the harness
diagnostic paragraph, the expectation-miss count under
"Deviations from the brief", and two wording nits (check 1a's
orders of magnitude and check 1b (ii)'s floor-line scope). No
verdict, tolerance, or stored number changed.

Appended after the runs (2026-12-17). Nothing above this line was
edited after the benchmark code ran. Full machine-readable numbers:
`benchmark_results.json`. Suite count: **329 passed before** the
benchmark module was added, **338 passed after** (9 new tests in
`tests/test_benchmark.py`, all passing).

### Check 1 — holds

- **1a, envelope identity.** Worst relative difference between
  `sigma2(g_star(Pi), Pi)` and the Riccati root `P(Pi)` over the
  whole grid (three `(lam, sig)` pairs, `Pi = 10^0..10^10`):
  **2.2e-16**, at the level of machine rounding and 3.66 orders of
  magnitude inside the pre-stated `1e-12` tolerance. As the brief
  said: an identity check on the implementation, and the
  implementation is exact.
- **1b (i), floor.** `sigma2(0, Pi) == F` exactly at every grid
  point `Pi = 10^-6..10^10`.
- **1b (ii), floor limit.** Relative gap `(F - P)/F` at
  `Pi = 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12`:
  `5.000e-05, 5.000e-07, 5.000e-09, 5.000e-11, 5.001e-13,
  4.857e-15` — positive and strictly decreasing. The first five
  sit on the predicted `~0.005 * Pi` line to better than 0.03%;
  the last point (`Pi = 1e-12`, 4.857e-15 against 5.000e-15
  predicted) sits −2.9% off the line — expected floating-point
  behaviour at that scale, and its pre-stated pass bound is met
  by over three orders regardless.
- **1b (iii), the `P/F` table** (computed, full precision):

  | `Pi` | `P/F` |
  |---|---|
  | 1 | 0.995049 |
  | 10 | 0.954451 |
  | 100 | 0.732051 |
  | 1000 | 0.358258 |
  | 10000 | 0.131774 |
  | 100000 | 0.043733 |
  | 1000000 | 0.014042 |

  The three pre-stated expectations verify to three decimal
  places: `0.995` at `Pi = 1`, `0.732` at `Pi = 100`, `0.132` at
  `Pi = 10000`. Reading: even at `Pi = 1` the optimal filter beats
  the no-observation floor by only 0.5%; by `Pi = 10000` it sits
  at 13% of the floor. `F` remains what the brief said it is —
  the zero-gain reference line, not a Riccati value.

### Check 2 — both claims hold

Acceptance band at `N = 500` (exact, from the chi-square
quantiles): **[0.8799, 1.1277]**. Harness validation first: at the
matched points `G = g_star(Pi)`, NEES = 1.025 / 0.974 and
NIS = 0.990 / 1.020 at `Pi = 20 / 100` — both inside the band at
both points, so the harness is valid and the exits below are the
sweeps', not the simulator's.

**Claim (a): holds for all three windows — in fact at every
interior point.** Each window classified as `(0, 0, 1)` as
designed, and NEES exited the band above at all three interior
points of each:

| Case | Window in `Pi` | `R2` | Interior NEES (at log-fractions .25/.5/.75) |
|---|---|---|---|
| W1 `precision, Pi0=20, c=3` | (1.44, 39.7) | 0.020066 | 2.681, 3.143, 3.030 |
| W2 `precision, Pi0=20, c=1` | (1.53, 19.5) | 0.010877 | 1.135, 1.182, 1.171 |
| W3 `hill-precision, Pi0=20, n=2` | (14.0, 33.4) | 0.010433 | 1.148, 1.216, 1.221 |

The measured NEES values track the closed form `sigma2/P`
recomputed at the actual log-centre points — 3.116, 1.201, 1.193
for W1, W2, W3 — rather than the brief's orienting figures
(about 2.9, 1.22, 1.18, described there as the window-centre
values). Those three numbers were of mixed provenance: 2.9 is
`sigma2/P` at `Pi = 20` for W1's sweep (2.8928; W1's window
maximum is 3.1439), 1.22 is W2's window maximum (1.2224), and
1.18 is W3's value at `Pi = 20` (1.1826). W1's measured centre
NEES, 3.143, tracks the closed-form centre value 3.116 to 0.9%.
Two plain statements the table should not hide:

- **NIS exited nowhere** — not in any window, threshold case, or
  control. At these operating points `R_dt = 1/(Pi dt)` dilutes
  the innovation ratio (NIS stayed in `[0.976, 1.056]` across the
  whole sweep; its closest approach to the band edge was B2's
  1.056 at `Pi = 1000`). Every exit in this check is a NEES exit.
  This matches the brief's pre-registered expectation that NIS
  sits much closer to 1 than NEES when `R_dt` is large; the
  claims were stated as "NEES or NIS" and are carried by NEES.
- **One exterior control also exited.** W1's below-window control
  (`Pi = 0.144`, a decade below the window) recorded NEES = 1.134
  against the band edge 1.128 — a marginal exit, reported here
  because controls are reported, not scored. It does not touch
  claim (a) either way; it underlines the cross-check's point
  that NEES inconsistency (applied gain vs reported covariance)
  and the classification's tolerance verdict are different
  measurements that happen to coincide inside the windows tested.

**Claim (b): holds, with both cases.** B1 classified as the lower
ray `(1, 0, 0)` and B2 as the upper ray `(0, 1, 0)`, as designed;
every listed point verified inside its failure set
(`sigma2 > R2`); NEES exited at every point:

| Case | Points | NEES |
|---|---|---|
| B1 `precision c=3`, `R2 = 0.008` | `Pi = 5, 10, 20` | 3.050, 3.194, 2.894 |
| B2 `prior, Pi = 1000`, `R2 = 0.006` | `Pi_0 = 3000, 10000` | 2.283, 2.564 |

So threshold-type failure sets with a hard consistency failure
and no window anywhere are real in this sweep, in two different
families.

**What the cross-check does and does not show.** In this harness the
filter always reports the optimal covariance `P(Pi)` while applying the
sweep's gain `G(theta)`. Because `g_star` minimises `sigma2`, mean NEES
is about `sigma2(G, Pi) / P(Pi)`, which exceeds 1 at every suboptimal
gain. A NEES exit therefore occurs wherever that ratio clears the upper
band edge (about 1.128 at `N = 500`), and that condition does not
involve the tolerance `R2`. Claim (b) is close to guaranteed by this
construction, and claim (a) shows that the two families agree at the
interior points tested, not that they agree at the window edges. W1's
exterior control exiting below the window is the same effect. The
exploratory sweep appended at the end of these results tests the
edges directly.

**Harness diagnostic (not scored, not blended).** The simulated
actual error variance sat within **−4.2% to +3.6%** of
`sigma2(G, Pi)` across all 22 operating points (extremes: W2's
`Pi ≈ 10.3` interior point at −4.2%, B1's `Pi = 5` at +3.6%).
That spread is wider than the brief's ~1% `O(dt)` first estimate;
it is consistent with Monte Carlo error on time-correlated error
samples on top of the discretisation error. It is reported as a
diagnostic only: the scored NEES values are computed from the
same simulated errors, so the wobble is already inside them.
Two scored margins are in fact thinner than the spread's 4.2%
extreme — W2's first interior point (NEES = 1.135) clears the
band edge 1.128 by 0.6%, and W3's first interior point clears
it by 1.83% — flagged here honestly rather than smoothed over.
What protects the W2 verdict is local, not global: the
diagnostic deviation at W2's thin point itself is only −1.25%
(its measured NEES sits 1.25% below its closed-form value
1.1489 and still exits), and W2's other two interior points
have closed-form margins of +6.5% and +8.4% over the band edge
(measured exits of 4.8% and 3.8%), so claim (a) for W2 does
not rest on the thin point.

### Check 3 — holds

- Anchor: `critical_value() = 0.36`, equal to the published
  `lambda_c` to `1e-12` (the computed value is exact at float
  precision).
- Edges `lam*(R2)`, all strictly above `0.36` and strictly
  decreasing, each gap matching the closed form
  `1.54/R2 + 1.6/R2^2` to `1e-12`:

  | `R2` | `lam*(R2)` | gap above 0.36 |
  |---|---|---|
  | 10 | 0.530000 | 1.700e-01 |
  | 50 | 0.391440 | 3.144e-02 |
  | 200 | 0.367740 | 7.740e-03 |
  | 1000 | 0.361542 | 1.542e-03 |
  | 1e4 | 0.360154 | 1.540e-04 |
  | 1e5 | 0.360015 | 1.540e-05 |
  | 1e6 | 0.360002 | 1.540e-06 |

  The audit's tabulated edges (0.530000, 0.391440, 0.367740,
  0.361542) are reproduced to `1e-6`, and the `R2 = 1e6` edge
  sits `1.54e-6` above `0.36`, inside the pre-stated `2e-6`.
- Inversion: the MARE fixed-point solve at `lam*(R2)` recovers
  `R2 = 50, 200, 1000` to the printed digits (relative error
  below the audit's `0.005` tolerance by orders of magnitude).

The audit's qualification stands as part of the result: this is
the classification's edge construction applied to the paper's
MARE surrogate curve (a deterministic upper bound on
`lim E[P_t]`), an analogue application — the `kfclass` classifier
does not apply to Sinopoli et al.'s discrete-time model, and the
true `E[P]` edges lie at or below the ones tabulated here.

### Deviations from the brief

None in design: the scored sweep, tolerances, seeds, and criteria
are exactly as pre-registered. Three expectation-level misses
are reported above rather than treated as deviations: the NIS
non-exits, the diagnostic spread, and W1's centre NEES
overshooting the brief's ~2.9 orienting figure by about 8% (the
measurement tracks the closed form, so the brief's number was
the low one). The NIS non-exits were anticipated as a
possibility in the brief's own text; the diagnostic spread was
anticipated in existence but not in size — the brief estimated
~1%, and the actual spread ran −4.18% to +3.56%.

The brief's approximate band `[0.876, 1.124]` (Check 2, Monte Carlo
design) was a hand estimate; the exact chi-square band computed in code,
and used for every verdict, is `[0.8799, 1.1277]`. The brief text is left
as pre-registered.

### Exploratory: edge-straddling sweep

**Status: exploratory.** Run after the scored results were seen, so it
carries no verdict on claims (a) or (b). Written in full before running.
The sweep is run by `benchmark_exploratory.py`, which reuses the scored
harness in `tests/test_benchmark.py`; the full numbers are in
`benchmark_exploratory_results.json`, with the two quantity families
in separate fields as in the scored results.

**Question.** At the edges of each window, does NEES change state where
the classification does?

**Part A — edge straddle (same harness as Check 2).**

- Cases: W1, W2, W3 exactly as in the scored sweep (same `R2` rule).
- Edges: the two window edges `e_lo`, `e_hi` from `classify`, in
  `log10(Pi)`.
- Points: at each edge, offsets of `-0.2, -0.05, +0.05, +0.2` decades,
  giving two points inside and two outside per edge, 8 per window,
  24 in all.
- Monte Carlo: `N = 500`, same horizon and sampling as Check 2.
  Seeds `default_rng(20261217 + point_index)`, a new base so no point
  reuses a scored seed.
- Report per point: `sigma2 > R2` (classification verdict), mean NEES,
  mean NIS, band exit yes/no, and the closed form `sigma2 / P`.

Expectation, stated before running: NEES follows `sigma2 / P`, which is
smooth across each edge, so its exit status will not switch at the
edges; where it switches, it will be where `sigma2 / P` crosses about
1.128. If NEES exit status switches between the inner and outer points
at all six edges, that result would be reported as the two families
coinciding at the boundary in these cases.

**Part B — matched belief (one change to the harness).**

- Same 24 points, but the filter reports its true steady-state
  covariance for the gain it applies: `P_rep = sigma2(G, Pi)`, with
  `P^-_rep` and `S_rep` built from it as before.
- Seeds `default_rng(20261218 + point_index)`.

Expectation, stated before running: NEES and NIS stay inside the band at
every point, including the failing ones, because the filter's belief now
matches its error. A failure-set point with consistent NEES shows
directly that the classification's verdict (actual error vs tolerance)
and NEES (reported vs actual) measure different things. Any exit in
Part B is reported as a harness or `O(dt)` effect to investigate, with
the harness diagnostic printed beside it.

**Harness checks.** The two matched points from Check 2
(`G = g_star(Pi)`, `Pi = 20, 100`) are rerun first with the new seeds;
both must stay inside the band, as before.

#### Exploratory results

**Harness checks: pass under both seed bases.** At `Pi = 20 / 100`,
NEES = 1.010 / 1.007 and NIS = 0.993 / 1.016 under Part A's base, and
NEES = 1.019 / 0.997 and NIS = 1.015 / 1.008 under Part B's — all
inside the band `[0.8799, 1.1277]`, so the exits and non-exits below
are the sweep's, not the simulator's.

**Part A.** NEES exited at 20 of the 24 points; NIS exited nowhere
(NIS stayed in `[0.975, 1.022]` across all 24). The classification
verdict below is `fail` exactly at the 12 points inside the windows.

| Window | Edge | Offset (dec) | `Pi` | `sigma2 > R2` | `sigma2 / P` | NEES | NIS | Band exit |
|---|---|---|---|---|---|---|---|---|
| W1 | lo | −0.20 | 0.9099 | no | 1.7206 | 1.7082 | 1.0218 | yes |
| W1 | lo | −0.05 | 1.2852 | no | 1.9397 | 1.9701 | 1.0219 | yes |
| W1 | lo | +0.05 | 1.6180 | yes | 2.1057 | 2.0660 | 0.9967 | yes |
| W1 | lo | +0.20 | 2.2855 | yes | 2.3749 | 2.3744 | 1.0012 | yes |
| W1 | hi | −0.20 | 25.0727 | yes | 2.7324 | 2.7487 | 0.9959 | yes |
| W1 | hi | −0.05 | 35.4161 | yes | 2.4474 | 2.4558 | 1.0131 | yes |
| W1 | hi | +0.05 | 44.5863 | no | 2.2469 | 2.2001 | 1.0018 | yes |
| W1 | hi | +0.20 | 62.9798 | no | 1.9540 | 1.9482 | 1.0046 | yes |
| W2 | lo | −0.20 | 0.9652 | no | 1.0660 | 1.0751 | 1.0079 | no |
| W2 | lo | −0.05 | 1.3633 | no | 1.0877 | 1.0817 | 1.0095 | no |
| W2 | lo | +0.05 | 1.7163 | yes | 1.1047 | 1.1283 | 0.9872 | yes |
| W2 | lo | +0.20 | 2.4244 | yes | 1.1334 | 1.1472 | 1.0056 | yes |
| W2 | hi | −0.20 | 12.3130 | yes | 1.2180 | 1.2028 | 0.9810 | yes |
| W2 | hi | −0.05 | 17.3926 | yes | 1.1961 | 1.1929 | 0.9749 | yes |
| W2 | hi | +0.05 | 21.8960 | no | 1.1726 | 1.2121 | 0.9906 | yes |
| W2 | hi | +0.20 | 30.9289 | no | 1.1283 | 1.1342 | 1.0141 | yes |
| W3 | lo | −0.20 | 8.8382 | no | 1.0313 | 1.0126 | 1.0060 | no |
| W3 | lo | −0.05 | 12.4842 | no | 1.0875 | 1.1090 | 1.0051 | no |
| W3 | lo | +0.05 | 15.7167 | yes | 1.1368 | 1.1361 | 0.9884 | yes |
| W3 | lo | +0.20 | 22.2005 | yes | 1.1961 | 1.2266 | 0.9908 | yes |
| W3 | hi | −0.20 | 21.0684 | yes | 1.1899 | 1.1750 | 1.0203 | yes |
| W3 | hi | −0.05 | 29.7599 | yes | 1.2041 | 1.1986 | 1.0155 | yes |
| W3 | hi | +0.05 | 37.4654 | no | 1.1809 | 1.1715 | 0.9924 | yes |
| W3 | hi | +0.20 | 52.9213 | no | 1.1189 | 1.1304 | 0.9848 | yes |

Against the pre-stated expectation:

- **Exit status does not switch at the edges.** At four of the six
  edges — both of W1's, W2's upper edge, and W3's upper edge — NEES
  exits on both sides. W1's `sigma2 / P` stays between 1.72 and 2.73
  across all eight of its straddle points, far above the band edge,
  and at W2's and W3's upper edges it is still 1.12–1.18 at the
  outermost points, so there is no state change for the edge to
  coincide with.
- **The two apparent switches are the `sigma2 / P` crossing, not the
  edge.** At W2's and W3's lower edges the measured status differs
  between the outer pair (no exit) and the inner pair (exit). But in
  both cases the closed form crosses the band edge 1.128 in the same
  stretch, displaced from the classification edge: for W2 between
  the +0.05 point (`sigma2 / P` = 1.105) and the +0.20 point
  (1.133), inside the window; for W3 between the −0.05 point
  (1.088) and the +0.05 point (1.137), just inside the edge. Where
  NEES changes state, it changes where `sigma2 / P` crosses about
  1.128, as the expectation said.
- **Two measured exits are marginal and noise-assisted.** At W2's
  lower-edge +0.05 point NEES = 1.1283 clears the band edge 1.1277
  by 0.0006 while its closed form is 1.105; at W3's upper-edge
  +0.20 point NEES = 1.1304 with closed form 1.119. These are Monte
  Carlo noise at the margin — the same effect as the scored sweep's
  marginal control exit, and the reason the band is conservative.
- So the coincidence condition stated in advance — exit status
  switching between the inner and outer points at all six edges —
  **does not hold** (2 of 6 edges, both accounted for by the
  `sigma2 / P` crossing). The pre-stated expectation is borne out:
  in this harness NEES follows `sigma2 / P` smoothly across the
  classification's edges and does not change state at them.

**Part B.** No exits at any of the 24 points: NEES stayed in
`[0.979, 1.034]` and NIS in `[0.974, 1.022]`, both inside
`[0.8799, 1.1277]` — including all 12 points inside the failure
sets, where the classification verdict is fail. The pre-stated
expectation holds exactly. The harness diagnostic (simulated
actual variance against `sigma2`) for these points sat within
−2.1% to +3.4%; with no exits, there is no exit to flag as a
harness or `O(dt)` effect.

| Window | Edge | Offset (dec) | `Pi` | `sigma2 > R2` | `sigma2 / P` | NEES | NIS | Band exit |
|---|---|---|---|---|---|---|---|---|
| W1 | lo | −0.20 | 0.9099 | no | 1.7206 | 1.0128 | 1.0217 | no |
| W1 | lo | −0.05 | 1.2852 | no | 1.9397 | 0.9823 | 0.9967 | no |
| W1 | lo | +0.05 | 1.6180 | yes | 2.1057 | 0.9981 | 1.0009 | no |
| W1 | lo | +0.20 | 2.2855 | yes | 2.3749 | 0.9944 | 0.9909 | no |
| W1 | hi | −0.20 | 25.0727 | yes | 2.7324 | 1.0014 | 1.0089 | no |
| W1 | hi | −0.05 | 35.4161 | yes | 2.4474 | 0.9792 | 0.9970 | no |
| W1 | hi | +0.05 | 44.5863 | no | 2.2469 | 0.9977 | 1.0000 | no |
| W1 | hi | +0.20 | 62.9798 | no | 1.9540 | 1.0086 | 1.0092 | no |
| W2 | lo | −0.20 | 0.9652 | no | 1.0660 | 0.9942 | 1.0094 | no |
| W2 | lo | −0.05 | 1.3633 | no | 1.0877 | 1.0215 | 0.9872 | no |
| W2 | lo | +0.05 | 1.7163 | yes | 1.1047 | 1.0109 | 1.0056 | no |
| W2 | lo | +0.20 | 2.4244 | yes | 1.1334 | 0.9940 | 0.9802 | no |
| W2 | hi | −0.20 | 12.3130 | yes | 1.2180 | 0.9983 | 0.9745 | no |
| W2 | hi | −0.05 | 17.3926 | yes | 1.1961 | 1.0343 | 0.9903 | no |
| W2 | hi | +0.05 | 21.8960 | no | 1.1726 | 1.0060 | 1.0138 | no |
| W2 | hi | +0.20 | 30.9289 | no | 1.1283 | 0.9847 | 1.0062 | no |
| W3 | lo | −0.20 | 8.8382 | no | 1.0313 | 1.0201 | 1.0050 | no |
| W3 | lo | −0.05 | 12.4842 | no | 1.0875 | 0.9995 | 0.9880 | no |
| W3 | lo | +0.05 | 15.7167 | yes | 1.1368 | 1.0265 | 0.9904 | no |
| W3 | lo | +0.20 | 22.2005 | yes | 1.1961 | 0.9876 | 1.0199 | no |
| W3 | hi | −0.20 | 21.0684 | yes | 1.1899 | 0.9972 | 1.0147 | no |
| W3 | hi | −0.05 | 29.7599 | yes | 1.2041 | 0.9922 | 0.9919 | no |
| W3 | hi | +0.05 | 37.4654 | no | 1.1809 | 1.0121 | 0.9843 | no |
| W3 | hi | +0.20 | 52.9213 | no | 1.1189 | 1.0133 | 0.9938 | no |

Read together, Parts A and B show the two families measuring
different things at the edges, directly: the same operating points
that exit decisively in Part A are fully consistent in Part B once
the filter reports the covariance of the gain it actually applies.
The Part A exits at and around the windows are the belief gap —
reported `P(Pi)` against an applied suboptimal gain — not a
property of the window edges. This section is exploratory and
carries no verdict on claims (a) or (b).
