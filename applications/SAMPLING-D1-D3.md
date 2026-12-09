# Sampling applications: thesis sections 6.3–6.5 (families D1–D3)

Status: implemented and tested, exploratory run #3 (December 2026).
Code: `applications/sampling_d1_d3.py`; runner:
`applications/run_sampling.py`; tests:
`tests/test_sampling_d1_d3.py` (24 tests). Nothing here changes the
proved scalar theory; this run implements the thesis's own sampled
model and checks its printed claims numerically.

## What was implemented

The thesis's M-P sampled model (section 6.3). An OU process with
rate `lam`, stationary variance `F = Sig / lam`, is sampled every
`dt`; `a = exp(-lam dt)`, `s = 1 - a^2`, `vs = 1 / (Pi dt)`,
`phi = F Pi dt`. The estimator is the sampled-OU relay with
prediction decay: between samples the estimate decays by `a`, at a
sample it moves a fraction `L` toward the measurement,

    xhat <- (1 - L) a xhat + L z,

with steady-state errors (posterior `P+`, prior `P-`, and the
period average `Pbar`, the primary metric)

    P+   = ((1-L)^2 F s + L^2 vs) / (1 - (1-L)^2 a^2),
    P-   = a^2 P+ + F s,
    Pbar = F - (F - P+) s / (2 lam dt).

**Relay vs EWMA (per the thesis-alignment audit, sections 4.1 and
5.3).** This is *not* the pure EWMA `xhat = (1-alpha) xhat + alpha
z`. The prediction decay `a` is part of the filter: it is what makes
the small-`dt` limit the continuous filter at all, and it changes
the numbers (the audit's lag figures at `phi = 0.98, L = 0.08`:
0.02263 for the relay vs 0.01889 for a pure EWMA). Both updates
happen to share the Roberts factor `L / (2 - L)` in the excess
condition, which is exactly why the two are easy to confuse; the
implementation here is the relay throughout, and
`test_prop_613_printed_formulas` pins it against an independent
transcription of the thesis's printed `P+` and Proposition 6.13's
printed `P-`.

Families swept along `dt` (the thesis's framing: the swept variable
is the sampling interval, at fixed `(lam, Sig, Pi) = (1, 0.01, 1)`
unless stated):

- **Fixed gain** `L` (benchmark, section 6.3).
- **D1**, sampled relay: `L = 1 - exp(-G dt)` (section 6.4).
- **D2**, discrete Bayesian weight: `L = c Pi dt / (Pi dt + Pi0)`,
  model range `0 < c < 2`.
- **D3**, discrete KF over-trusting the precision by `rho`: gain of
  the KF run at believed variance `vs / rho`, implemented in that
  form; the thesis's `m` (with `L = m / (1 + m)`) is recovered as
  the believed prior variance in units of the believed measurement
  variance, and `test_d3_m_satisfies_thesis_Q` checks it against the
  thesis's printed `Q(m) = m^2 + s (1 - rho phi) m - s rho phi = 0`.
- **Optimal gain along `dt`** (Theorem 6.19): the true discrete KF,
  whose prior variance `M` is the positive root of
  `M^2 + s (vs - F) M - s F vs = 0`, `L* = M / (M + vs)`.

Each family exposes `(f, df)` sweeps per metric for
`kfclass.core.analyse`/`classify`, with `df` the exact derivative
along `dt`, computed in divided (per-unit-`dt`) form so the
`dt -> 0` limits are evaluated without cancellation.

## Printed-value reproductions (witnesses)

From the thesis text of sections 6.3–6.5, all reproduced:

1. **Section 6.5 worked example** (D1, `G = 0.5`): posterior rises
   from `0.09` to a single maximum **0.20457 at dt = 2.4645**, then
   falls to 0 — one turn, at the printed location and value;
   classes as `R2` varies: lower ray (0.05), window (0.15), Empty
   (0.21), matching the D1-posterior row of Numerical result 6.21.
2. **Excess edge dtE = 100 "to 20 digits"**: at `R2 = F` the D1
   posterior classifies lower ray with edge `log10(dt) = 2` to
   1e-9 (Propositions 6.15 + 6.13: `tanh(G dtE / 2) = F Pi dtE`).
3. **Averaged dip 0.0099875 at dt = 200** (printed, "a dip of
   0.125%"): one minimum at the printed value (to 5e-8) and
   location; two rays at `R2 = 0.00999` (Proposition 6.20).
4. **Proposition 6.16 edge**: D2 at `c = Pi = Pi0 = 1` gives
   `dtE = (c - 2 F Pi0) / ((2 - c) F Pi) = 98`; the classifier's
   edge is `log10(98)` to 1e-9, in both the posterior and the
   averaged metric (shared excess set, Lemma 6.14). At
   `kappa = c / (F Pi0) = 1 <= 2` the excess set is Empty.
5. **Proposition 6.16's c = 3 warning example** (outside the model
   range, printed as a warning): `P+ > F` at every sampled `dt`,
   and `P+ -> 4F` (0.04 at `dt = 1e10` to 1e-7).
6. **Proposition 6.17 onset band**: with `nu = 2 Sig Pi / lam^2 =
   0.02`, no excess near `dt = 0` for `rho in {2.01, 2.02}` (the
   boundary `rho = 2 + nu` itself included — the thesis's expansion
   there is negative), excess for `rho in {2.05, 3}`. Proposition
   6.17's closed excess condition agrees with the direct
   computation `P+ > F` on all 2,500 sampled points across five
   `rho` values.
7. **D3 census spot check**: the thesis prints "the D3 excess set
   at R2 = F (posterior) was a lower ray or Empty in 1,000 of 1,000
   sets"; at `rho = 1.5` it is Empty and at `rho = 3, 10` a lower
   ray.

Printed *claims* used as witnesses (no new numbers printed, the
claim itself is the witness):

- **Proposition 6.13**: the excess equivalence
  `P- > F iff P+ > F iff Pbar > F iff L/(2-L) > phi` on 400 random
  fixed-gain points (see the float caveat below), and the optimal
  gain bound `L*/(2-L*) < phi/2` for every `dt`.
- **Proposition 6.15**: excess Empty at `G = 0.019 < 2 F Pi`.
- **Proposition 6.18**: the `dt -> 0` limits through
  `kfclass.core.sigma2` (`D1 -> sigma2(G, Pi)`,
  `D2 -> sigma2(c Pi / Pi0, Pi)`, `D3 -> sigma2(G_rho, Pi)` with
  `G_rho = -lam + sqrt(lam^2 + 2 rho Sig Pi)`, optimal ->
  `sigma_*^2 = 0.0099505`), and the `dt -> inf` limits (D2
  posterior `-> (1-c)^2 F`, D3 posterior `-> 0`, D1 prior `-> F`
  from below).
- **Theorem 6.19**: strict monotonicity of the optimal posterior
  (decreasing) and prior/averaged (increasing) on `dt in
  [1e-3, 10]`, and all six stated classes (lower ray / Empty;
  All / upper ray / Empty).
- **Section 6.5, G = 0.019**: the averaged error has a maximum,
  then a minimum *below the starting value* `sigma2(0.019, 1) =
  0.0099907` (computed: max 0.0099919 at dt = 17.8, min 0.0099865
  at dt = 149.5) — two rays below threshold, as the thesis states.

## Computed consequences (not printed in the thesis)

- **Constructed prior two-rays case** (Proposition 6.20 at float-
  resolvable depth): `G = 3, Pi = 100` gives a prior minimum
  0.009806 at `dt = 1.2701`, lower ray at `R2 = F`, two rays at
  `R2 = 0.0099`.
- **Prior excess edge of the worked example via the factored gap**:
  the root of `a^2 (P+ - F)` on `[90, 110]` is `dt = 100` to 1e-6
  (see caveat 1).
- **Derivative consistency**: every sweep's analytic `df` matches a
  central difference of its own `f` to scaled error < 1e-3 on
  `dt in [1e-2, 1e2]`.
- **Census detail**: over the 42 census curves the largest
  turning-point count is 2, attained only by the thesis's own
  `G = 0.019` averaged example; D2/D3 prior and averaged minima sit
  at roughly twice the `dt` of the corresponding posterior
  features, as the `a^2` and averaging factors suggest.

## Conjecture 6.22 — numerical evidence only

The thesis's Conjecture 6.22 (D1–D3 have at most two turning
points along `dt` in every metric) is **open**; the thesis knows no
proof and none is claimed here. The runner and
`test_conjecture_6_22_evidence_*` run a 42-curve census (D1: six
`(G, Pi)` pairs; D2: five `(c, Pi0)` pairs; D3: three `rho`; all
three metrics; grid `dt in [1e-6, 1e6]`): the maximum turning-point
count found is **2**, matching the conjecture's direction, with no
unresolved cells. This is evidence in the spirit of the thesis's
own Numerical result 6.21, on a much smaller census (theirs: 2,000
sets per family; the class inventory of 6.21 is *not* reproduced
here — only the D1-posterior and D3-excess class claims above are
spot-checked, at the worked parameters).

## Ambiguities and resolutions

1. **The prior's dip is below float resolution in the worked
   example.** At `G = 0.5` the prior's gap below `F` past
   `dt = 100` is `a^2 (P+ - F) ~ 1e-90`; the float value of `P-` is
   exactly `F` there, so `classify` on the prior curve at
   `R2 = F` cannot see the edge. (The thesis hit the same wall:
   its Task 12 pre-registered check failed on zero tolerance for
   this dip and passed on re-check with dip-scaled tolerance.)
   Resolution: the edge is located on Lemma 6.14's factored gap
   (`prior_gap`), which stays resolvable, and the two-rays
   conclusion is additionally verified at `Pi = 100`, where the
   dip is O(1e-4) deep and the float curve resolves it directly.
   The same effect caps Proposition 6.13's equivalence test: the
   raw `P-` sign is checked where float resolves it (`dt <= 10`),
   the factored gap's sign out to `dt = 350` (beyond which even
   `e^{-2 dt}` underflows binary64).
2. **The averaged derivative at `dt -> 0`.** `Pbar` approaches its
   limit quadratically (measured for D1: `Pbar - sigma2(G, Pi) ~
   -1.507e-4 dt^2`), so `Pbar'` is a cancelling difference near 0
   and double precision resolves its sign only above `dt ~ 1e-15`.
   Resolution (same pattern as the Chapter 7 module's grid
   restrictions): averaged sweeps are analysed on `grid_lo = -8`;
   all structure of these families lives far above `1e-8`, and the
   endpoint limits are probed separately regardless.
3. **D3's definition.** Section 6.4 defines D3 through
   `Q(m)`; the equivalent KF-at-believed-variance form is stated in
   the same breath ("the Kalman gain at believed variance
   `vs / rho`"). The module implements the believed-variance form
   (it reuses the optimal-gain solver and stays stable where the
   `Q` route's `phi = F Pi dt` overflows) and tests `m` against the
   printed `Q` directly, so the equivalence is verified, not
   assumed.
4. **`limit_check` on posterior curves.** The posterior's limit at
   `dt -> inf` decays like `1 / dt`, so `analyse`'s two probes
   (`1e200` vs `1e250`) legitimately differ and it reports
   `limit_check = [True, False]`. The limit is 0; the flag is the
   check working as designed on a non-constant tail, not an error.
5. **The thesis's census counts are not witnesses.** The "178 of
   1,000" band count in Proposition 6.17's remark and the 2,000-set
   inventory of Numerical result 6.21 depend on the thesis's census
   parameter distribution, which the text does not print; they are
   recorded as the thesis's claims, and only their *statements*
   (the band has no onset excess; the named classes occur) are
   tested here.
6. **Definitions pulled from earlier sections.** `sigma2(G, Pi)`
   and `sigma_*^2` are the continuous-time errors of Chapter 4 /
   section 6.1, taken from `kfclass.core` unchanged (that is what
   makes the Proposition 6.18 limit tests independent of this
   module). `F = Sig / lam` and `phi = F Pi dt` are as printed in
   section 6.3. No formula had to be invented: every sampled
   formula used is printed in sections 6.3–6.5.
