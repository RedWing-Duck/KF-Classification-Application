# Chapter 7 applications: the power family and sensor delay

`applications/chapter7_power_delay.py` implements thesis sections
7.3 and 7.4 (Holder 2026), the two regimes beyond section 6.2 in
which the *optimal* filter itself produces a bounded failure window.
Before this module existed, the repo quoted both results only in
prose — and the section 6 note's claim that 6.2 is "the one place"
the optimal filter windows was flagged as an overstatement by the
thesis-alignment audit of 2026-12-09 (its section 3.2). Runner:
`applications/run_chapter7.py`. Tests:
`tests/test_chapter7_power_delay.py`.

## What was implemented

### Section 7.3 — the power family (thesis p. 47)

Coloured measurement noise with spectrum and variance

    S_{beta,tau}(omega) = K tau^beta / (1 + tau^2 omega^2),
    v(tau) = Var eta = (K/2) tau^(beta-1),     tau in (0, inf), K > 0.

`p_power_family(tau, beta, K, lam, Sig)` is the optimal error: the
root of Proposition 6.10 (thesis p. 34) with v = v(tau),

    A(tau) P^2 + B P - C = 0,   A = (1 - lam tau)^2 / tau,
    B = 4 (Sig + lam v),        C = 4 Sig v,
    P = 2C / (B + sqrt(B^2 + 4AC)).

`power_sweep(beta, K, lam, Sig)` returns the `(f, df)` pair for
`kfclass.core.analyse` / `classify`, with `df` the implicit
derivative from the proof of Theorem 7.9 (thesis p. 47):
Phi_tau = A' P^2 - 4 v' (Sig - lam P), Phi_P = 2AP + B,
A' = (lam^2 tau^2 - 1)/tau^2, v'/v = (beta - 1)/tau.

Evaluation details that matter:

* `p_power_family` works in the v-scaled variables (A/v, B/v, C/v),
  with A/v formed as `((1 - lam tau) tau^(-beta/2))^2 (2/K)`.
  Forming `(1 - lam tau)^2` and `tau^(-beta)` separately overflows /
  underflows against each other at the classifier's probe extremes
  (tau = 1e250, beta = 3/2 produced inf * 0 = NaN in the first
  draft); the scaled form returns the true Theorem 7.8 limits
  (0, F, or sigma_*^2) at tau = 1e±250 for every beta in [-1, 3]
  tested, never a NaN.
* `df` evaluates Phi_tau in the tau-scaled form
  `tau * Phi_tau = (lam^2 tau - 1/tau) P^2 - 4 (beta-1) v (Sig - lam P)`,
  where the two leading terms as tau -> 0 *add* to
  -2 Sig K beta tau^(beta-1) instead of cancelling; this keeps the
  derivative's sign reliable throughout the windowed band.

### Section 7.4 — sensor delay (thesis pp. 48–49)

`p_delay(d, lam, Sig, Pi)` is Proposition 7.11's formula

    P(d) = F - exp(-2 lam d) (F - sigma_*^2(Pi)),   F = Sig / lam,

with sigma_*^2 taken from `kfclass.core` (`sigma2(g_star(Pi), Pi)`,
the thesis's Proposition 3.5 optimum) rather than a re-derived
closed form. `delay_sweep(lam, Sig, Pi)` sweeps the latency profile
d(theta) = theta e^{-theta}, with the analytic derivative
f'(theta) = 2 lam (F - sigma_*^2) e^{-2 lam d} e^{-theta} (1 - theta),
positive on (0, 1), negative on (1, inf).

## Reproductions vs computed consequences

Printed-value reproductions (values printed in the thesis):

| Witness | Source | Result |
|---|---|---|
| P(0) = 0.0099505, P(1/e) = 0.0099763 at lam = 1, Sig = 0.01, Pi = 1 | Prop 7.11 worked example, p. 49 | reproduced to printed precision (abs err < 5e-8) |
| Pmax = 0.008333 at tau = 1; window (0.091673, 10.908327) at R2 = 0.8 Pmax, for lam = 1, Sig = 0.01, v = 0.05 | section 6.2 / Fig B.7, read through section 7.3's beta = 1, K = 2v identification | reproduced; classifier returns the window with those edges (rel err < 1e-5) |
| Classes along theta: All / window / Empty as R2 crosses sigma_*^2 and P(1/e) | Prop 7.11 statement | reproduced exactly; one turning point, at theta = 1 |

Computed consequences (from the thesis's formulas; the thesis
prints no such numbers, and the tests label them accordingly):

* beta = 3/2, K = 2, lam = 1, Sig = 0.01: single maximum
  Pmax = 0.00992375 at tau = 3.0231; at R2 = 0.8 Pmax the failure
  set is the bounded window **(0.0420951, 17102.387)** — the
  Theorem 7.8(3) / 7.9 window at a beta that is neither of Chapter
  6's two normalisations.
* beta = 1/2, K = 1: exactly one turning point (a maximum),
  per Theorem 7.9.
* beta = 0 and beta = 1 agree with the section 6.1 / 6.2 modules
  (`p_matched_power`, `p_matched_variance`) to 1e-12 relative —
  exact algebra (section 7.3's identifications K = 1/Pi and
  K = 2v), checked numerically.
* Proposition 7.10 duality, P_{beta,K}(tau) =
  P_{2-beta, K lam^(2-2beta)}(1/(lam^2 tau)), holds to 1e-12
  relative at the tested points, including lam = 2.
* Theorem 7.8 boundary limits: beta = 2 increases to
  sigma_*^2(lam^2/K) (= sigma_*^2(1) = 0.0099505 at K = 1), not F;
  beta = -1/2 decreases from F; beta = 5/2 tends to F at infinity.

## Gaps and ambiguities

* **Everything in sections 7.3 and 7.4 was implementable as
  stated.** The only dependency outside those sections is
  sigma_*^2(Pi) (used by 7.4, defined by Proposition 3.5 /
  section 7.1's setup); it is evaluated through the repo's existing
  `kfclass.core` optimum, so no section 7.1–7.2 construction had to
  be re-implemented or guessed.
* **beta = 0 exactly is not classified through `power_sweep`.**
  There the derivative's leading terms cancel identically (the
  family degenerates to the section 6.1 sweep) and the scaled
  derivative formula loses its sign guarantee. The value function
  is exact there (it reproduces `p_matched_power` to 1e-12); the
  classification of the beta = 0 sweep is the section 6.1 lower
  ray, already covered by `applications/correlated_noise.py`.
* **Ordered regimes need a restricted analyse grid.** For beta
  outside (0, 2) the curve saturates to its endpoint limit to
  machine precision over whole decades (e.g. beta = 2 is within
  rounding of sigma_*^2 beyond tau ~ 1e12; beta = -1/2 is within
  rounding of F below tau ~ 1e-12). Derivative samples in the
  saturated tail are rounding noise, and the default scan read
  them as spurious turning points at the limit value (1 turn for
  beta = 2, 3 for beta = -1/2). The tests and runner therefore
  analyse beta = 2 with `grid_hi=8` and beta = -1/2 with
  `grid_lo=-12`, which give 0 turns and the correct ordered
  classes; the endpoint limits come from `f` probes and are
  unaffected by the grid. Inside the windowed band the default
  grid is clean (0 unresolved cells in the tested cases).
* **The delay sweep's far tail is machine-flat.** For
  theta >~ 745, e^{-theta} underflows, d = 0 and f is identically
  sigma_*^2 with df = 0. That is the true endpoint behaviour to
  machine precision; in the tested classification the scan still
  returned exactly one turning point and no unresolved cells.
