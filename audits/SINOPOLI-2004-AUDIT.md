# Audit: Sinopoli, Schenato, Franceschetti, Poolla, Jordan & Sastry (2004), scalar case

**Paper:** B. Sinopoli, L. Schenato, M. Franceschetti, K. Poolla,
M. I. Jordan, S. S. Sastry, "Kalman Filtering with Intermittent
Observations", *IEEE Transactions on Automatic Control* 49(9)
(2004), 1453–1464.
Public draft used: https://www.paradise.caltech.edu/~massimo/homepage/papers/TACKalman.pdf

**What this is:** the second v0.2 third-party audit for this
repository. The paper's scalar case (its Section IV) was recomputed
from its published parameters, its published critical value was
checked, and the result was read through the failure-set
classification of Holder (2026), Zenodo concept DOI
[10.5281/zenodo.23439074](https://doi.org/10.5281/zenodo.23439074).
Code: `audits/sinopoli2004.py`; runnable check:
`python audits/run_sinopoli2004.py`; tests:
`tests/test_sinopoli2004.py`.

**Notation warning.** The paper's λ is the *arrival probability* of
an observation, written `lam_arr` in the code. It is not the OU
mean-reversion rate `lam` of the `kfclass` package. The two never
appear in the same formula here.

## What the paper publishes

The model is a discrete-time Kalman filter whose observations arrive
as an i.i.d. Bernoulli process with probability `lam_arr`. With `P`
the a priori error covariance, the one-step recursion (their
Eq. (16)) applies, at each step,

- `h(P) = A P A' + Q` — after a **dropped** packet;
- `g(P) = h(P) − A P C' (C P C' + R)⁻¹ C P A'` — after a **received**
  packet.

Three results of the paper drive this audit:

- **Theorem 2 (phase transition).** There is a critical value
  `lam_c` such that `E[P_t]` is bounded for `lam_arr > lam_c` and
  diverges (for some initial condition) for `lam_arr <= lam_c`.
- **Theorem 3 (bounds).** `lam_c >= 1 − 1/alpha^2` with
  `alpha = max_i |eigenvalue_i(A)|`, and `lam_c` is at most an
  LMI-computed upper bound. Section IV shows the two bounds
  *coincide* when `C` is invertible — which includes the scalar
  case — so there `lam_c = 1 − 1/alpha^2` exactly.
- **The MARE and Theorem 4 (a bound on the mean).** The modified
  algebraic Riccati equation (their Eq. (17)) is the deterministic
  operator `g_lam(X) = A X A' + Q − lam A X C' (C X C' + R)⁻¹ C X A'`,
  equivalently `(1 − lam) h(X) + lam g(X)`. It is concave in `X`
  (their Lemma 1), so by Jensen's inequality
  `E[P_{t+1}] = E[g_lam(P_t)] <= g_lam(E[P_t])`, and Theorem 4
  bounds the limiting mean above by the MARE fixed point:
  `lim E[P_t] <= Vbar`, `Vbar = g_lam(Vbar)`. In the paper's own
  framing, then, the MARE fixed point `P_mare(lam)` computed in this
  audit is a deterministic **upper bound** on the limiting expected
  covariance — not the expected covariance itself. A corollary used
  repeatedly below: if a finite MARE fixed point existed at some
  `lam`, it would bound `E[P_t]` there; so no fixed point can exist
  at or below `lam_c`.

The Section IV example is scalar:

```
A = −1.25,   C = 1,   Q = 1,   R = 2.5
```

and the paper states: "For this system we have `lam_c = 0.36`" —
which is `1 − 1/1.25² = 1 − 0.64 = 0.36` exactly. Its Figure 1
plots the steady state of the upper and lower bounds on `E[P]`
against `lam`, both tending to infinity as `lam` approaches
`lam_c` from above.

## What was recomputed, and what matched

### The critical value

`critical_value(−1.25) = 1 − 1/1.5625 = 0.36`, matching the
published `lam_c` to all printed digits (checked to 1e-12 in code).

### The MARE curve

`P_mare(lam)` was computed by iterating `g_lam` from `x0 = 0`
(cap 1e12, budget 200000 iterations). It is the paper's upper bound
on `lim E[P_t]`:

| `lam` | MARE outcome |
|---|---|
| 0.30 | diverged: exceeded 1e12 at iteration 276 |
| 0.36 (= `lam_c`) | no convergence in 200000 iterations; iterate still growing, at 481230 |
| 0.37 | `P_mare = 155.032045` (1509 iterations) |
| 0.40 | `P_mare = 39.512342` |
| 0.50 | `P_mare = 11.955894` |
| 0.70 | `P_mare = 5.400750` |
| 0.90 | `P_mare = 3.661150` |
| 0.99 | `P_mare = 3.230582` |

The pattern is exactly the paper's phase transition, seen through
its own bound: below `lam_c` the iteration runs away
geometrically; *at* `lam_c` it neither converges nor explodes —
it creeps (after 200000 iterations it has reached ≈ 4.8e5 and is
still growing, the sub-geometric growth expected at a critical
value, where no fixed point exists); just above `lam_c` the fixed
point is finite but large (155.03 at 0.37), and it decreases
strictly as `lam` grows, as the paper's Figure 1 shows.

### Monte Carlo of the true random recursion

20000 independent covariance trajectories per arrival rate
(vectorised; the covariance is deterministic given the arrivals, so
no state simulation is needed), `T = 500`, `P_0 = 1`, seed
20241204. Sample means of `P`:

| `lam` | t = 125 | t = 250 | t = 500 | late-window mean |
|---|---|---|---|---|
| 0.30 | 282.2 | 383.5 | 772.6 | 450.6 |
| 0.36 | 50.5 | 86.1 | 55.2 | 71.8 |
| 0.40 | 23.9 | 33.9 | 22.6 | 29.2 |
| 0.50 | 10.87 | 10.72 | 10.35 | 10.58 |
| 0.70 | 5.216 | 5.120 | 5.062 | 5.140 |

What Monte Carlo can and cannot show here, stated plainly:

- **Above `lam_c`, it settles, below the MARE bound.** At
  `lam = 0.70` two seeds give final means 5.0616 and 5.1086
  (within 2% of each other), both below `P_mare = 5.4008`; at
  `lam = 0.50`, 10.35 against a bound of 11.96. This is the
  Theorem 4 relationship `lim E[P] <= Vbar`, seen from below.
- **At and below `lam_c`, the sample mean is not an estimate of
  anything finite.** The true mean is infinite; the sample mean is
  carried by the rare longest drop runs in the ensemble (single
  trajectories reach 1.2e7 at `lam = 0.30`), and it fluctuates
  between checkpoints — at `lam = 0.36` it goes 50.5 → 86.1 →
  55.2 as individual monster trajectories receive a packet and
  collapse. Convergence just above `lam_c` is also slow and the
  sample mean is biased low (at 0.40: ≈ 23–34 against a MARE bound
  of 39.5). The audit reports these numbers *as* fluctuation, not
  as measurements of `E[P]`.

## The classification reading

Stated plainly first: **this is an analogue application, not an
instance of the thesis result.** Sinopoli et al.'s model is a
discrete-time intermittent-observation filter; the Holder
classification is proved for continuous-time scalar OU filters, and
the `kfclass` classifier does not apply here. What carries over is
the shape language, applied to the MARE surrogate curve
`P_mare(lam)` — and on that curve the reading is exact, not
metaphorical:

- **For a finite tolerance `R2`, the failure set
  `{lam : P_mare(lam) > R2}` is a lower ray.** `P_mare` is
  continuous and strictly decreasing in `lam` on `(lam_c, 1)` and
  blows up at `lam_c`, so the failure set is `lam < lam*(R2)` for a
  single edge `lam*(R2)`.
- **The edge has a closed form.** At a fixed point,
  `P = h(P) − lam · corr(P)` with `corr(P) = A²P²/(P + R)`, so
  setting `P = R2` gives
  `lam*(R2) = ((A² − 1) R2 + Q)(R2 + R) / (A² R2²)`. Computed
  edges, each verified by feeding `lam*` back into the MARE solve
  and recovering `R2`:

  | `R2` | `lam*(R2)` |
  |---|---|
  | 10 | 0.530000 |
  | 50 | 0.391440 |
  | 200 | 0.367740 |
  | 1000 | 0.361542 |

- **The published critical value is the infinite-tolerance limit
  of the classification edge.** As `R2 → ∞`,
  `lam*(R2) → (A² − 1)/A² = 1 − 1/A² = 0.36 = lam_c`. In
  classification terms, Sinopoli's phase transition is what the
  lower-ray failure set leaves behind when the tolerance is removed
  entirely: every finite tolerance has its edge strictly above
  `lam_c`, and the edges decrease to `lam_c`. The paper's Figure 1
  — both bounds blowing up at `lam_c` — is the picture of exactly
  this limit.

These edges are computed from the MARE surrogate (the paper's
upper bound on the mean), not from the true `E[P]`; since
`lim E[P] <= P_mare`, the true finite-tolerance edges lie at or
below the ones tabulated here. That qualification is part of the
result, not a footnote to it.

## Limits of this audit

- **Scalar example only.** The coincidence of the bounds at
  `lam_c = 1 − 1/alpha²` is the paper's Section IV special case
  (C invertible). In general the critical value sits strictly
  between the paper's bounds — the Mo & Sinopoli (2008) example in
  this same repository (`audits/MO-SINOPOLI-2008-SETUP.md`) is
  precisely a case where the lower bound is not tight.
- **The MARE curve is a bound, not the mean.** Everything in the
  classification reading is about `P_mare(lam)`. The Monte Carlo
  section shows the true mean sitting below it where both exist,
  but no exact finite-tolerance edge for the true `E[P]` is
  computed or claimed.
- **Monte Carlo near criticality is illustrative, not
  confirmatory.** The confirmatory evidence for `lam_c = 0.36` is
  the closed form and the MARE pattern; the simulation only shows
  the expected heavy-tailed behaviour.
- Sinopoli et al. did not use, endorse, or comment on this
  reading; the classification framing is this repository's, applied
  to their published numbers after the fact.
