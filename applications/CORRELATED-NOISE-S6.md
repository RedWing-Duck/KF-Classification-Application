# Application — Correlated noise (thesis §6): the normalisation changes the topology

This is the first "step further" application: not another third-party
audit, but a different aspect of the thesis itself — §6, what happens
when the measurement noise is correlated — run through the classifier's
way of reading a curve, with the thesis's own worked values as the
oracle. Code: `applications/correlated_noise.py`; runnable check:
`python applications/run_correlated_noise.py`; tests:
`tests/test_correlated_noise.py`.

## The setup

Give the measurement noise a memory — a correlation time τ — and sweep
τ. There are two natural ways to keep the noise "the same size" while
its bandwidth narrows, and §6 does both:

- **§6.2, matched variance** (Proposition 6.10 / Counterexample 6.11):
  hold the noise variance v fixed. The optimal stationary error is the
  positive root of A(τ)P² + BP − C = 0 with A(τ) = (1 − λτ)²/τ,
  B = 4(Σ + λv), C = 4Σv.
- **§6.1, matched zero-frequency power** (Proposition 6.4 /
  Theorem 6.6): hold the zero-frequency power fixed at 1/Π, so precision
  Π enters. In dimensionless coordinates ν = 2ΣΠ/λ², t = λτ, floor
  F = Σ/λ: P/F = 2 / (1 + νt + √((1 + νt)² + ν(1 − t)²)).

## What the classification finds

**§6.2 windows.** A(τ) vanishes at τ = 1/λ, so P humps: peak
Pmax = Σv/(Σ + λv) exactly at τ = 1/λ, where the noise's memory matches
the state's. At the Stage 6 / Task 10 verification record's worked
parameters for Proposition 6.10 (λ = Σ = v = 1; the thesis's own §6.2
worked example instead uses Σ = 0.01, v = 0.05, Pmax = 0.008333):

- Pmax = 0.5000000000 at τ = 1 (record: 0.50)
- At R² = 0.40 the failure set is the bounded window
  (τ−, τ+) = (0.145898, 6.854102) (record: ≈ (0.146, 6.85)), with
  τ− · τ+ = 1.0000000000 = 1/λ² exactly.

This is one of the regimes where the *optimal* filter itself produces
a bounded window (the β=1 slice of Theorem 7.8's 0<β<2 window band;
see also Proposition 7.11) — the shape that everywhere else in the
thesis certifies miscalibration.

**§6.1 does not.** P is strictly decreasing in τ (Theorem 6.6), so the
failure set can only be a lower ray. At the thesis's worked example
(λ = 1, Σ = 0.01, Π = 1) the module reproduces the recorded values
exactly: P(1) = 0.0098039, P(10) = 0.0067813; at R² = 0.0075 the
failure set is the lower ray (0, 7.8552).

The window edges are computed in closed form (setting P = R² in the
quadratic and solving for τ, with the small root taken from
τ− · τ+ = 1/λ²), not by a bracketed search — at extreme tolerances
such as R² = 1e-7 the edges sit near 2.5e-15 and 4.0e14, outside any
fixed search range. A regression test covers that case.

## The point

Same physical change — narrowing the noise bandwidth — under two
normalisations, and the failure-set topology flips: a bounded window
in one, a single threshold crossing in the other. "The normalisation
is a modelling choice, and it changes the topology." (§6.2)

Scope: these are the thesis's own §6 results, recomputed from its
equations; nothing here is a new claim. The discrete AR(1) stress
tests in the author's Stage 6 report (windows at every gain tested,
including the perfectly matched one) are simulation evidence in the
same direction, recorded in the thesis's validation record, and are
not recomputed here.
