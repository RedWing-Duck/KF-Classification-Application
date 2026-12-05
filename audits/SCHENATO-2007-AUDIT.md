# Audit: Schenato, Sinopoli, Franceschetti, Poolla & Sastry (2007), critical-probability bounds

**Paper:** L. Schenato, B. Sinopoli, M. Franceschetti, K. Poolla,
S. S. Sastry, "Foundations of Control and Estimation over Lossy
Networks", *Proceedings of the IEEE* 95(1) (2007), 163–193.
DOI 10.1109/JPROC.2006.887306.
Public PDF used: https://users.ece.cmu.edu/~brunos/Publications/Lossy%20Networks.pdf

**What this is:** a v0.2 third-party audit for this repository. The
paper's critical-probability bounds were recomputed from the
printed formulas, its scalar worked example was checked, and the
bounds were applied to the Mo & Sinopoli (2008) system audited
elsewhere in this repository. Code: `audits/schenato2007.py`;
runnable check: `python audits/run_schenato2007.py`; tests:
`tests/test_schenato2007.py`.

## What the paper publishes

For TCP-like protocols, the paper's Theorem 5.3 (statement (b),
with Lemma 5.4) brackets the critical arrival probability `nu_c`
of the LQG problem between

```
p_min = 1 − 1 / max_i |mu_i(A)|²
p_max = 1 − 1 / prod_i |mu_i(A)|²
```

where the `mu_i(A)` are the **unstable** eigenvalues of `A`. The
critical value equals the lower end when the input matrix `B` is
square and invertible (`nu_c = p_min`) and the upper end when `B`
is rank one (`nu_c = p_max`). Theorem 5.5 states the same bracket
for the critical *observation* arrival probability of the optimal
estimator: `p_min <= nu_c <= p_max`.

The paper's scalar example (Section VI, in the discussion of its
Fig. 2) takes `|A| = 1.1`. With a single unstable eigenvalue the
bracket collapses, `p_min = p_max = 1 − 1/|A|²`, and the paper
prints the critical probability as **0.173**, stating it equals
`p_min` as in Theorem 5.5.

## What was recomputed, and what matched

- **The formulas.** `p_min` and `p_max` are implemented exactly as
  printed and checked to 1e-12 on several eigenvalue sets.
- **The scalar example.** The formula gives
  `1 − 1/1.21 = 0.173553719...`. The paper prints 0.173. That is
  the formula value *truncated* to three decimals (ordinary
  rounding would give 0.174); the two agree to 5.6e-4, within the
  printed precision. This audit records the computed value and the
  printed value separately rather than silently identifying them.
- **The Mo & Sinopoli bracket.** For unstable eigenvalues
  `2, −2`: `p_min = 0.75`, `p_max = 1 − 1/16 = 0.9375 = 15/16`.
  The bracket contains — and its rank-one end `p_max` exactly
  equals — the critical value `pc = 15/16` that the Mo & Sinopoli
  audit in this repository (`audits/MO-SINOPOLI-2008-SETUP.md`)
  established with its own harness. The lower end `p_min = 0.75`
  is the Sinopoli et al. (2004) lower bound (the naive scalar
  value). So Schenato et al.'s two ends are precisely the two
  numbers the other audits revolve around: which end is the true
  critical value depends on the structure (invertible vs rank-one
  coupling), which is what the Mo & Sinopoli counterexample is
  about.

## Published only, not reproduced

The paper's Section VII compares zero-input and hold-input
compensation at the actuator for a scalar example
(`A = 1.2`, `B = C = 1`, `W = U = 1`, `R = Q = 0`, control arrival
probability 0.5, observation arrival probability 1, `x_0 = 2`) and
prints the optimal zero-input gain as `Lz = −1.02` (magnitude
1.02). **This audit does not reproduce that number.** `Lz` is an
LQG *control* gain, computed from the control-side Riccati
equation (the paper's Eq. (37)); this repository's harness is
estimation-only, and reproducing a control gain responsibly would
mean building the control-side machinery, which is out of scope.
The value is recorded here as published-only.

## The classification reading

Schenato et al.'s bracket is, in the shape language used in this
repository, a statement about where a one-ray failure set's edge
can sit: for arrival probability below the edge the expected error
is unbounded (the filter fails at every finite tolerance), above
it the error can be bounded. What this paper adds to the earlier
audits is that the edge is not always the scalar formula's value:
it ranges over `[p_min, p_max]` with the system's structure, and
the two ends are attained by the two extreme structures
(invertible vs rank-one). That is the same lesson as the Mo &
Sinopoli counterexample, stated by Schenato et al. as a bracket
rather than as a counterexample.

## Limits of this audit

- **Formulas, not a new simulation.** Unlike the Sinopoli and
  Mo & Sinopoli audits, nothing here is simulated: the audited
  content is two closed-form bounds and one scalar instance. The
  dynamical evidence for the bracket's ends being attained is in
  the other audits (Sinopoli 2004 for the scalar/invertible end,
  Mo & Sinopoli 2008 for the rank-one end), not recomputed here.
- **Control-side results are out of scope**, as stated above for
  `Lz`. The same applies to the paper's UDP-like results, which
  are not audited here.
- Schenato et al. did not use, endorse, or comment on this
  reading; the classification framing is this repository's,
  applied to their published numbers after the fact.
