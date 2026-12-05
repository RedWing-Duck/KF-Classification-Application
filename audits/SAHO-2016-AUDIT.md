# Audit: Saho (2016), alpha-beta filter gain relations and design

**Paper:** K. Saho, "Performance analysis and design of
alpha-beta filters", *International Journal of Signal Processing
and Analysis* 1:001 (2016).
Public PDF used: https://vibgyorpublishers.org/content/ijspa/ijspa-1-001.pdf

**What this is:** a v0.2 third-party audit for this repository.
Saho's paper is a design study of the classical alpha-beta (g-h)
tracker — a fixed-gain filter, not an intermittent-observation
Kalman filter — and this audit checks its printed gain relations,
its printed stability region, its variance index, and its one
printed design value. Code: `audits/saho2016.py`; runnable check:
`python audits/run_saho2016.py`; tests: `tests/test_saho2016.py`.

## What the paper publishes

The filter (its Eqs. (1)–(3)) smooths and predicts a
constant-velocity target from noisy position measurements
(variance `B`). Section 2.1 prints two classical gain relations:

```
Benedict–Bordner:  beta = alpha² / (2 − alpha)
Kalata:            beta = 2(2 − alpha) − 4 sqrt(1 − alpha)
```

and the design region of its Eq. (7),

```
0 < alpha < 1,   0 < beta < 4 − 2 alpha,
```

inside which the poles of the filter's transfer function lie in
the unit circle. The paper further prints the minimum-variance
(MV) relation `alpha = sqrt(beta) − beta/2`, the steady-state
final bias under constant acceleration
`e_fin = a_c T² / beta` (Eq. (4)), the predicted-position error
variance `sigma_p²` (Eq. (5)), and the design objective
`J(alpha, beta) = (sigma_p² + e_fin²) / B` (Eq. (6)), to be
minimised over the design region with normalised acceleration
`a_d = a_c T² / sqrt(B)`. Its simulation section
(`B = 1 m²`, `T = 1 s`, constant-acceleration target
`0.3 m/s²`, 1,000 Monte Carlo runs) prints one design value:

> "beta = 0.417 was calculated with a_d = 0.3"

## What was recomputed, and what matched

- **The gain relations.** Implemented as printed. At
  `alpha = 0.5`: Benedict–Bordner gives `beta = 1/6 = 0.166667`;
  Kalata gives `beta = 3 − 4 sqrt(0.5) = 0.171573`. Along both
  relations, `beta` stays strictly inside the printed stability
  region for every `alpha` in (0, 1) (checked on grids; the
  region's boundary behaviour is checked separately).
- **The variance index — with a grounding caveat, stated
  plainly.** In the PDF text layer available to this audit,
  Eq. (5)'s formula is fragmented and cannot be read off
  character by character. The formula implemented here,

  ```
  sigma_p² / B = (2 alpha² + alpha beta + 2 beta)
                 / (alpha (4 − 2 alpha − beta)),
  ```

  was therefore **derived**, not transcribed: starting from the
  paper's legibly printed filter equations (1)–(3), the
  steady-state covariance of the error system solves a discrete
  Lyapunov equation, and `sigma_p²` is its predicted-position
  component. The closed form agrees with that Lyapunov solution
  to machine precision (relative error below 1e-9) at every point
  tested, and the test suite recomputes the Lyapunov solution
  independently, so the formula is verified against the paper's
  own filter equations rather than asserted from the garbled
  text layer.
- **The design value.** Minimising
  `J(alpha, beta) = sigma_p²/B + a_d²/beta²` over the design
  region at `a_d = 0.3` gives `beta* = 0.4164`, `alpha* = 0.4371`.
  The printed value is 0.417: agreement to 6e-4, i.e. to the
  printed precision. Two independent consistency checks support
  the reconstruction: the minimiser lies exactly on the paper's
  MV curve (`sqrt(0.4164) − 0.4164/2 = 0.4371`), which is the
  property the paper itself asserts of its design curve in its
  Fig. 2 discussion; and no nearby alternative reading of
  Eq. (5) reproduces both printed facts. The design procedure is
  therefore recorded as **reproduced**, not published-only.

## The classification reading

This paper's connection to the rest of the repository is the
stability region, not a threshold. The region
`0 < beta < 4 − 2 alpha` is a *shape* in gain space: the set of
fixed gains for which the tracker's error dynamics are stable at
all. The two printed relations are one-parameter curves drawn
through that shape, and the design procedure picks a point of
the shape by trading the variance index against the
acceleration bias — the fixed-gain analogue of choosing an
operating point relative to a failure boundary. The audit makes
no stronger claim: an alpha-beta tracker has no packet arrivals
and no error-variance tolerance `R²`, so nothing here is a
failure set in the thesis's sense; it is a reference check that
the repository's gain-relation arithmetic matches a published
design study, including its one printed number.

## Limits of this audit

- **Eq. (5) is a verified reconstruction, not a transcription.**
  The derivation route and both confirmations are stated above
  so a reader with a clean copy of the paper can check the
  formula directly; if the printed Eq. (5) differs from the
  reconstruction, the Lyapunov agreement and the reproduced
  design value would both need re-examination.
- **The paper's Monte Carlo tracking results are not
  reproduced** (its Figs. 7–8 compare RMS errors of four filters
  on a manoeuvring target; the audit covers the design
  mathematics, not those simulations).
- Saho did not use, endorse, or comment on this reading; the
  classification framing is this repository's, applied to his
  published formulas after the fact.
