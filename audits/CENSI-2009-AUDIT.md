# Audit: Censi (2009), two critical values for two error metrics

**Paper:** A. Censi, "Geometric Remarks on Kalman Filtering with
Intermittent Observations", arXiv:0906.1637 (2009).
Public text used: https://ar5iv.labs.arxiv.org/html/0906.1637

**What this is:** a v0.2 third-party audit for this repository.
Censi's Proposition 1 gives *two different* critical arrival
probabilities for the *same* scalar filter, one per error metric.
Both formulas were implemented; the mean-square side was verified
with the deterministic MARE iteration used in the Sinopoli et al.
(2004) audit, and the mean-absolute side with a Monte Carlo
simulation of the actual estimation error. Code:
`audits/censi2009.py`; runnable check:
`python audits/run_censi2009.py`; tests: `tests/test_censi2009.py`.

## What the paper publishes

Proposition 1 (scalar case, `a > 1`, information
`I = C'C/R > 0`, process-noise variance `Q >= 0`): with `gamma_bar`
the mean packet arrival probability,

```
E[e²]  is bounded  iff  gamma_bar > gamma_c  = 1 − 1/a²
E|e|   is bounded  iff  gamma_bar > gamma_c' = 1 − 1/|a|
```

The paper proves this with an iterated-function-system argument
(its "optimist" and "pessimist" filters), and notes that
`E|e| = sqrt(2/pi) * E[sqrt(P)]`, which is why the absolute error
inherits the threshold of `sqrt(P)` rather than of `P` itself.

**Censi prints the formulas only — Proposition 1 contains no
substituted numeric instance.** The instance used in this audit,
`a = 2` with `C = 1`, `Q = R = 1` (so `I = 1 > 0`), is arithmetic
on the printed formulas: `gamma_c = 0.75`, `gamma_c' = 0.50`. It
is labelled as the audit's instance, not as a number from the
paper, everywhere it appears.

## What was recomputed, and what matched

- **The two formulas**, implemented directly; `gamma_c` is computed
  by the Sinopoli audit's `critical_value` (the same formula — it
  is the classical MSE threshold), and `gamma_c' = 1 − 1/|a|` is
  new here. For every `a > 1`, `gamma_c' < gamma_c`: the split
  interval is always nonempty.
- **The MSE side, deterministically.** The MARE operator of the
  Sinopoli audit, generalised to `(a, Q, R) = (2, 1, 1)`, behaves
  exactly as Proposition 1 requires at the three probe points:
  it diverges geometrically at `gamma = 0.6` (cap 1e12 exceeded at
  iteration 57), it has no fixed point at `gamma = 0.75 = gamma_c`
  (the iterate is still creeping upward, at ≈ 8.0e5, after 200,000
  iterations), and it converges at `gamma = 0.8`
  (fixed point `P_mare = 20.247`, residual 1.6e-11).
- **The absolute-error side, by simulation.** The unstable plant
  state grows like `2^k` and cannot be simulated directly over
  long horizons, so the simulation propagates the estimation
  error `e_k` itself (an exact recursion in `e`, `P`, and the
  noises; the state is never formed). At `gamma = 0.6` — strictly
  between the two critical values — with 4,000 trajectories over
  8,000 steps:

  | statistic | seed 20241205 | seed 7 | reading |
  |---|---|---|---|
  | `E|e|`, second-half average | 2.516 | 2.563 | settles — seeds agree within 2% |
  | `E[e²]`, second-half average | 9,234 | 39,120 | does not settle — 4× apart, carried by rare drop runs |
  | control `E[e²]` at `gamma = 0.9` | 1.404 | — | settled, > 50× below either value above |

  That contrast — one moment's sample average stable, the other's
  unstable by orders of magnitude, at the *same* arrival
  probability — is the Monte Carlo signature of Proposition 1's
  split, and it is the only claim the simulation is asked to
  carry. The confirmatory evidence for the MSE edge itself is
  the deterministic MARE pattern above, not the simulation.

## The classification reading

On `(gamma_c', gamma_c] = (0.50, 0.75]` the same filter, at the
same arrival probability, is bounded in one error metric and
unbounded in the other. In the shape language of this repository:
the failure set is a property of the *error functional*, not of
the filter alone. Changing the metric from `E[e²]` to `E|e|`
moves the failure set's edge exactly the way changing the
tolerance `R²` moves the classification edges in Holder's thesis
— the boundary is a function of what error you agree to measure.
Censi's proposition is the cleanest published instance of that
dependence: two thresholds, one filter, an interval of arrival
probabilities where the verdict flips with the metric.

## Limits of this audit

- **The instance is the audit's, not the paper's.** `a = 2`,
  `Q = R = 1` were chosen for legibility; Proposition 1 itself is
  parameter-free and is what is actually verified.
- **Monte Carlo caveats, stated plainly.** The `E[e²]` sample
  averages at `gamma = 0.6` are not estimates of a finite number —
  the moment is infinite there, and the sample values depend on
  the rarest events in the ensemble (that dependence is itself
  the evidence reported). The `E|e|` averages are ensemble/time
  averages over finite ensembles (4,000 trajectories) and finite
  horizons (8,000 steps); they agree across two seeds and with a
  shorter horizon, but they are not a proof of boundedness —
  Censi's proof is the IFS argument in the paper.
- **Scalar only**, like the proposition. Nothing here speaks to
  the vector case.
- Censi did not use, endorse, or comment on this reading; the
  classification framing is this repository's, applied to his
  published proposition after the fact.
