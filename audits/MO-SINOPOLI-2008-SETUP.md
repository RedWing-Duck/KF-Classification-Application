# Setup + first run: Mo & Sinopoli (2008), Section V counterexample

**Paper:** Y. Mo, B. Sinopoli, "A Characterization of the Critical
Value for Kalman Filtering with Intermittent Observations",
*Proc. 47th IEEE Conference on Decision and Control* (Cancun,
2008), paper WeB06.3, pp. 2692–2697.
Public PDF used: https://folk.ntnu.no/skoge/prost/proceedings/cdc-2008/data/papers/1139.pdf

**What this is:** a decision harness, built to *establish or
counter* a published claim — not an audit of the recomputation kind
used for Epstein (2008) and Sinopoli (2004) in this repository. The
claim is a single number with a published proof; the harness asks
whether two independent computational lines of evidence, run on the
paper's own example, reproduce the contrast the claim predicts.
Code: `audits/mo_sinopoli2008.py`; runnable harness:
`python audits/run_mo_sinopoli2008.py` (about a minute); tests:
`tests/test_mo_sinopoli2008.py`.

## The claim

For the system

```
A = diag(2, −2),    C = [[1, 1], [1, 1]]    (rank one),
```

Section V of the paper proves the critical arrival probability is

```
pc = 15/16 = 0.9375,
```

and **not** `1 − 1/|λmax|² = 1 − 1/4 = 3/4`, the value given by
the Sinopoli et al. (2004) lower-bound formula. By the paper's
Theorem 2, the critical value depends only on `(A, C)`, not on
`Q`, `R`, `Σ₀` (provided all three are positive definite); the
harness uses `Q = R = Σ₀ = I` throughout and says so wherever it
matters.

## Why the naive formula might fail

The two eigenvalues of `A` have *equal* magnitude (2 and −2), and
`C` has rank one: an arrival measures only the sum `s = x1 + x2`.
The difference `d = x1 − x2` is never measured directly. Under the
dynamics the two combinations swap roles each step
(`s → 2d`, `d → 2s`), so information about a given combination
arrives only through measurements at one parity of steps, while
between informative steps the combination keeps amplifying. The
paper's Section V argument reduces boundedness of `E[P_k]` to a
quantity whose growth is governed by `16 = |λ1 λ2|²` per pair of
steps, giving the condition `(1 − p) · 16 < 1`, i.e. `p > 15/16`.
The single-eigenvalue formula sees only `|λmax|² = 4` and answers
3/4; the example is built so that the *pair* of equal-magnitude
eigenvalues, seen through a rank-one `C`, is what actually sets
the threshold.

## Harness design

**The system under test** is the covariance recursion (a priori
form, the paper's Eq. (2)):

```
h(X) = A X A' + Q,    g(X) = h(X) − A X C' (C X C' + R)⁻¹ C X A',
P ← γ g(P) + (1 − γ) h(P),    γ ~ Bernoulli(p).
```

**The control** is the identical system with `C = I` (invertible).
There the Sinopoli et al. (2004) bounds coincide and the critical
value *is* 3/4. The control is what makes this a test: if the
Section V claim were wrong, the counterexample system would behave
like the control and be bounded for `p > 3/4`; if it is right, the
counterexample diverges at `p = 0.80, 0.85, 0.90` — rates the naive
formula calls safe — while the control is bounded there, and both
systems are bounded at `p = 0.96, 0.99`.

**Line 1 — Monte Carlo probe.** 2000 independent covariance
trajectories per (system, p), vectorised, `T = 1200`, seed 7,
`P₀ = I`. Reported: sample mean of `trace(P)` at
`t = 100, 300, 600, 1200`; the late-window mean trace (averaged
over the last quarter of the horizon); the fraction of trajectories
with `trace > 1e6` at `T`. Known limitation, designed around: for a
divergent case the sample mean *saturates* — it is carried by the
longest drop runs present in a finite ensemble, so it does not grow
without bound as `T` increases. The probe's discriminating
statistics are therefore the late-window mean and the
counterexample/control contrast, not raw mean growth.

**Line 2 — matrix MARE.** The deterministic operator of Sinopoli
et al. (2004), Eq. (17), `P ← (1 − p) h(P) + p g(P)`, iterated from
`Σ₀ = I` (budget 20000 iterations, divergence cap `trace = 1e13`).
A finite MARE fixed point would bound `lim E[P]` (Theorem 4 of
Sinopoli et al. 2004), so the MARE *cannot* converge at or below
the true critical value: its convergence/divergence pattern is a
noise-free second line of evidence. (It could in principle diverge
somewhere above the true critical value, in the gap between the
2004 paper's bounds; in this example it does not — its pattern
matches the published critical values for both systems exactly.)

## First-run results

### MARE (deterministic)

| `p` | counterexample `C = [[1,1],[1,1]]` | control `C = I` |
|---|---|---|
| 0.70 | diverged (iteration 37) | diverged (iteration 145) |
| 0.75 | diverged (iteration 41) | **no convergence in 20000 iters** (trace still creeping at 159983) |
| 0.80 | diverged (iteration 49) | converged, trace 40.49390 |
| 0.85 | diverged (iteration 64) | converged, trace 20.48809 |
| 0.90 | diverged (iteration 115) | converged, trace 13.81587 |
| 0.9375 | **no convergence in 20000 iters** (trace still creeping at 109375) | converged, trace 11.14520 |
| 0.96 | converged, trace 30.30948 | converged, trace 10.00000 |
| 0.99 | converged, trace 12.94702 | converged, trace 8.80647 |

The pattern is the published claim, twice over: each system fails
to converge *exactly at* its published critical value (creeping,
sub-geometric growth — no fixed point, as there must not be), the
counterexample diverges through the whole band `(3/4, 15/16)` where
the naive formula declares it safe, and the control converges
through that same band.

### Monte Carlo probe (seed 7, 2000 trajectories, T = 1200)

Mean `trace(P)` at the final checkpoint `t = 1200`, and the
late-window mean trace:

| `p` | cex: mean at T | cex: late-window | control: mean at T | control: late-window | late ratio cex/control |
|---|---|---|---|---|---|
| 0.70 | 1.3832e6 | 4.44345e8 | 63.6 | 252.2 | — (both divergent) |
| 0.75 | 1.2813e6 | 3.19421e6 | 31.9 | 97.3 | — (control at its pc) |
| 0.80 | 21037 | 48338.9 | 22.6 | 32.0 | ≈ 1500 |
| 0.85 | 873.5 | 8969.9 | 17.3 | 19.2 | ≈ 466 |
| 0.90 | 426.4 | 957.8 | 13.6 | 13.2 | ≈ 72 |
| 0.9375 | 36.1 | 50.4 | 11.1 | 10.9 | ≈ 4.6 (cex at its pc) |
| 0.96 | 24.8 | 25.6 | 9.74 | 9.82 | ≈ 2.6 (both settled) |
| 0.99 | 12.2 | 12.8 | 8.80 | 8.77 | ≈ 1.5 (both settled) |

Reading the probe honestly: at `p = 0.85` and `0.90` the control
has *settled* (late-window mean ≈ its checkpoint means, ≈ 13–19,
below its MARE bound), while the counterexample has not — its
late-window mean is 10–20× its own checkpoint means and hundreds
of times the control's, carried by a small fraction of
trajectories on long drop runs (at lower `p` the fraction above
`trace = 1e6` reaches 0.004). At `p = 0.9375` the counterexample's
probe numbers are only mildly elevated (ratio ≈ 4.6): at an exact
critical value the divergence is too slow for a finite ensemble to
separate cleanly, and the probe on its own would call that row
undecided. At `p = 0.96` and `0.99` both systems settle, with
late-window means below their MARE bounds (25.6 ≤ 30.3 and
12.8 ≤ 12.9 for the counterexample), as Theorem 4 requires.

## Verdict

**Established** — within this harness's resolution. The statistic
that carries the conclusion is the **MARE convergence pattern**
(deterministic, no sampling noise): the counterexample has no
MARE fixed point at `p = 0.80, 0.85, 0.90`, where the naive
formula `1 − 1/|λmax|² = 3/4` says `E[P]` is bounded and where
the `C = I` control does converge; both systems converge at
`0.96` and `0.99`; and neither system converges at its own
published critical value (0.9375 and 0.75 respectively), where
both iterations creep instead — the signature of a critical point,
not of a budget that was merely too small (the neighbouring grid
points converge in at most a few hundred iterations). The Monte
Carlo probe corroborates: late-window mean trace ratios of
≈ 466 (at 0.85) and ≈ 72 (at 0.90) in the predicted direction,
with both systems settled and mutually consistent at 0.96/0.99.

What would change the verdict: a MARE fixed point for the
counterexample at any `p` in `(3/4, 15/16)` (it would bound
`E[P]` there and counter the claim), or a control divergence in
that band (it would break the harness's own control). Neither
occurred. What the harness does *not* do: locate `pc` more
finely than the grid (the band is confirmed, the exact 15/16
rests on the paper's proof and on the at-critical creeping
behaviour at the single grid point 0.9375), and it does not
re-derive the paper's Theorem 3/6 machinery.

## Limits

- **One example, by design.** This tests the paper's Section V
  example, the one place the paper itself says the lower bound
  fails. It says nothing about how often the naive formula fails
  in general.
- **`Q = R = Σ₀ = I` is a choice the paper licenses** (its
  Theorem 2: the critical value is independent of them), not an
  additional assumption of this harness; the MARE bound *values*
  (traces in the tables) do depend on that choice, the
  convergence pattern does not.
- **Monte Carlo cannot prove divergence.** Sample means saturate
  for divergent recursions; the probe is corroboration. The
  decisive line is the deterministic MARE pattern, which is
  itself a *bound* argument: no fixed point where a fixed point
  would have bounded the mean.
- **No classification reading is forced onto this example.** It
  is a 2×2 matrix system with a rank-one observation, outside the
  scalar setting of both the `kfclass` classifier and the other
  audits. Its role in this repository is the opposite of the
  other audits: it marks a place where the scalar intuition —
  one eigenvalue, one threshold formula — provably stops working.
- Mo & Sinopoli did not use, endorse, or comment on this harness;
  the framing is this repository's, applied to their published
  example after the fact.
