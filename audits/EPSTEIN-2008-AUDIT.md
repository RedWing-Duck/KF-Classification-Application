# Audit: Epstein, Shi, Tiwari & Murray (2008), Example 14

**Paper:** M. Epstein, L. Shi, A. Tiwari, R. M. Murray, "Probabilistic
Performance of State Estimation Across a Lossy Network", *Automatica*
44 (2008), 3046–3053.
Preprint: https://users.cms.caltech.edu/~murray/preprints/estm08-automatica.pdf

**What this is:** the first v0.2 third-party audit for this repository.
The paper's worked scalar example (Example 14) was recomputed from its
published parameters, its published numbers were checked, and the
result was read through the failure-set classification of Holder
(2026), Zenodo concept DOI
[10.5281/zenodo.23439074](https://doi.org/10.5281/zenodo.23439074).
Code: `audits/epstein2008.py`; runnable check:
`python audits/run_epstein2008.py`; tests:
`tests/test_epstein2008.py`.

## What the paper publishes

The paper studies a discrete-time Kalman filter whose measurements
arrive over a lossy network. Two covariance maps drive everything
(their Eq. (8) and Eq. (9)):

- `h(X) = A X A' + Q` — the error covariance after a **dropped** packet;
- `g(X) = h(X) − A X C' (C X C' + R)⁻¹ C X A'` — after a **received**
  packet.

`Pbar` is the fixed point of `g` (the DARE solution): the steady-state
covariance when no packets are lost. For a tolerance `M` on the error
covariance, the paper defines `kmin` (their Eq. (24)) and `kmax`
(their Eq. (28)): the minimum and maximum, over the possible starting
covariances, of the number of *consecutive dropped packets* it takes
for the covariance to exceed `M`.

Example 14 (§5 of the paper) is scalar:

```
A = 1.3,   C = 1,   Q = 0.5,   R = 1
```

and publishes:

- `Pbar = 1.519`;
- with `S = 1`, `p = 0`, an observer bound `M_obs = 2.19`;
- at the chosen tolerance `M = 6.25`: `kmin = 2`, `kmax = 3`, and a
  dividing covariance `X* = 1.7174` — starting covariances in
  `[Pbar, X*)` need 3 consecutive drops to exceed `M`; starting above
  `X*` (within the range a drop run can start from, see below) need 2.

The paper's Corollary 18 gives, in the i.i.d. case, the steady-state
probability of at least `k` consecutive drops as `(1 − γ)^k`, where
`γ` is the per-step reception probability — so requiring that
probability to be at most `ε` needs `γ ≥ 1 − ε^(1/k)`.

## What was recomputed, and what matched

All of the following were recomputed independently in
`audits/epstein2008.py` from the published parameters alone
(`h(x) = 1.69x + 0.5` in this example), with closed forms cross-checked
against brute iteration:

| quantity | published / reference | computed | check |
|---|---|---|---|
| `Pbar` (fixed point of `g`, iterated from `x0 = 1`) | 1.519 | 1.51913473 (residual 0, < 1e-10) | within 5e-4 |
| `g(1.519)` | 1.519 (3 decimals) | 1.51909885 → 1.519 | exact at printed precision |
| `h(Pbar)` at published `Pbar` | 3.067 (reference) | 3.06711 | within 5e-4 |
| `h₂(Pbar)` at published `Pbar` | 5.683 (reference) | 5.6834159 | within 5e-4 |
| `h₃(Pbar)` at published `Pbar` | 10.105 (reference) | 10.10497287 | within 5e-4 |
| `kmin` at `M = 6.25` | 2 | 2 | exact |
| `kmax` at `M = 6.25` | 3 | 3 | exact |
| `X*` (start with `h₂(X*) = 6.25`) | 1.7174 | 1.71737684 | within 5e-4 |

(The `h_k(Pbar)` rows are reference arithmetic from the published
`Pbar = 1.519`, not numbers the paper itself prints; the paper prints
the consequences — `kmin`, `kmax`, `X*` — which the `h_k` values
reproduce: `h₂(1.519) = 5.683 < 6.25 < 10.105 = h₃(1.519)`, so 3 drops
from `Pbar` exceed the tolerance, and 2 do not.)

Two points of care in the recomputation:

- **Boundary at `X*`.** Exceeding is strict: `h₂(X*) = M` exactly does
  not exceed `M`, so starting at `X*` takes 3 drops, and starting at
  `X* + 1e-6` takes 2. The code encodes exactly this, with a 1e-9
  relative equality tolerance so floating-point rounding at the
  boundary cannot flip it.
- **What `kmin` ranges over.** A run of consecutive drops starts just
  after a *received* packet, so its starting covariance is `g(X)` for
  some pre-reception `X ≤ M` — at most `g(M) = 1.9569`, not `M`
  itself. `drops_to_exceed(x, M)` is non-increasing in `x`, so `kmin`
  is that edge function evaluated at `g(M)`: 2. (Evaluating it at `M`
  would give 1 — `h(M) > M` trivially — and is not the paper's
  meaning.)

Corollary 18 values, for `ε = 0.05`: `γ ≥ 0.7764` for `k = 2` and
`γ ≥ 0.6316` for `k = 3`.

## The classification reading

Stated plainly first: **this is an analogue application, not an
instance of the thesis result.** Epstein et al.'s model is a
discrete-time intermittent-observation filter; the Holder
classification is proved for continuous-time scalar OU filters. The
`kfclass` classifier does not apply to this model, and nothing here
claims it does. What carries over is the *shape* language, and in this
example the shapes are simple enough to check by hand:

- **Over drop-count `k`, at fixed starting covariance `X`:** the
  failure set `{k : h_k(X) > M}` is an **upper ray** (the threshold
  class). `h_k(X)` is strictly increasing in `k` (since `A² = 1.69 > 1`
  and `Q > 0`), so once the covariance exceeds `M` it stays above it:
  failure is exactly `k ≥ drops_to_exceed(X, M)`, a single threshold
  crossing in `k`.
- **Epstein's `(kmin, kmax)` pair is the range of that threshold
  edge.** As the starting covariance ranges over the values a drop run
  can actually start from, `[Pbar, g(M)]`, the threshold
  `drops_to_exceed(X, M)` takes its maximum `kmax = 3` at `X = Pbar`
  and its minimum `kmin = 2` at `X = g(M)`. `X*` is the edge's
  dividing point inside that range: below it the threshold is 3,
  above it 2. In classification terms, the paper's example is a
  one-parameter family of threshold (upper-ray) failure sets whose
  single edge is located by `X*`, and `(kmin, kmax)` are the edge's
  extreme positions.
- **Sweeping the tolerance `M` steps `kmax` through critical
  tolerances.** `kmax(M) = drops_to_exceed(Pbar, M)` is a step
  function of `M`, stepping at `M = h_k(Pbar)`:

  | `k` | critical tolerance `h_k(Pbar)` |
  |---|---|
  | 1 | 3.067338 |
  | 2 | 5.683801 |
  | 3 | 10.105623 |
  | 4 | 17.578503 |

  Just above `h_k(Pbar)` the tolerance absorbs `k` full drops from
  `Pbar` and `kmax = k + 1`; just below it, `kmax = k`. The paper's
  `M = 6.25` sits in the band `[h₂(Pbar), h₃(Pbar))`, which is exactly
  why its `kmax` is 3. This is the discrete analogue of the
  classification's finite signature: the whole `kmax(M)` curve is
  determined by the list of critical values `h_k(Pbar)`.

No window, two-ray, or mixed shapes arise in this example, and none
are claimed: with one increasing map `h` and a threshold in `k`, the
threshold class is the only shape available. The richer shapes of the
classification need a swept parameter along which the error curve is
non-monotone, which this example does not have.

## Limits of this audit

- **`M_obs = 2.19` was not reproduced.** It is recorded above as
  published-only; its defining formula in the paper was not cleanly
  extractable for an independent recomputation, and no value is
  claimed for it here beyond what the paper prints.
- **The OU classifier does not directly apply.** This model is
  discrete-time with packet drops; the thesis classification concerns
  a continuous OU signal, a fixed gain family, and a swept continuous
  parameter. The reading above is an analogy at the level of
  failure-set shapes, checked by direct arithmetic in this scalar
  case — not an application of the thesis theorems.
- **Scalar only, one example.** Example 14 is the paper's scalar
  illustration. Nothing here says anything about the paper's
  matrix cases or about lossy-network estimation in general.
- Epstein et al. did not use, endorse, or comment on this reading;
  the classification framing is this repository's, applied to their
  published numbers after the fact.
