"""Audit computations for Sinopoli, Schenato, Franceschetti, Poolla,
Jordan & Sastry (2004), "Kalman Filtering with Intermittent
Observations", IEEE Transactions on Automatic Control 49(9):1453-1464
-- the scalar case of their Section IV, with the critical value of
their Theorem 3.

Public draft used for this audit:
https://www.paradise.caltech.edu/~massimo/homepage/papers/TACKalman.pdf

The paper's model is a discrete-time Kalman filter whose observations
arrive as an i.i.d. Bernoulli process with arrival probability
``lam_arr``.  (This ``lambda`` is an arrival probability in (0, 1);
it is NOT the OU mean-reversion rate ``lam`` of the ``kfclass``
package, and the two are kept notationally distinct throughout this
repository.)  With ``P`` the a priori error covariance, the one-step
covariance recursion (the paper's Eq. (16)) is

    P <- h(P)                                  (packet dropped)
    P <- g(P) = h(P) - A^2 P^2 C^2 / (C^2 P + R)   (packet received)

with ``h(P) = A^2 P + Q`` in the scalar case.

The paper's modified algebraic Riccati equation (MARE, their
Eq. (17)) is the deterministic operator

    g_lam(X) = A X A' + Q - lam * A X C' (C X C' + R)^{-1} C X A'
             = (1 - lam) h(X) + lam g(X),

which is concave in X (their Lemma 1).  By Jensen's inequality,
E[P_{t+1}] = E[g_lam(P_t)] <= g_lam(E[P_t]), and their Theorem 4
bounds the limiting mean covariance above by the MARE fixed point:
lim E[P_t] <= Vbar where Vbar = g_lam(Vbar) (when the fixed point
exists).  So the MARE fixed point ``P_mare(lam)`` computed here is,
in the paper's own framing, a deterministic UPPER BOUND on the
limiting expected error covariance -- not the expected covariance
itself.  Its existence also certifies boundedness: if a finite
fixed point exists, E[P_t] is bounded above by it.

Theorem 2 of the paper: there is a critical arrival probability
``lam_c`` such that E[P_t] is bounded for ``lam_arr > lam_c`` and
diverges (for some initial condition) for ``lam_arr <= lam_c``.
Theorem 3 gives the lower bound ``lam_c >= 1 - 1/alpha^2`` with
``alpha = max_i |eigenvalue_i(A)|``; Section IV shows the bounds
coincide when C is invertible, which includes the scalar case.

Section IV example (scalar): A = -1.25, C = 1, Q = 1, R = 2.5,
published critical value lam_c = 0.36 = 1 - 1/1.25^2.

Everything here is scalar arithmetic plus a vectorised Monte Carlo
of the random covariance recursion (the covariance evolves
deterministically given the arrival sequence, so no state simulation
is needed).  Nothing here uses the OU classifier in ``kfclass``;
see the audit note, SINOPOLI-2004-AUDIT.md, for the (analogue)
classification reading.
"""

from collections import namedtuple

import numpy as np

# --- Section IV example parameters (Sinopoli et al. 2004) -------------------
A = -1.25        # scalar system coefficient
C = 1.0          # scalar observation coefficient
Q = 1.0          # process-noise variance
R = 2.5          # measurement-noise variance

A2 = A * A       # 1.5625; h(x) = A2 * x + Q

# Published values.
PUBLISHED = {
    "A": -1.25,
    "C": 1.0,
    "Q": 1.0,
    "R": 2.5,
    "lam_c": 0.36,   # Section IV: "For this system we have lam_c = 0.36"
}

# Monte Carlo defaults (fixed across the audit and the tests).
MC_SEED = 20241204
MC_NTRAJ = 20000
MC_T = 500


# --- The paper's covariance maps ---------------------------------------------

def h(x):
    """Covariance after one dropped packet: h(x) = A^2 x + Q."""
    return A2 * x + Q


def g(x):
    """Covariance after one received packet (scalar, one-step map):

    g(x) = h(x) - A^2 x^2 C^2 / (C^2 x + R) = h(x) - A2 x^2 / (x + R)
    for C = 1.
    """
    return h(x) - A2 * C * C * x * x / (C * C * x + R)


def mare_step(x, lam_arr):
    """One iteration of the MARE operator g_lam (paper's Eq. (17)):

    g_lam(x) = (1 - lam_arr) h(x) + lam_arr g(x).
    """
    return (1.0 - lam_arr) * h(x) + lam_arr * g(x)


# --- Critical value (Theorem 3 lower bound; exact in the scalar case) --------

def critical_value(a=A):
    """The critical arrival probability 1 - 1/|a|^2 for |a| > 1.

    This is the Theorem 3 lower bound ``1 - 1/alpha^2``; by Section IV
    of the paper it equals the true critical value whenever C is
    invertible, in particular in the scalar case.  For the Section IV
    example, 1 - 1/1.25^2 = 0.36 exactly.
    """
    if abs(a) <= 1.0:
        raise ValueError("critical value formula needs |a| > 1")
    return 1.0 - 1.0 / (a * a)


# --- MARE fixed point ----------------------------------------------------------

MareResult = namedtuple(
    "MareResult",
    ["value", "converged", "exceeded_cap", "iterations", "start", "cap",
     "residual"])


def mare_fixed_point(lam_arr, start=0.0, tol=1e-12, max_iter=200000,
                     cap=1e12):
    """Fixed point of the MARE operator at arrival rate ``lam_arr``.

    Iterates x <- g_lam(x) from ``start`` (default 0; g_lam is monotone
    and concave, so from below the iterates increase to the fixed
    point when one exists).  Returns a MareResult:

    - ``converged`` True, with ``value`` the fixed point and
      ``residual`` |g_lam(value) - value|, if the step size falls to
      ``tol`` (relative) within ``max_iter`` iterations;
    - ``exceeded_cap`` True if the iterate passes ``cap`` first
      (geometric divergence, the behaviour below the critical value);
    - both False if ``max_iter`` is reached with the iterate still
      growing slowly -- the behaviour AT the critical value, where
      growth is sub-geometric and no fixed point exists (a fixed
      point would bound E[P_t], contradicting Theorem 2).
    """
    if not (0.0 < lam_arr < 1.0):
        raise ValueError("lam_arr must be in (0, 1)")
    x = float(start)
    for n in range(1, max_iter + 1):
        y = mare_step(x, lam_arr)
        if y > cap:
            return MareResult(value=y, converged=False, exceeded_cap=True,
                              iterations=n, start=float(start), cap=cap,
                              residual=None)
        if abs(y - x) <= tol * max(1.0, abs(y)):
            return MareResult(value=y, converged=True, exceeded_cap=False,
                              iterations=n, start=float(start), cap=cap,
                              residual=abs(mare_step(y, lam_arr) - y))
        x = y
    return MareResult(value=x, converged=False, exceeded_cap=False,
                      iterations=max_iter, start=float(start), cap=cap,
                      residual=None)


# --- Classification edge on the MARE curve -------------------------------------

def edge_lambda(R2):
    """Arrival rate at which the MARE fixed point equals ``R2``.

    At a MARE fixed point P, lam satisfies P = h(P) - lam * corr(P)
    with corr(P) = A^2 P^2 / (P + R), so

        lam*(R2) = (h(R2) - R2) / corr(R2)
                 = ((A^2 - 1) R2 + Q) (R2 + R) / (A^2 R2^2).

    This is the edge of the failure set {lam : P_mare(lam) > R2} read
    off the MARE surrogate curve: P_mare is decreasing in lam, so the
    failure set is the lower ray lam < lam*(R2).  As R2 -> infinity,
    lam*(R2) -> (A^2 - 1)/A^2 = 1 - 1/A^2 = lam_c: the published
    critical value is the infinite-tolerance limit of the edge.
    """
    if R2 <= 0:
        raise ValueError("R2 must be positive")
    return ((A2 - 1.0) * R2 + Q) * (R2 + R) / (A2 * R2 * R2)


# --- Monte Carlo of the true random recursion ----------------------------------

def mc_run(lam_arr, T=MC_T, ntraj=MC_NTRAJ, seed=MC_SEED, x0=1.0,
           checkpoints=(125, 250, 500), cap=1e4):
    """Monte Carlo of the random covariance recursion at ``lam_arr``.

    Simulates ``ntraj`` independent scalar covariance trajectories
    (vectorised; each step applies g or h per trajectory according to
    a Bernoulli(lam_arr) arrival).  All trajectories start at
    P_0 = x0 (the paper's example uses Sigma_0 > 0 arbitrary; the
    critical value does not depend on it).

    Returns a dict with, at each requested checkpoint time, the
    sample mean of P, the sample maximum, and the fraction of
    trajectories above ``cap``; plus the late-window mean (mean over
    trajectories and over the last quarter of the horizon).

    What this can and cannot show: above the critical value the
    sample mean settles near (below) the MARE bound.  At and below
    the critical value the true mean is infinite and the sample mean
    is dominated by rare long drop runs: it fluctuates strongly
    between checkpoints and seeds and grows with the number of
    trajectories and the horizon.  Those fluctuations are reported,
    not smoothed over.
    """
    if not (0.0 < lam_arr < 1.0):
        raise ValueError("lam_arr must be in (0, 1)")
    rng = np.random.default_rng(seed)
    P = np.full(ntraj, float(x0))
    cps = sorted(set(int(c) for c in checkpoints if 0 < c <= T))
    out = {"lam_arr": lam_arr, "T": T, "ntraj": ntraj, "seed": seed,
           "checkpoints": {}}
    late_sum = 0.0
    late_n = 0
    for t in range(1, T + 1):
        arrived = rng.random(ntraj) < lam_arr
        P = np.where(arrived, g(P), h(P))
        if t > 3 * T // 4:
            late_sum += float(P.mean())
            late_n += 1
        if t in cps:
            out["checkpoints"][t] = {
                "mean": float(P.mean()),
                "max": float(P.max()),
                "frac_above_cap": float(np.mean(P > cap)),
            }
    out["late_window_mean"] = late_sum / late_n
    return out
