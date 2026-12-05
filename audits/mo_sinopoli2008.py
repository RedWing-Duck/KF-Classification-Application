"""Decision harness for Mo & Sinopoli (2008), "A Characterization of
the Critical Value for Kalman Filtering with Intermittent
Observations", IEEE CDC 2008, paper WeB06.3 -- the Section V example.

Public PDF used for this audit:
https://folk.ntnu.no/skoge/prost/proceedings/cdc-2008/data/papers/1139.pdf

THE CLAIM UNDER TEST (their Section V).  For

    A = diag(2, -2),   C = [[1, 1], [1, 1]]   (rank one),

the critical arrival probability is pc = 15/16 = 0.9375, NOT the
value 1 - 1/|lambda_max|^2 = 3/4 given by the Sinopoli et al. (2004)
lower-bound formula.  By their Theorem 2 the critical value depends
only on (A, C), not on Q, R, Sigma_0 (as long as all three are
positive definite); this harness uses Q = R = Sigma_0 = I and says so
wherever it matters.

WHY THE NAIVE FORMULA CAN FAIL HERE.  The two eigenvalues of A have
equal magnitude (2 and -2) and C is rank one: a single arrival
measures only the sum x1 + x2.  The difference x1 - x2 is never
measured directly; under A the sum and difference swap roles at each
step (s -> 2d, d -> 2s), so information about a given mode
combination arrives only through measurements at one parity of
steps, while the mode keeps amplifying between them.  The paper's
Section V argument reduces boundedness to the expectation of a
quantity whose growth is governed by 16 = |lambda_1 * lambda_2|^2
per pair of steps, giving the condition (1 - p) * 16 < 1, i.e.
p > 15/16.

THE CONTROL.  The identical system with C = I (invertible).  There
the Sinopoli et al. (2004) bounds coincide and the critical value IS
the naive formula's 3/4.  The control is what makes this harness a
test rather than an illustration: if the paper's Section V claim
were wrong, the counterexample system would behave like the control
(bounded above p = 3/4); if the claim is right, the counterexample
diverges at arrival rates (0.80, 0.85, 0.90) where the control is
already bounded, and both are bounded at 0.96 and 0.99.

THE HARNESS has two independent lines of evidence:

1. A Monte Carlo probe of the true random covariance recursion
   (vectorised over trajectories; the covariance evolves
   deterministically given the Bernoulli arrivals, so no state
   simulation is needed).  For each arrival rate p it reports the
   sample mean of trace(P) at several horizons, a late-window mean
   trace, and the fraction of trajectories above a large cap.  For
   divergent cases the sample mean saturates (it is carried by the
   longest drop runs present in the ensemble), so the probe's
   discriminating statistics are the late-window mean and the
   counterexample/control contrast, not the raw mean's growth.

2. The matrix MARE iteration P <- (1 - p) h(P) + p g(P), the
   deterministic operator of Sinopoli et al. (2004) Eq. (17).  A
   finite MARE fixed point would bound lim E[P] (their Theorem 4),
   so the MARE cannot converge at or below the true critical value;
   its convergence/divergence pattern is a noise-free second line
   of evidence.  (It can in principle diverge above the critical
   value in the gap between the paper's bounds; in this example it
   does not -- see the setup note.)

The covariance recursion (a priori form, the paper's Eq. (2)) is

    h(X) = A X A' + Q                                    (drop)
    g(X) = h(X) - A X C' (C X C' + R)^{-1} C X A'        (arrival)
    P <- gamma * g(P) + (1 - gamma) * h(P),  gamma ~ Bernoulli(p).

Nothing here uses the OU classifier in ``kfclass``; this is a
matrix, discrete-time intermittent-observation system.  See the
setup note, MO-SINOPOLI-2008-SETUP.md, for the first-run results
and the verdict.
"""

from collections import namedtuple

import numpy as np

# --- Section V example (Mo & Sinopoli 2008) -----------------------------------
A = np.diag([2.0, -2.0])
C_COUNTEREXAMPLE = np.array([[1.0, 1.0], [1.0, 1.0]])   # rank one
C_CONTROL = np.eye(2)                                   # invertible
Q = np.eye(2)
R = np.eye(2)
SIGMA0 = np.eye(2)

PUBLISHED = {
    "pc_counterexample": 15.0 / 16.0,   # 0.9375, Section V
    "pc_naive": 0.75,                   # 1 - 1/|lambda_max|^2 = 1 - 1/4
    "pc_control": 0.75,                 # C invertible: bounds coincide
}

PROBE_GRID = (0.70, 0.75, 0.80, 0.85, 0.90, 0.9375, 0.96, 0.99)
PROBE_SEED = 7
PROBE_NTRAJ = 2000
PROBE_T = 1200
TRACE_CAP = 1e6


# --- The covariance maps --------------------------------------------------------

def h_mat(X):
    """Covariance after one dropped packet: h(X) = A X A' + Q."""
    return A @ X @ A.T + Q


def g_mat(X, C):
    """Covariance after one received packet (a priori one-step map):

    g(X) = h(X) - A X C' (C X C' + R)^{-1} C X A'.
    """
    S = C @ X @ C.T + R
    K = A @ X @ C.T
    return h_mat(X) - K @ np.linalg.solve(S, K.T)


def mare_step_mat(X, C, p):
    """One iteration of the matrix MARE operator (1 - p) h + p g."""
    return (1.0 - p) * h_mat(X) + p * g_mat(X, C)


# --- Matrix MARE fixed point ------------------------------------------------------

MareMatResult = namedtuple(
    "MareMatResult",
    ["value", "trace", "converged", "exceeded_cap", "iterations", "cap"])


def mare_fixed_point_mat(C, p, start=None, tol=1e-11, max_iter=20000,
                         cap=1e13):
    """Fixed point of the matrix MARE operator at arrival rate ``p``.

    Iterates X <- (1 - p) h(X) + p g(X) from ``start`` (default
    Sigma_0 = I).  Returns a MareMatResult: ``converged`` with the
    fixed point if the largest entry-wise step falls to ``tol``
    (relative); ``exceeded_cap`` if trace(X) passes ``cap`` first
    (geometric divergence); both False if ``max_iter`` is reached
    with the iterate still creeping upward -- the behaviour at an
    exact critical value.
    """
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    X = np.array(SIGMA0, dtype=float) if start is None \
        else np.array(start, dtype=float)
    for n in range(1, max_iter + 1):
        Y = mare_step_mat(X, C, p)
        tr = float(np.trace(Y))
        if not np.isfinite(tr) or tr > cap:
            return MareMatResult(value=Y, trace=tr, converged=False,
                                 exceeded_cap=True, iterations=n, cap=cap)
        if np.max(np.abs(Y - X)) <= tol * max(1.0, np.max(np.abs(Y))):
            return MareMatResult(value=Y, trace=tr, converged=True,
                                 exceeded_cap=False, iterations=n, cap=cap)
        X = Y
    return MareMatResult(value=X, trace=float(np.trace(X)),
                         converged=False, exceeded_cap=False,
                         iterations=max_iter, cap=cap)


# --- Monte Carlo probe -------------------------------------------------------------

def mc_probe(C, p, T=PROBE_T, ntraj=PROBE_NTRAJ, seed=PROBE_SEED,
             checkpoints=(100, 300, 600, 1200), cap=TRACE_CAP):
    """Monte Carlo probe of the random covariance recursion.

    Simulates ``ntraj`` independent 2x2 covariance trajectories
    (vectorised) starting at P_0 = Sigma_0 = I, with i.i.d.
    Bernoulli(p) arrivals.  Returns a dict with the sample mean of
    trace(P) at each checkpoint, the fraction of trajectories with
    trace above ``cap`` at the final checkpoint, and the late-window
    mean trace (mean over trajectories and over the last quarter of
    the horizon) -- the statistic that separates "settled" from
    "still carried by rare long drop runs".
    """
    if not (0.0 < p < 1.0):
        raise ValueError("p must be in (0, 1)")
    C = np.asarray(C, dtype=float)
    rng = np.random.default_rng(seed)
    P = np.broadcast_to(SIGMA0, (ntraj, 2, 2)).copy()
    cps = sorted(set(int(c) for c in checkpoints if 0 < c <= T))
    out = {"p": p, "T": T, "ntraj": ntraj, "seed": seed,
           "checkpoints": {}, "frac_above_cap_final": None}
    late_sum = 0.0
    late_n = 0
    for t in range(1, T + 1):
        # h(P) for A = diag(2, -2), Q = I, applied to the whole batch.
        H = np.empty_like(P)
        H[:, 0, 0] = 4.0 * P[:, 0, 0] + 1.0
        H[:, 0, 1] = -4.0 * P[:, 0, 1]
        H[:, 1, 0] = -4.0 * P[:, 1, 0]
        H[:, 1, 1] = 4.0 * P[:, 1, 1] + 1.0
        arrived = rng.random(ntraj) < p
        if arrived.any():
            Pg = P[arrived]
            S = np.einsum("ij,njk,lk->nil", C, Pg, C) + R
            K = np.einsum("ij,njk,lk->nil", A, Pg, C)
            solved = np.linalg.solve(S, np.einsum("nji->nij", K))
            corr = np.einsum("nij,njk->nik", K, solved)
            P[arrived] = H[arrived] - corr
        P[~arrived] = H[~arrived]
        # Keep the batch exactly symmetric (round-off guard).
        P = 0.5 * (P + np.einsum("nji->nij", P))
        tr = P[:, 0, 0] + P[:, 1, 1]
        if t > 3 * T // 4:
            late_sum += float(tr.mean())
            late_n += 1
        if t in cps:
            out["checkpoints"][t] = float(tr.mean())
            if t == cps[-1]:
                out["frac_above_cap_final"] = float(np.mean(tr > cap))
    out["late_window_mean_trace"] = late_sum / late_n
    return out
