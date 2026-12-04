"""Audit computations for Epstein, Shi, Tiwari & Murray (2008),
"Probabilistic Performance of State Estimation Across a Lossy Network",
Automatica 44:3046-3053 -- Example 14 (scalar case), in section 5 of the
paper (preprint: https://users.cms.caltech.edu/~murray/preprints/estm08-automatica.pdf).

The paper's model is a discrete-time Kalman filter over a lossy network.
For a scalar system the two covariance maps of the paper's Eq. (8)/(9) are

    h(X) = A X A' + Q                                   (packet dropped)
    g(X) = h(X) - A X C' (C X C' + R)^{-1} C X A'       (packet received)

and ``Pbar`` is the fixed point of ``g`` (the DARE solution): the
steady-state error covariance when every packet arrives.

Example 14 parameters (scalar): A = 1.3, C = 1, Q = 0.5, R = 1.
Published values checked here: Pbar = 1.519; at tolerance M = 6.25,
kmin = 2, kmax = 3, and the dividing covariance X* = 1.7174.
(The paper also publishes an observer bound M_obs = 2.19 for S = 1,
p = 0; its defining formula is not reproduced here -- see the audit
note, EPSTEIN-2008-AUDIT.md.)

Everything in this module is elementary closed-form arithmetic for the
scalar case; no part of it uses the OU classifier in ``kfclass`` (that
classifier is for a continuous-time model and does not directly apply
here -- again, see the audit note).
"""

import math
from collections import namedtuple

# --- Example 14 parameters (Epstein et al. 2008, section 5) -----------------
A = 1.3          # scalar system coefficient
C = 1.0          # scalar observation coefficient
Q = 0.5          # process-noise variance
R = 1.0          # measurement-noise variance

A2 = A * A       # 1.69; h(x) = A2 * x + Q

# Published values (paper prints 3-4 decimals).
PUBLISHED = {
    "Pbar": 1.519,
    "M": 6.25,
    "kmin": 2,
    "kmax": 3,
    "X_star": 1.7174,
    "M_obs": 2.19,   # published only; not recomputed in this audit
}

# "Exceeds" is strict (h_k(x) > M).  Values within this relative
# tolerance of M count as equal to M, i.e. as NOT exceeding it.  This
# makes the boundary behaviour at x = X* (where h_2(X*) = M exactly, in
# exact arithmetic) robust to floating-point rounding.
_RTOL = 1e-9


def _exceeds(value, M):
    return value > M + _RTOL * max(1.0, abs(M))


# --- The paper's covariance maps ---------------------------------------------

def h(x):
    """Covariance after one dropped packet: h(x) = A^2 x + Q (Eq. 8)."""
    return A2 * x + Q


def g(x):
    """Covariance after one received packet (Eq. 9), scalar case:

    g(x) = h(x) - A x C (C x C + R)^{-1} C x A = h(x) - A^2 x^2 / (x + R).
    """
    return h(x) - A2 * C * C * x * x / (C * C * x + R)


FixedPoint = namedtuple("FixedPoint", ["value", "residual", "iterations", "start"])


def dare_fixed_point(start=1.0, tol=1e-15, max_iter=100000):
    """Fixed point of g (the scalar DARE solution Pbar), by iteration.

    Iterates x <- g(x) from ``start`` until the step size is at most
    ``tol``; returns a FixedPoint with the value, the residual
    |g(value) - value|, the iteration count, and the starting point.
    (Near the fixed point g'(x) = A^2/(x + R)^2 ~ 0.27, so the
    iteration is a contraction and converges linearly.)
    """
    x = float(start)
    for n in range(1, max_iter + 1):
        y = g(x)
        if abs(y - x) <= tol:
            return FixedPoint(value=y, residual=abs(g(y) - y),
                              iterations=n, start=float(start))
        x = y
    raise ArithmeticError("g iteration did not converge")


# --- Iterated drops ------------------------------------------------------------

def h_iter(x, k):
    """Covariance after k consecutive drops, closed form:

        h_k(x) = A^{2k} x + Q (A^{2k} - 1) / (A^2 - 1).

    Cross-checked against repeated application of h in the tests and
    in ``drops_to_exceed``'s brute-force check.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    ak = A2 ** k
    return ak * x + Q * (ak - 1.0) / (A2 - 1.0)


def h_iter_brute(x, k):
    """h_k(x) by literally applying h k times (the cross-check)."""
    y = float(x)
    for _ in range(k):
        y = h(y)
    return y


def drops_to_exceed_brute(x, M, max_k=100000):
    """Smallest k >= 1 with h_k(x) > M, by direct iteration."""
    y = float(x)
    for k in range(1, max_k + 1):
        y = h(y)
        if _exceeds(y, M):
            return k
    raise ArithmeticError("tolerance not exceeded within max_k drops")


def drops_to_exceed(x, M):
    """Smallest k >= 1 with h_k(x) > M (strict), via the closed form.

    h_k(x) = a^k (x + c) - c with a = A^2 and c = Q/(a - 1), so
    h_k(x) > M  iff  k > log((M + c)/(x + c)) / log(a), and the answer
    is floor(t) + 1 for t that ratio of logs (clamped below at 1: if
    x > M already, one drop certainly exceeds, since h(x) > x).
    A t within 1e-9 of an integer is snapped to that integer, so the
    exact-equality boundary (h_k(x) = M, which does NOT exceed) gives
    k + 1, as it should.  The result is cross-checked against brute
    iteration on every call; a disagreement raises ArithmeticError.
    """
    if M <= 0:
        raise ValueError("tolerance M must be positive")
    c = Q / (A2 - 1.0)
    t = math.log((M + c) / (x + c)) / math.log(A2)
    nearest = round(t)
    if abs(t - nearest) <= 1e-9:
        t = float(nearest)
    k = int(math.floor(t)) + 1
    if k < 1:
        k = 1
    brute = drops_to_exceed_brute(x, M)
    if k != brute:
        raise ArithmeticError(
            f"closed form ({k}) and brute force ({brute}) disagree "
            f"for x={x!r}, M={M!r}")
    return k


# --- kmin / kmax (paper's Eq. (24) and Eq. (28)) -------------------------------

def drop_run_start_range(M, Pbar=None):
    """Range of covariances at the START of a run of consecutive drops.

    A drop run begins immediately after a received packet, when the
    covariance is g(X) for the pre-reception covariance X.  The paper's
    setup keeps X <= M (the tolerance is the invariant bound), and g is
    increasing (g'(x) = A^2/(x + R)^2 > 0 in the scalar case), so a
    drop run starts somewhere in [g(Pbar), g(M)] = [Pbar, g(M)].
    """
    if Pbar is None:
        Pbar = dare_fixed_point().value
    return (Pbar, g(M))


def kmin_kmax(M, Pbar=None):
    """The paper's (kmin, kmax) pair at tolerance M.

    kmax (Eq. 28) is the number of consecutive drops that takes the
    covariance from its smallest possible drop-run start, Pbar, past M:
    ``drops_to_exceed(Pbar, M)``.

    kmin (Eq. 24) is the minimum, over all possible drop runs, of that
    same count.  ``drops_to_exceed(x, M)`` is non-increasing in the
    starting covariance x (a worse start needs no more drops), so the
    minimum is attained at the LARGEST relevant starting covariance.
    That is g(M), not M: a drop run starts just after a reception, so
    its starting covariance is at most g(M) ~ 1.957 at M = 6.25 (see
    ``drop_run_start_range``).  Evaluating the edge at M itself would
    give 1 (h(M) > M trivially) and is not the paper's meaning; the
    task of reproducing kmin = 2 turns on exactly this point.

    Returns (kmin, kmax).
    """
    if Pbar is None:
        Pbar = dare_fixed_point().value
    if M <= Pbar:
        raise ValueError("need M > Pbar for a nontrivial (kmin, kmax) pair")
    kmax = drops_to_exceed(Pbar, M)
    _, start_max = drop_run_start_range(M, Pbar)
    kmin = drops_to_exceed(start_max, M)
    return (kmin, kmax)


def kmax_of_M(M, Pbar=None):
    """kmax as a function of the tolerance M (the tolerance sweep)."""
    if Pbar is None:
        Pbar = dare_fixed_point().value
    return drops_to_exceed(Pbar, M)


def critical_tolerances(Pbar=None, kmax_max=6):
    """The tolerances at which kmax steps: M = h_k(Pbar), k = 1, 2, ...

    For M in [h_k(Pbar), h_{k+1}(Pbar)) the count kmax is k + 1: the
    tolerance has just absorbed k full drops from Pbar, and the
    (k+1)-th drop is the one that exceeds it.  Returns a list of
    (k, h_k(Pbar)) pairs.
    """
    if Pbar is None:
        Pbar = dare_fixed_point().value
    return [(k, h_iter(Pbar, k)) for k in range(1, kmax_max + 1)]


# --- The dividing covariance X* -------------------------------------------------

def x_star(M, k):
    """Starting covariance whose h_k equals M exactly (closed form):

        x*(M, k) = (M - Q (A^{2k} - 1)/(A^2 - 1)) / A^{2k}.

    For the paper's Example 14, x*(6.25, 2) = 1.7174: starting at or
    below X* it takes 3 consecutive drops to exceed M = 6.25 (h_2(X*)
    = M does not exceed it); starting above X* (up to the largest
    drop-run start g(M)) it takes 2.
    """
    ak = A2 ** k
    return (M - Q * (ak - 1.0) / (A2 - 1.0)) / ak


# --- Corollary 18 (i.i.d. case) --------------------------------------------------

def gamma_required(eps, k):
    """Reception probability needed for a steady-state guarantee.

    Corollary 18 of the paper (i.i.d. case): in steady state the
    probability of at least k consecutive drops is (1 - gamma)^k,
    where gamma is the per-step reception probability.  Requiring that
    probability to be at most eps gives gamma >= 1 - eps**(1/k).
    """
    if not (0.0 < eps < 1.0):
        raise ValueError("eps must be in (0, 1)")
    if k < 1:
        raise ValueError("k must be >= 1")
    return 1.0 - eps ** (1.0 / k)
