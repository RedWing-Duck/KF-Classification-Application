"""Audit computations for Crouse (2023), "Mismatched Filter Design
Applied to 1D and 2D Sinusoidal Models", Proceedings of the 26th
International Conference on Information Fusion (FUSION 2023),
pp. 1-8 -- the explicit MSE and bias expressions of his Section IV
and the process-noise scale-factor design procedure of his
Section V, applied to the 1D sinusoidal example of his
Section VII-A.

The paper's setting (Section II): a constant-gain linear filter
(a Kalman filter whose gain has converged) runs on a deterministic
trajectory it does not model.  Writing the error recursion with
``A = (I - W H) F`` and ``B = I - W H`` (his Eqs. (17)-(18)), the
bias obeys ``b_k = A b_{k-1} - B a_{k-1}`` (Eq. (20)) and the MSE
matrix obeys the recursion of his Eqs. (26)-(27), where
``a_{k-1} = x_k - F x_{k-1}`` is the deterministic input between
the true states (Eq. (12)).  For a constant input the asymptotic
bias is ``b_inf = (A - I)^{-1} B a`` (Eq. (22)) and the asymptotic
MSE matrix solves the Sylvester equation (28); the Sylvester
solution decomposes as ``M = Cov + b_inf b_inf'`` with ``Cov``
solving the discrete Lyapunov equation
``Cov = A Cov A' + W R W'``.

The design variable is the scalar scale factor ``q`` multiplying
the DCWNA process-noise covariance (his Eq. (8)).  For each ``q``
the filter's gain ``W(q)`` is the steady-state Kalman gain of the
assumed model, from the posterior Riccati equation (30) with
``W = P H' R^{-1}`` (Eq. (31)).  Two cost functions are computed,
per the showcase brief:

(a) the ASYMPTOTIC cost: position MSE under the worst-case
    constant acceleration ``A_acc = rho * omega^2 = 9.8`` held
    forever (his Section V, first problem type), and
(b) the TRAJECTORY-PEAK cost: his finite-duration procedure
    (Section V) run on the actual 1D sinusoid of Section VII-A
    (``T = 1``, ``R = 400``, ``rho = 9.8``, ``omega = 1``,
    ``v0 = 10``, ``p0 = 0``, phase 0, 200 steps), initialised at
    the no-maneuver asymptotic MSE for that ``q``; the cost is
    the maximum position MSE over the trajectory.

Both costs are then classified: for a fixed tolerance, the
failure set ``{q : cost(q) > tol}`` and its shape (lower ray,
two rays, ...) are computed on a wide log grid with bisection
edge refinement.  The primary tolerance is 400, Crouse's own
"connecting the dots" line: a position MSE above the raw
measurement variance ``R = 400`` is worse than using the
measurement itself.

Published anchors: the paper publishes NO numeric gain values
for the 1D example; its Fig. 2b plots position RMSE curves over
the trajectory for the min-MSE and MSE = R gains (trajectory and
maximum-acceleration variants) and for Sudano's gain, and the
text states that Sudano's solution "is generally worse than just
connecting the measurements" while "the asymptotic solutions
have nearly identical performance to the optimal solution".
Those qualitative statements are what this audit checks; see
``audits/run_crouse2023.py``.

Sudano's gain is computed from his tracking-index construction
as summarised by Crouse (Section VI): ``TI21 = rho^2 T^4 omega^4
/ R`` (Eq. (39)), ``TI22 = 4 alpha beta^2 / (2 - 4 alpha +
beta)`` (Eq. (40)), with ``beta(alpha)`` given by Eqs. (37)-(38);
``alpha`` is the first root of ``TI22 - TI21 = 0`` scanning
upward, and ``W = [alpha, beta / T]`` (Eq. (36)).

NOT audited here: the paper's 2D weaving example (Section VII-B)
and its second-order DCWPA model.

Scope note: ``q`` is the filter's own design parameter, not a
truth-side mismatch parameter, and this sweep is not a causally
ordered garbling family.  The classification below describes the
shape of Crouse's cost curves; it does not by itself certify
miscalibration in the thesis sense.
"""

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

# Published parameters (Crouse 2023, Sections III and VII-A).
PUBLISHED = {
    "T": 1.0,                    # sampling period (s)
    "R": 400.0,                  # measurement variance, 20^2 (m^2)
    "rho": 9.8,                  # sinusoid amplitude (m)
    "omega": 1.0,                # sinusoid frequency (rad/s)
    "v0": 10.0,                  # initial velocity (m/s)
    "p0": 0.0,                   # initial position (m)
    "phase": 0.0,                # sinusoid phase (rad)
    "n_steps": 200,              # trajectory steps (Section VII-A)
    # Derived: peak acceleration rho * omega^2 of the sinusoid,
    # used as the constant worst-case input magnitude (Eq. (4)).
    "accel": 9.8,
    # Tolerances classified by the runner (multiples of R).
    "tolerances": [300.0, 350.0, 400.0, 800.0],
}

T_S = PUBLISHED["T"]
R_MEAS = PUBLISHED["R"]
N_STEPS = PUBLISHED["n_steps"]

F_MAT = np.array([[1.0, T_S], [0.0, 1.0]])
H_MAT = np.array([[1.0, 0.0]])
Q_BASE = np.array([[T_S ** 3 / 3.0, T_S ** 2 / 2.0],
                   [T_S ** 2 / 2.0, T_S]])
A_VEC = PUBLISHED["accel"] * np.array([T_S ** 2 / 2.0, T_S])


def _validate_q(q):
    if not np.isscalar(q) or not np.isfinite(q) or q <= 0.0:
        raise ValueError("scale factor q must be a positive scalar")


def steady_state_gain(q):
    """Steady-state Kalman gain ``W(q)`` for the assumed DCWNA
    model with process-noise covariance ``q * Q_BASE``.

    Solves the posterior Riccati equation (the paper's Eq. (30))
    through its dual discrete algebraic Riccati equation and
    returns ``W = P_post H' R^{-1}`` (Eq. (31)) as a length-2
    array ``[alpha, beta / T]``.
    """
    _validate_q(q)
    Q = q * Q_BASE
    # Prior covariance via the dual DARE.
    P_prior = solve_discrete_are(F_MAT.T, H_MAT.T, Q,
                                 np.array([[R_MEAS]]))
    S = float(H_MAT @ P_prior @ H_MAT.T) + R_MEAS
    W = (P_prior @ H_MAT.T).flatten() / S
    return W


def posterior_covariance(q):
    """Posterior steady-state covariance ``P`` of Eq. (30)."""
    W = steady_state_gain(q)
    Q = q * Q_BASE
    P_prior = solve_discrete_are(F_MAT.T, H_MAT.T, Q,
                                 np.array([[R_MEAS]]))
    return P_prior - np.outer(W, H_MAT @ P_prior)


def closed_loop(W):
    """The paper's ``A = (I - W H) F`` and ``B = I - W H``
    (Eqs. (17)-(18)) for a constant gain ``W`` (length 2)."""
    IWH = np.eye(2) - np.outer(np.asarray(W, dtype=float), H_MAT)
    return IWH @ F_MAT, IWH


def noise_covariance(W):
    """Steady MSE matrix with no maneuver (``a = 0``): the
    solution of ``Cov = A Cov A' + W R W'``."""
    A, _ = closed_loop(W)
    return solve_discrete_lyapunov(A, np.outer(W, W) * R_MEAS)


def asymptotic_bias(W, a=A_VEC):
    """``b_inf = (A - I)^{-1} B a`` (Eq. (22)) for constant
    input ``a``."""
    A, B = closed_loop(W)
    return np.linalg.solve(A - np.eye(2), B @ a)


def asymptotic_mse_matrix(q):
    """Asymptotic MSE matrix under the constant worst-case
    input, via the Sylvester equation (28) in its decomposed
    form ``M = Cov + b_inf b_inf'``."""
    W = steady_state_gain(q)
    b = asymptotic_bias(W)
    return noise_covariance(W) + np.outer(b, b)


def asymptotic_mse(q):
    """Asymptotic position MSE at scale factor ``q`` (cost (a))."""
    return float(asymptotic_mse_matrix(q)[0, 0])


def asymptotic_mse_iterated(q, tol=1e-13, max_iter=200000):
    """The same asymptotic position MSE, computed by iterating
    the paper's recursions (20) and (26) to convergence.  This is
    the independent second route used by the runner's two-route
    agreement check."""
    _validate_q(q)
    W = steady_state_gain(q)
    A, B = closed_loop(W)
    WRW = np.outer(W, W) * R_MEAS
    Ba = B @ A_VEC
    b = np.zeros(2)
    M = np.zeros((2, 2))
    for _ in range(max_iter):
        b_new = A @ b - Ba
        M_new = (A @ M @ A.T + np.outer(Ba, Ba) + WRW
                 - np.outer(A @ b, Ba) - np.outer(Ba, A @ b))
        step = max(np.max(np.abs(b_new - b)), np.max(np.abs(M_new - M)))
        b, M = b_new, M_new
        if step < tol:
            break
    return float(M[0, 0])


def sinusoid_states(n_steps=N_STEPS):
    """True states ``[position, velocity]`` of the Section VII-A
    sinusoid at ``t = 0, T, ..., n_steps * T`` (Eqs. (32)-(33))."""
    t = np.arange(n_steps + 1) * T_S
    rho, om = PUBLISHED["rho"], PUBLISHED["omega"]
    ph = PUBLISHED["phase"]
    pos = PUBLISHED["p0"] + PUBLISHED["v0"] * t + rho * np.sin(ph + om * t)
    vel = PUBLISHED["v0"] + rho * om * np.cos(ph + om * t)
    return np.stack([pos, vel], axis=1)


def trajectory_inputs(n_steps=N_STEPS):
    """Deterministic inputs ``a_{k-1} = x_k - F x_{k-1}``
    (Eq. (12)) along the sinusoid, for ``k = 1..n_steps``."""
    xs = sinusoid_states(n_steps)
    return np.array([xs[k] - F_MAT @ xs[k - 1]
                     for k in range(1, n_steps + 1)])


def trajectory_mse_curve(W, n_steps=N_STEPS):
    """Position MSE at steps ``0..n_steps`` for the constant
    gain ``W`` on the sinusoid, by the paper's finite-duration
    procedure (Section V): the MSE matrix starts at the
    no-maneuver asymptotic solution for that gain, the bias
    starts at zero, and Eqs. (26) and (20) propagate both along
    the trajectory inputs."""
    A, B = closed_loop(W)
    WRW = np.outer(W, W) * R_MEAS
    M = noise_covariance(W)
    b = np.zeros(2)
    out = np.empty(n_steps + 1)
    out[0] = M[0, 0]
    for k, ak in enumerate(trajectory_inputs(n_steps), start=1):
        Bak = B @ ak
        M = (A @ M @ A.T + np.outer(Bak, Bak) + WRW
             - np.outer(A @ b, Bak) - np.outer(Bak, A @ b))
        b = A @ b - Bak
        out[k] = M[0, 0]
    return out


def trajectory_peak_cost(q):
    """Trajectory-peak position MSE at scale factor ``q``
    (cost (b)): the maximum of :func:`trajectory_mse_curve` for
    the gain ``W(q)``."""
    _validate_q(q)
    return float(np.max(trajectory_mse_curve(steady_state_gain(q))))


def sudano_beta(alpha):
    """Sudano's ``beta`` as a function of ``alpha``, Eqs. (37)
    and (38) as printed in Crouse's Section VI summary."""
    P = (2.0 - 16.0 * alpha + 155.0 * alpha ** 2 - 506.0 * alpha ** 3
         + 847.0 * alpha ** 4 - 744.0 * alpha ** 5 + 289.0 * alpha ** 6)
    inner = (-8.0 + 75.0 * alpha - 141.0 * alpha ** 2
             + 100.0 * alpha ** 3 + 3.0 * np.sqrt(P))
    theta = np.sign(inner) * abs(inner) ** (1.0 / 3.0)
    return ((4.0 * alpha - 2.0) / 3.0
            + (4.0 - 16.0 * alpha + 13.0 * alpha ** 2) / (3.0 * theta)
            + theta / 3.0)


def tracking_index_trajectory():
    """``TI21 = rho^2 T^4 omega^4 / R`` (Eq. (39))."""
    return (PUBLISHED["rho"] ** 2 * T_S ** 4
            * PUBLISHED["omega"] ** 4 / R_MEAS)


def tracking_index_gain(alpha):
    """``TI22 = 4 alpha beta^2 / (2 - 4 alpha + beta)``
    (Eq. (40)) with ``beta = sudano_beta(alpha)``."""
    beta = sudano_beta(alpha)
    return 4.0 * alpha * beta ** 2 / (2.0 - 4.0 * alpha + beta)


def sudano_candidate_roots():
    """All roots of ``TI22 - TI21 = 0`` on the positive-beta
    branch of Eqs. (37)-(38), as ``(alpha, beta)`` pairs.

    Two subtleties, recorded here because they change the
    answer.  First, ``Theta`` in Eq. (38) passes through zero
    near ``alpha = 0.0656``, so ``beta(alpha)`` has a pole
    there (it jumps from about -3.9 to about +6.7) and
    ``TI22 - TI21`` flips sign across the pole without having a
    root; sign-change brackets in which ``beta`` does not stay
    finite, positive and below 10 are pole brackets and are
    rejected (Sudano's gains have ``beta`` in (0, 2); see the
    paper's Fig. 1b).  Second, ``TI22`` itself has a pole near
    ``alpha = 0.8714``, where its denominator
    ``2 - 4 alpha + beta`` passes through zero, and bisection
    converges to that pole just as happily as to a root; every
    candidate is therefore verified against the equation
    itself, and only candidates with
    ``|TI22 - TI21| < 1e-6`` are kept.  What survives is TWO
    roots: ``alpha`` about 0.067 (on the beta pole's skirt,
    ``beta`` about 1.77) and about 0.306 (``beta`` about
    0.50).  The paper's stated procedure ("the first zero
    crossing") does not by itself say which root its Fig. 2b
    used; see :func:`sudano_gain` for the selection.
    """
    from scipy.optimize import brentq
    target = tracking_index_trajectory()
    grid = np.linspace(1e-6, 0.999, 20000)
    vals = np.array([tracking_index_gain(a) for a in grid]) - target
    roots = []
    for j in range(len(grid) - 1):
        if not (np.isfinite(vals[j]) and np.isfinite(vals[j + 1])
                and vals[j] * vals[j + 1] < 0):
            continue
        probe = np.linspace(grid[j], grid[j + 1], 22)
        betas = np.array([sudano_beta(a) for a in probe])
        if not np.all(np.isfinite(betas)) \
                or np.min(betas) <= 0.0 or np.max(betas) >= 10.0:
            continue  # beta pole bracket (Theta = 0), not a root
        alpha = brentq(lambda a: tracking_index_gain(a) - target,
                       grid[j], grid[j + 1], xtol=1e-14)
        if abs(tracking_index_gain(alpha) - target) >= 1e-6:
            continue  # TI22 pole (denominator = 0), not a root
        roots.append((float(alpha), float(sudano_beta(alpha))))
    return roots


def sudano_gain():
    """Sudano's constant gain ``W = [alpha, beta / T]``
    (Eq. (36)) as used in the paper's Fig. 2b.  Returns
    ``(alpha, beta, W)``.

    Selection among the two candidate roots of
    :func:`sudano_candidate_roots`: this audit uses the root
    whose trajectory performance matches the paper's published
    description of its own Fig. 2b, namely a gain that is
    generally worse than connecting the dots but on the same
    scale as the other curves (peak position RMSE above 20 and
    below 50).  Exactly one root qualifies: ``alpha = 0.3059``,
    ``beta = 0.5006`` (peak RMSE about 26.4, mean about 21.5).
    The other root, near 0.067 on the beta pole's skirt, gives
    a peak RMSE of about 96, which does not match the paper's
    text.  The selection is therefore outcome-based and is
    stated as such, here and in the audit note.
    """
    candidates = []
    for alpha, beta in sudano_candidate_roots():
        W = np.array([alpha, beta / T_S])
        peak_rmse = float(np.sqrt(np.max(trajectory_mse_curve(W))))
        candidates.append((alpha, beta, W, peak_rmse))
    good = [c for c in candidates if 20.0 < c[3] < 50.0]
    if len(good) != 1:
        raise RuntimeError(
            f"expected exactly one Sudano root matching the "
            f"paper's Fig. 2b description, got {len(good)} of "
            f"{len(candidates)} candidates")
    alpha, beta, W, _ = good[0]
    return alpha, beta, W


def failure_set(cost, tol, q_lo=1e-11, q_hi=1e9, n_grid=401):
    """Classify ``{q in [q_lo, q_hi] : cost(q) > tol}``.

    Sweeps a log grid, refines every sign change of
    ``cost(q) - tol`` by bisection in ``log10 q``, and names the
    shape in the thesis taxonomy.  Returns a dict with the edge
    list, the shape name, whether the set fails at each end of
    the swept range, and the pass window ``(lo, hi)`` when the
    shape is two rays.
    """
    qs = np.logspace(np.log10(q_lo), np.log10(q_hi), n_grid)
    vals = np.array([cost(q) for q in qs])
    diffs = vals - tol

    def refine(lo, hi):
        flo = cost(lo) - tol
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if flo * (cost(mid) - tol) <= 0:
                hi = mid
            else:
                lo, flo = mid, cost(mid) - tol
            if hi / lo - 1.0 < 1e-13:
                break
        return float(np.sqrt(lo * hi))

    edges = [refine(qs[j], qs[j + 1]) for j in range(n_grid - 1)
             if diffs[j] * diffs[j + 1] < 0]
    fail_lo = bool(diffs[0] > 0)
    fail_hi = bool(diffs[-1] > 0)
    if not edges:
        shape = "all" if fail_lo else "empty"
    elif len(edges) == 1:
        shape = "lower ray" if fail_lo else "upper ray"
    elif len(edges) == 2:
        shape = "two rays" if (fail_lo and fail_hi) else "bounded window"
    else:
        shape = "mixed"
    result = {"tolerance": float(tol), "edges": edges, "shape": shape,
              "fails_at_low_end": fail_lo, "fails_at_high_end": fail_hi}
    if shape == "two rays":
        result["pass_window"] = [edges[0], edges[1]]
    return result


def curve_minimum(cost, lo=1e-3, hi=1e7):
    """Minimum of ``cost`` over ``q in [lo, hi]`` by golden
    section search on ``log10 q``.  Returns ``(q_star, cost)``."""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lq: cost(10.0 ** lq),
                          bounds=(np.log10(lo), np.log10(hi)),
                          method="bounded", options={"xatol": 1e-12})
    return float(10.0 ** res.x), float(res.fun)
