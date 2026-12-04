"""Failure-set classification for scalar stationary linear OU filters.

This module is adapted from the Task 8 classifier in the verification
repository for Holder (2026), *Bounded Failure Window* classification work
(https://github.com/RedWing-Duck/Bounded-Failure-Window, file
``classification/t8_common.py``).  The mathematics is unchanged; the code
has been repackaged with documentation and configurable grid constants.

Model
-----
A scalar stationary linear filter of an Ornstein-Uhlenbeck signal has
steady-state error variance, as a function of a constant gain ``G`` and a
precision-like parameter ``Pi``,

    sigma2(G, Pi) = (sig + G**2 / (2 * Pi)) / (lam + G)

with defaults ``lam = 1``, ``sig = 0.01`` (the thesis worked example).

A *sweep* fixes a gain family ``theta -> G(theta)`` and produces the curve
``theta -> sigma2(G(theta), Pi)`` on ``theta in (0, inf)``.  For a fixed
error-variance tolerance ``R2`` the *failure set* is
``F(R2) = {theta : sigma2(theta) > R2}``.  :func:`analyse` extracts the
finite signature of the curve (endpoint limits, turning points, approach
directions) and :func:`classify` returns the shape of ``F(R2)`` using the
Theorem 1.2 construction of the thesis: one of Empty, All, lower ray,
upper ray, two rays, window, mixed (or a multi-window variant).
"""

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "LAM", "C", "SIG",
    "GRID_LO", "GRID_HI", "PPD", "LIM_LO", "LIM_HI",
    "sigma2", "dsigma2_dG", "g_star",
    "gain_sweep", "prior_sweep", "coupling_sweep", "tanh_sweep",
    "exp_sweep", "hill_sweep", "precision_sweep",
    "analyse", "critical", "classify", "name",
]

# Worked-example constants of the thesis.
LAM, C, SIG = 1.0, 1.0, 0.01

# Classifier grid settings (pre-registered in the source verification work).
GRID_LO, GRID_HI, PPD = -60.0, 60.0, 40        # log10(theta) scan grid
LIM_LO, LIM_HI = -250.0, 250.0                 # log10(theta) for endpoint limits
LIM_CHK_LO, LIM_CHK_HI = -200.0, 200.0
BIG = 1e200
EQ_RTOL = 1e-12
XTOL = 1e-14


# --------------------------------------------------------------------- model
def sigma2(G, Pi, lam=LAM, sig=SIG):
    """Steady-state error variance of the scalar filter at gain ``G``."""
    return (sig + G**2 / (2 * Pi)) / (lam + G)


def dsigma2_dG(G, Pi, lam=LAM, sig=SIG):
    """Derivative of :func:`sigma2` with respect to ``G`` (thesis Lemma 3.1)."""
    return (G**2 + 2 * lam * G - 2 * sig * Pi) / (2 * Pi * (lam + G)**2)


def g_star(Pi, lam=LAM, sig=SIG):
    """The optimal (variance-minimising) constant gain at precision ``Pi``."""
    return -lam + np.sqrt(lam**2 + 2 * sig * Pi)


def gain_sweep(gain, dgain, Pi, lam=LAM, sig=SIG):
    """Build ``(f, df)`` for a gain map ``theta -> G(theta)`` at fixed ``Pi``.

    ``f(theta)`` is ``sigma2(G(theta), Pi)`` and ``df`` its derivative.
    """
    def f(th):
        with np.errstate(over="ignore", invalid="ignore"):
            return sigma2(gain(th), Pi, lam, sig)

    def df(th):
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            return dsigma2_dG(gain(th), Pi, lam, sig) * dgain(th)

    return f, df


def prior_sweep(Pi, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi_0`` with gain ``G = c * Pi / (Pi + Pi_0)``."""
    return gain_sweep(lambda p0: c * Pi / (Pi + p0),
                      lambda p0: -c * Pi / (Pi + p0) ** 2, Pi, lam, sig)


def coupling_sweep(Pi, Pi0, lam=LAM, sig=SIG):
    """Sweep ``theta = c`` with gain ``G = c * K``, ``K = Pi / (Pi + Pi_0)``."""
    K = Pi / (Pi + Pi0)
    return gain_sweep(lambda c: c * K, lambda c: K + 0 * c, Pi, lam, sig)


def tanh_sweep(Pi, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi_0`` with a tanh-saturating gain family."""
    def g(p0):
        return c * np.tanh(Pi / p0)

    def dg(p0):
        x = Pi / p0
        return -c / np.cosh(np.minimum(x, 700.0)) ** 2 * Pi / p0 ** 2

    return gain_sweep(g, dg, Pi, lam, sig)


def exp_sweep(Pi, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi_0`` with an exponential-saturating gain family."""
    return gain_sweep(lambda p0: -c * np.expm1(-Pi / p0),
                      lambda p0: -c * np.exp(-Pi / p0) * Pi / p0 ** 2, Pi, lam, sig)


def hill_sweep(Pi, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi_0`` with a Hill-type gain family."""
    return gain_sweep(lambda p0: c * Pi ** 2 / (Pi ** 2 + p0 ** 2),
                      lambda p0: -2 * c * Pi ** 2 * p0 / (Pi ** 2 + p0 ** 2) ** 2,
                      Pi, lam, sig)


def precision_sweep(Pi0, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi`` with gain ``G = c * Pi / (Pi + Pi_0)``.

    Unlike the other sweeps, both the gain and the curve move with ``Pi``.
    """
    def f(p):
        return sigma2(c * p / (p + Pi0), p, lam, sig)

    def df(p):
        G = c * p / (p + Pi0)
        dG = c * Pi0 / (p + Pi0) ** 2
        dPi = -G ** 2 / (2 * p ** 2 * (lam + G))  # explicit dependence on Pi
        return dsigma2_dG(G, p, lam, sig) * dG + dPi

    return f, df


# ---------------------------------------------------------------- classifier
def _t(x):
    return np.float64(10.0) ** x


def _fin(v):
    v = float(v)
    return 1e300 if v == np.inf else (-1e300 if v == -np.inf else v)


def _eq(a, b):
    if not (np.isfinite(a) and np.isfinite(b)):
        return a == b
    return abs(a - b) <= EQ_RTOL * max(abs(a), abs(b))


def _lim(f, x):
    with np.errstate(all="ignore"):
        v = float(f(_t(x)))
    return np.inf if (not np.isfinite(v) or v > BIG) else v


def analyse(f, df, grid_lo=GRID_LO, grid_hi=GRID_HI, ppd=PPD,
            lim_lo=LIM_LO, lim_hi=LIM_HI):
    """Extract the finite signature of a sweep curve ``sigma2`` on (0, inf).

    Returns a dict with the turning points (each with ``theta``, ``value``
    and ``kind`` of ``"max"``/``"min"``), the endpoint limits ``L_minus``
    (theta -> 0) and ``L_plus`` (theta -> inf), a ``limit_check`` consistency
    flag pair, the monotone ``pieces`` between turning points, and the
    approach directions ``approach_minus`` / ``approach_plus`` ("above" if
    the curve lies above its endpoint limit on the adjacent piece, else
    "below"; "n/a (infinite)" for an infinite limit).
    """
    xgrid = np.linspace(grid_lo, grid_hi, int(round((grid_hi - grid_lo) * ppd)) + 1)

    def g(x):
        with np.errstate(all="ignore"):
            return _fin(df(_t(x)))

    d = np.asarray(df(10.0 ** xgrid), dtype=float)
    sg = np.sign(np.nan_to_num(d, nan=0.0))
    nz = np.nonzero(sg)[0]
    turns = []
    for i, j in zip(nz[:-1], nz[1:]):
        if sg[i] != sg[j]:
            x = brentq(g, xgrid[i], xgrid[j], xtol=XTOL)
            turns.append({"x": x, "theta": float(_t(x)), "value": float(f(_t(x))),
                          "kind": "max" if sg[i] > 0 else "min"})
    Lm, Lp = _lim(f, lim_lo), _lim(f, lim_hi)
    chk = []
    for L, xc in ((Lm, LIM_CHK_LO), (Lp, LIM_CHK_HI)):
        v = _lim(f, xc)
        chk.append(bool(_eq(L, v) or abs(L - v) <= 1e-9 * max(abs(L), abs(v))))
    # Piece directions: sign of the derivative on the grid points of each piece.
    bounds = [lim_lo] + [t["x"] for t in turns] + [lim_hi]
    vals = [Lm] + [t["value"] for t in turns] + [Lp]
    pieces = []
    for p in range(len(bounds) - 1):
        m = (xgrid > bounds[p]) & (xgrid < bounds[p + 1]) & (sg != 0)
        s = sg[m]
        direction = int(s[0]) if len(s) else 0
        if len(s) and np.any(s != s[0]):
            direction = 0  # should not happen on a monotone piece
        pieces.append({"lo": bounds[p], "hi": bounds[p + 1],
                       "a": vals[p], "b": vals[p + 1], "dir": direction})
    return {"f": f, "turns": turns, "L_minus": Lm, "L_plus": Lp,
            "limit_check": chk, "pieces": pieces,
            # "from above" iff sigma2 > L on the adjacent piece, i.e. the
            # first piece increases away from L_- and the last piece
            # decreases towards L_+.
            "approach_minus": ("n/a (infinite)" if Lm == np.inf else
                               "above" if pieces[0]["dir"] > 0 else "below"),
            "approach_plus": ("n/a (infinite)" if Lp == np.inf else
                              "above" if pieces[-1]["dir"] < 0 else "below")}


def critical(A):
    """The finite critical values of an analysis: endpoint limits and
    turning-point values.  The failure-set class can only change when the
    tolerance ``R2`` crosses one of these values."""
    c = [A["L_minus"], A["L_plus"]] + [t["value"] for t in A["turns"]]
    return [v for v in c if np.isfinite(v)]


def classify(A, R2, crossings=True):
    """Classify the failure set ``F(R2) = {sigma2 > R2}`` of an analysis.

    Returns ``{"class": cls, "components": [(lo, hi), ...]}`` where the
    component endpoints are in log10(theta) coordinates and ``cls`` is
    either the string ``"All"`` or a tuple ``(ell, u, k)`` counting
    components touching the left end, the right end, and the bounded
    interior components.  Use :func:`name` for the human-readable class.
    """
    f = A["f"]
    parts = []  # per piece: (touch_left, touch_right, crossing x or None)
    for P in A["pieces"]:
        lo_v, hi_v = (P["a"], P["b"]) if P["dir"] > 0 else (P["b"], P["a"])
        if _eq(R2, hi_v) or R2 > hi_v:
            parts.append((False, False, None))
        elif _eq(R2, lo_v) or R2 < lo_v:
            parts.append((True, True, None))
        else:
            xc = None
            if crossings:
                with np.errstate(all="ignore"):
                    xc = brentq(lambda x: _fin(f(_t(x))) - R2, P["lo"], P["hi"],
                                xtol=XTOL)
            parts.append((P["dir"] < 0, P["dir"] > 0, xc))
    comps, cur = [], None
    for j, (tl, tr, xc) in enumerate(parts):
        if tl and cur is not None:
            pass  # continues across the joint
        elif tl or tr:
            cur = {"start": j, "touch_lo": j == 0 and tl,
                   "lo": (A["pieces"][j]["lo"] if tl else xc)}
        if cur is None:
            continue
        joins = (tr and j + 1 < len(parts) and parts[j + 1][0]
                 and A["turns"][j]["value"] > R2
                 and not _eq(A["turns"][j]["value"], R2))
        if not joins:
            cur["touch_hi"] = (j == len(parts) - 1) and tr
            cur["hi"] = A["pieces"][j]["hi"] if tr else xc
            comps.append(cur)
            cur = None
    ell = int(any(c["touch_lo"] for c in comps))
    u = int(any(c["touch_hi"] for c in comps))
    k = sum(1 for c in comps if not c["touch_lo"] and not c["touch_hi"])
    cls = "All" if (len(comps) == 1 and ell and u) else (ell, u, k)
    return {"class": cls, "components": [(c["lo"], c["hi"]) for c in comps]}


NAMES = {(0, 0, 0): "Empty", (1, 0, 0): "lower ray", (0, 1, 0): "upper ray",
         (1, 1, 0): "two rays", (0, 0, 1): "window", "All": "All"}


def name(cls):
    """Human-readable name of a class returned by :func:`classify`."""
    if cls in NAMES:
        return NAMES[cls]
    ell, u, k = cls
    return f"multi-window ({k})" if ell + u == 0 else f"mixed {cls}"
