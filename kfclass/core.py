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
Theorem 2.2 construction of the thesis: one of Empty, All, lower ray,
upper ray, two rays, window, mixed (or a multi-window variant).

Scope note (H2, not H2'): the classifier assumes the thesis's
hypothesis H2 — the curve's pieces are *strictly* monotone
(Theorem 2.2).  Constant plateaus (hypothesis H2' of Theorem 2.4)
are not handled: on a curve that rises from a plateau, the plateau
end's approach direction and class can be misread, because the
signature machinery reads each piece's direction from its strict
monotonicity.  See the thesis-alignment audit of 2026-12-09
(``audits/THESIS-ALIGNMENT-FIXES-2026-12-09.md``).
"""

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "LAM", "C", "SIG",
    "GRID_LO", "GRID_HI", "PPD", "LIM_LO", "LIM_HI",
    "sigma2", "dsigma2_dG", "g_star",
    "gain_sweep", "prior_sweep", "coupling_sweep", "tanh_sweep",
    "exp_sweep", "hill_sweep", "precision_sweep", "hill_precision_sweep",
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

# Suspicious-cell refinement (finding 2 of the 2026-12-09 review; see
# analyse()).  A base-grid cell whose sampled values -- at the cell's
# quarter points (1/4, 1/2, 3/4 across the cell), extended from the
# midpoint alone after DarkSnail's HEAD re-run showed an off-midpoint
# bump evading the midpoint test -- escape the range of its endpoint
# values by more than REFINE_RTOL (relative) is refined down to
# REFINE_MIN_WIDTH dex; cells still unresolved there are reported in
# the result's "unresolved" list instead of being silently trusted.
# The honest limit, in the same breath: a feature narrower than the
# quarter-cell spacing and placed between the sample points can still
# evade this float scan entirely, silently.  For the built-in sweep
# families the guarantee that no turning point has been missed comes
# from kfclass/interval.py certification, not from this scan.
REFINE_RTOL = 1e-9
REFINE_MIN_WIDTH = 1e-4

# Approach-direction derivation (2026-12-09 follow-up to finding 1).
# The approach direction of an end piece is read off sampled curve
# values on the piece: a sample counts as above (resp. below) the
# endpoint limit when it clears it by more than APPROACH_RTOL
# (relative).  Samples are taken on the scan grid inside the piece and
# on a coarse log-spaced set across the piece's full extent, because
# an end piece can reach far beyond the scan grid (to lim_lo/lim_hi)
# and the deviation from the limit may only appear out there.
APPROACH_RTOL = 1e-9
REFINE_MAX_DEPTH = 8


# --------------------------------------------------------------------- model
def sigma2(G, Pi, lam=LAM, sig=SIG):
    """Steady-state error variance of the scalar filter at gain ``G``."""
    return (sig + G**2 / (2 * Pi)) / (lam + G)


def dsigma2_dG(G, Pi, lam=LAM, sig=SIG):
    """Derivative of :func:`sigma2` with respect to ``G`` (thesis Lemma 3.6)."""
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
    """Sweep ``theta = Pi_0`` with a Hill-type gain family.

    The gain ``G = c * Pi**2 / (Pi**2 + p0**2)`` and its derivative
    are evaluated in ratio coordinates — ``r = p0 / Pi`` when
    ``p0 <= Pi``, ``s = Pi / p0`` when ``p0 > Pi`` — so neither
    ``Pi**2`` nor ``p0**2`` is ever formed: the direct form raises
    ``OverflowError`` for ``Pi = 1e160`` (thesis-alignment audit
    2026-12-09, section 2.3 item 2).  With ``r = p0 / Pi``,
    ``G = c / (1 + r**2)`` and ``dG/dp0 = -2 c r / (Pi (1 + r**2)**2)``;
    with ``s = Pi / p0``, ``G = c s**2 / (1 + s**2)`` and
    ``dG/dp0 = -2 c s**2 / (p0 (1 + s**2)**2)``.
    """
    def g(p0):
        with np.errstate(all="ignore"):
            r = p0 / Pi
            s = Pi / p0
            return np.where(r <= 1.0, c / (1.0 + r ** 2),
                            c * s ** 2 / (1.0 + s ** 2))

    def dg(p0):
        with np.errstate(all="ignore"):
            r = p0 / Pi
            s = Pi / p0
            return np.where(r <= 1.0,
                            -2.0 * c * r / (Pi * (1.0 + r ** 2) ** 2),
                            -2.0 * c * s ** 2 / (p0 * (1.0 + s ** 2) ** 2))

    return gain_sweep(g, dg, Pi, lam, sig)


def precision_sweep(Pi0, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi`` with gain ``G = c * Pi / (Pi + Pi_0)``.

    Unlike the other sweeps, both the gain and the curve move with ``Pi``.

    The derivative is the *factored* form of the thesis
    (Proposition 5.8 / Lemma 3.7), not the chain rule through
    :func:`dsigma2_dG`: combining the two chain-rule terms over a
    common denominator gives, with ``F = sig / lam`` and
    ``B = c**2 + lam*c + 2*sig*Pi0``,

        d(sigma2)/dPi = c * [lam*Pi0**2*(c - 2*F*Pi0)
                             - 4*sig*Pi0**2*p - B*p**2]
                        / (2 * (p + Pi0)**4 * (lam + G)**2).

    The unfactored chain rule cancels catastrophically at the
    window-onset boundary ``kappa = c / (F*Pi0) = 2`` (e.g.
    ``Pi0 = 50`` at the defaults): as ``p -> 0`` its two terms tend
    to ``+2*F**2/lam`` and ``-2*F**2/lam``, so below ``p ~ 1e-14``
    the true derivative is pure rounding noise — the float scan
    reported hundreds of spurious turning points there, and the
    interval enclosure straddled 0 over decades (thesis-alignment
    audit 2026-12-09, section 2.2).  In the factored form the
    constant term vanishes identically at ``kappa = 2`` and every
    remaining term is manifestly negative, as Proposition 5.8
    requires.  The evaluation uses ratio coordinates —
    ``v = p / Pi0`` for ``p < Pi0``, ``u = Pi0 / p`` for
    ``p >= Pi0`` — with the ``Pi0**2`` / ``p**2`` scale factors
    applied as two successive divisions, so no intermediate
    overflows or underflows across the scan range or for ``Pi0``
    up to ~1e160.
    """
    F = sig / lam
    B = c ** 2 + lam * c + 2.0 * sig * Pi0
    base = lam * (c - 2.0 * F * Pi0)  # factored numerator, constant term

    def f(p):
        return sigma2(c * p / (p + Pi0), p, lam, sig)

    def df(p):
        scalar = np.ndim(p) == 0
        p = np.asarray(p, dtype=float)
        with np.errstate(all="ignore"):
            small = p < Pi0
            r = np.where(small, p / Pi0, Pi0 / p)
            G = np.where(small, c * r / (1.0 + r), c / (1.0 + r))
            den = 2.0 * (1.0 + r) ** 4 * (lam + G) ** 2
            # Factored numerator N, scaled: for p < Pi0 the value is
            # c * n_small / (2 * Pi0**2 * (1+v)**4 * (lam+G)**2) with
            # n_small = N / Pi0**2; for p >= Pi0 it is
            # c * n_large / (2 * p**2 * (1+u)**4 * (lam+G)**2) with
            # n_large = N * u**2 / Pi0**2.  The squared scale factor
            # is applied as two divisions by Pi0 (resp. p) so the
            # intermediate magnitudes stay moderate.
            n_small = base - 4.0 * sig * Pi0 * r - B * r ** 2
            n_large = base * r ** 2 - 4.0 * sig * Pi0 * r - B
            out = np.where(small,
                           (c * n_small / Pi0) / Pi0,
                           (c * n_large / p) / p) / den
        return float(out) if scalar else out

    return f, df


def hill_precision_sweep(Pi0, n=2, c=C, lam=LAM, sig=SIG):
    """Sweep ``theta = Pi`` with a Hill gain ``G = c / (1 + (Pi0/Pi)**n)``.

    This is the thesis's mixed-class family (Theorem 5.12 /
    Proposition 5.13): the Hill gain of :func:`hill_sweep` carried
    by the precision sweep instead of held at fixed ``Pi``.  The
    fixed-``Pi`` gain sweeps can never produce a window or a mixed
    class (Theorem 4.1); this sweep can — at the defaults with
    ``n = 2`` and ``Pi0 = 20`` its signature (limits ``F`` below /
    ``H`` above, a min ``m`` and a max ``M`` with ``m < F < M``)
    realises every class of Proposition 5.13, including the mixed
    class ``(1, 0, 1)``.  Until this constructor was added, the
    family existed only inside :mod:`kfclass.interval`'s certified
    registry and ``showcase/make_figures.py`` (thesis-alignment
    audit 2026-12-09, section 2.3 item 5); the curve here is
    pointwise identical to both.

    The derivative is the *factored* form, not the chain rule
    through :func:`dsigma2_dG`.  Writing ``r = (Pi0/Pi)**n``, the
    two chain-rule terms share the denominator
    ``2*Pi**2*(lam + G)**2*(1 + r)``, and the identity
    ``G*(1 + r) = c`` collapses the explicit-``Pi`` term, giving

        d(sigma2)/dPi = G * [n*r*(G**2 + 2*lam*G - 2*sig*Pi)
                             - c*(lam + G)]
                        / (2 * Pi**2 * (lam + G)**2 * (1 + r)).

    (The unfactored chain rule would in fact be safer here than in
    :func:`precision_sweep`'s kappa = 2 case — both of its terms
    vanish as ``Pi -> 0`` instead of tending to opposite nonzero
    constants — but the factored form keeps every factor moderate
    and is what is evaluated.)  Evaluation is in ratio coordinates:
    with ``t = Pi/Pi0`` for ``Pi < Pi0`` and ``t = Pi0/Pi`` for
    ``Pi >= Pi0``, ``tn = t**n`` never exceeds 1, ``(Pi0/Pi)**n`` is
    never formed, and for ``Pi < Pi0`` the gain is evaluated as
    ``c*tn/(1 + tn)`` and the derivative's bracket is divided
    through by ``r`` (using ``1/r = tn`` and
    ``G*r/(1 + r) = c*tn/(1 + tn)**2``), so no intermediate
    overflows however small ``Pi`` gets.  The ``Pi**2`` scale in
    the denominator is applied as two successive divisions.
    """
    def G_of(p):
        small = p < Pi0
        t = np.where(small, p / Pi0, Pi0 / p)
        tn = t ** n
        return np.where(small, c * tn / (1.0 + tn), c / (1.0 + tn))

    def f(p):
        with np.errstate(all="ignore"):
            return sigma2(G_of(p), p, lam, sig)

    def df(p):
        scalar = np.ndim(p) == 0
        p = np.asarray(p, dtype=float)
        with np.errstate(all="ignore"):
            small = p < Pi0
            t = np.where(small, p / Pi0, Pi0 / p)
            tn = t ** n
            G = np.where(small, c * tn / (1.0 + tn), c / (1.0 + tn))
            X = G ** 2 + 2.0 * lam * G - 2.0 * sig * p
            # Factored numerator/denominator (without the 1/Pi**2
            # scale, applied afterwards as two divisions): for
            # Pi >= Pi0 the bracket of the docstring formula; for
            # Pi < Pi0 the same expression with numerator and
            # denominator divided by r = 1/tn.
            num = np.where(small,
                           c * tn * (n * X - c * (lam + G) * tn),
                           G * (n * tn * X - c * (lam + G)))
            den = np.where(small,
                           2.0 * (lam + G) ** 2 * (1.0 + tn) ** 2,
                           2.0 * (lam + G) ** 2 * (1.0 + tn))
            out = (num / den / p) / p
        return float(out) if scalar else out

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


def _lim(f, x, which="endpoint"):
    """Endpoint limit of ``f`` at ``theta = 10**x``.

    A value above ``BIG`` (or ``+inf`` itself) is reported as ``+inf``.
    A NaN raises ``ValueError``: the curve is undefined there, and
    silently reporting an infinite limit would fabricate a signature
    (finding 3 of the 2026-12-09 review).
    """
    with np.errstate(all="ignore"):
        v = float(f(_t(x)))
    if np.isnan(v):
        raise ValueError(
            f"endpoint limit {which} is NaN: the sweep curve is "
            f"undefined at theta = 10**{x:g}")
    return np.inf if (v == np.inf or v > BIG) else v


def _approach_side(f, piece, L, xgrid):
    """Approach direction of the curve to its endpoint limit ``L`` on
    an end ``piece``, derived from sampled curve values on the piece.

    Returns ``"above"`` if some interior sample lies above ``L``
    (beyond ``APPROACH_RTOL``) and none lies below it, ``"below"`` for
    the mirror image, and ``"undetermined"`` if samples lie on both
    sides or no usable sample clears the tolerance.  This replaces the
    pre-2026-12-09 derivation from the piece's ``dir`` alone, which
    defaulted a directionless (``dir == 0``) end piece to ``"below"``
    even when the curve in fact lies above its limit there (the
    Pi = 1e80 sweeps: the transition sits outside the scan grid, the
    derivative underflows, and the curve rises above ``L_minus``
    only beyond the grid).
    """
    if L == np.inf:
        return "n/a (infinite)"
    lo, hi = piece["lo"], piece["hi"]
    inside = xgrid[(xgrid > lo) & (xgrid < hi)]
    if len(inside) > 241:
        inside = inside[np.linspace(0, len(inside) - 1, 241).astype(int)]
    xs = {round(float(x), 12) for x in inside}
    xs |= {round(float(x), 12) for x in np.linspace(lo, hi, 41)[1:-1]}
    above = below = False
    for x in sorted(xs):
        with np.errstate(all="ignore"):
            v = float(f(_t(x)))
        if np.isnan(v):
            continue
        if v == np.inf:
            above = True
            continue
        if v == -np.inf:
            below = True
            continue
        tol = APPROACH_RTOL * max(1.0, abs(L), abs(v))
        if v > L + tol:
            above = True
        elif v < L - tol:
            below = True
        if above and below:
            break
    if above and not below:
        return "above"
    if below and not above:
        return "below"
    return "undetermined"


def analyse(f, df, grid_lo=GRID_LO, grid_hi=GRID_HI, ppd=PPD,
            lim_lo=LIM_LO, lim_hi=LIM_HI):
    """Extract the finite signature of a sweep curve ``sigma2`` on (0, inf).

    Returns a dict with the turning points (each with ``theta``, ``value``
    and ``kind`` of ``"max"``/``"min"``), the endpoint limits ``L_minus``
    (theta -> 0) and ``L_plus`` (theta -> inf), a ``limit_check`` consistency
    flag pair, the monotone ``pieces`` between turning points, the
    approach directions ``approach_minus`` / ``approach_plus`` ("above"
    if the sampled curve values on the adjacent end piece lie above
    the endpoint limit, "below" if they lie below it, "undetermined"
    if they lie on both sides or none clears the sampling tolerance;
    "n/a (infinite)" for an infinite limit), and two honesty
    fields added after the 2026-12-09 review: ``unresolved`` (a list of
    ``{"lo", "hi", "reason"}`` dicts, in log10(theta) coordinates, naming
    pieces and cells whose direction could not be determined) and
    ``df_underflow_count`` (how many scan-grid points have ``df``
    exactly 0.0, whether by underflow or by a genuinely flat curve).

    Resolution limit, stated honestly: turning points are located from
    derivative sign changes on the scan grid (``ppd`` points per decade),
    plus a value-based refinement of suspicious cells down to
    ``REFINE_MIN_WIDTH`` dex (see the module constants).  A cell is
    suspicious when a sample at its quarter points (1/4, 1/2, 3/4
    across the cell) escapes the range of its endpoint values.  A
    feature narrower than the quarter-cell spacing and placed between
    those sample points can still be missed, silently; where the scan
    cannot decide, the affected region is reported in ``unresolved``
    rather than silently trusted.  For the built-in sweep families,
    the proof that no turning point has been missed is the interval
    certification in ``kfclass.interval``; this float scan does not
    claim it.
    """
    xgrid = np.linspace(grid_lo, grid_hi, int(round((grid_hi - grid_lo) * ppd)) + 1)

    def g(x):
        with np.errstate(all="ignore"):
            return _fin(df(_t(x)))

    def _df_at(thetas):
        """``df`` evaluated on an array of theta values.

        A scalar-returning ``df`` is broadcast to the grid shape
        (finding 3 of the 2026-12-09 review: it used to crash
        ``analyse`` with an IndexError).
        """
        thetas = np.asarray(thetas, dtype=float)
        with np.errstate(all="ignore"):
            d = np.asarray(df(thetas), dtype=float)
        if d.shape != thetas.shape:
            d = np.broadcast_to(d, thetas.shape)
        return np.array(d, dtype=float)

    d = _df_at(10.0 ** xgrid)
    df_underflow_count = int(np.count_nonzero(d == 0.0))
    sg = np.sign(np.nan_to_num(d, nan=0.0))
    nz = np.nonzero(sg)[0]
    turns = []
    unresolved = []
    for i, j in zip(nz[:-1], nz[1:]):
        if sg[i] != sg[j]:
            try:
                x = brentq(g, xgrid[i], xgrid[j], xtol=XTOL)
            except (ValueError, RuntimeError):
                # The sampled signs straddle, but the recomputed
                # bracket no longer does -- the sign change was
                # derivative noise (the kappa = 2 cancellation of
                # the thesis-alignment audit, section 2.2, made
                # brentq raise here).  Report the cell instead of
                # raising or inventing a turning point.
                unresolved.append(
                    {"lo": float(xgrid[i]), "hi": float(xgrid[j]),
                     "reason": "derivative sign change on the scan "
                               "grid whose bracket no longer straddles "
                               "zero on recomputation (derivative "
                               "noise); turning point not resolved"})
                continue
            turns.append({"x": x, "theta": float(_t(x)), "value": float(f(_t(x))),
                          "kind": "max" if sg[i] > 0 else "min"})

    # Suspicious-cell refinement (finding 2 of the 2026-12-09 review).
    # The base scan can step over a narrow peak or dip that lives
    # entirely inside one grid cell: the derivative samples on either
    # side then never change sign.  A cell whose sampled values escape
    # the range of its endpoint values is therefore re-scanned on a
    # finer derivative grid; if that still decides nothing, the cell is
    # subdivided, down to REFINE_MIN_WIDTH.  A cell that reaches the
    # floor still undecided is reported in ``unresolved``.
    #
    # At the top level the escape test samples the quarter points
    # (1/4, 1/2, 3/4 across the cell), not only the midpoint: the
    # original midpoint-only test silently missed the narrow-window
    # witness bump shifted off-midpoint inside its cell (DarkSnail's
    # HEAD re-run, section 2(b)) -- at the midpoint the shifted bump
    # contributes only ~4e-5, inside the endpoint range, while the
    # quarter point nearer the bump escapes it.  Deeper recursion
    # levels keep the midpoint test.  Honest limit: a feature narrower
    # than the quarter-cell spacing and placed between the sample
    # points can still evade this scan; see the module constants.
    def fv(x):
        with np.errstate(all="ignore"):
            return float(f(_t(x)))

    def _f_at(xs):
        """``f`` evaluated at ``theta = 10**xs`` for an array of
        log10 abscissae, in one call when ``f`` accepts array input.

        The built-in sweeps are numpy-vectorised, so the quarter-point
        escape scan below costs one array call instead of ~19,200
        scalar calls (the scalar loop was a ~50x slowdown of
        ``analyse`` measured in DarkSnail's HEAD re-run).  If ``f``
        raises on array input, or returns something that does not
        broadcast to the input shape, fall back to the scalar loop --
        user-supplied scalar functions keep working either way.  (A
        constant scalar return broadcasts directly and is correct.)
        """
        thetas = 10.0 ** np.asarray(xs, dtype=float)
        with np.errstate(all="ignore"):
            try:
                v = np.asarray(f(thetas), dtype=float)
                if v.shape != thetas.shape:
                    v = np.broadcast_to(v, thetas.shape)
                return np.array(v, dtype=float)
            except Exception:
                pass
        return np.array([fv(x) for x in xs], dtype=float)

    def refine(a, b, depth, samples=None):
        # ``samples``, when given (top level only), are the curve
        # values at the cell's quarter points including endpoints:
        # [f(a), f(a + (b-a)/4), f(a + (b-a)/2), f(a + 3(b-a)/4), f(b)].
        if samples is None:
            va, vb = fv(a), fv(b)
            probes = (fv(0.5 * (a + b)),)
        else:
            va, vb = float(samples[0]), float(samples[-1])
            probes = tuple(float(p) for p in samples[1:-1])
        if not np.all(np.isfinite([va, vb, *probes])):
            unresolved.append({"lo": a, "hi": b,
                               "reason": "non-finite curve value in cell"})
            return
        scale = max([1.0, abs(va), abs(vb)] + [abs(p) for p in probes])
        lo_v, hi_v = min(va, vb), max(va, vb)
        escapes = any(p > hi_v or p < lo_v for p in probes)
        signal = max(abs(p - 0.5 * (va + vb)) for p in probes)
        if not escapes or signal <= REFINE_RTOL * scale:
            return
        if b - a <= REFINE_MIN_WIDTH or depth >= REFINE_MAX_DEPTH:
            unresolved.append({"lo": a, "hi": b,
                               "reason": "suspicious cell at the refinement "
                                         "floor; structure below "
                                         f"{REFINE_MIN_WIDTH:g} dex is not "
                                         "resolved"})
            return
        xs = np.linspace(a, b, 33)
        sgs = np.sign(np.nan_to_num(_df_at(10.0 ** xs), nan=0.0))
        nzs = np.nonzero(sgs)[0]
        found = False
        for i, j in zip(nzs[:-1], nzs[1:]):
            if sgs[i] != sgs[j]:
                try:
                    x = brentq(g, xs[i], xs[j], xtol=XTOL)
                except (ValueError, RuntimeError):
                    # Same hardening as the base scan: a bracket
                    # that lost its sign change on recomputation is
                    # reported, not raised; the cell counts as
                    # handled so the recursion does not chase it.
                    unresolved.append(
                        {"lo": float(xs[i]), "hi": float(xs[j]),
                         "reason": "derivative sign change in a "
                                   "refined cell whose bracket no "
                                   "longer straddles zero on "
                                   "recomputation (derivative noise); "
                                   "turning point not resolved"})
                    found = True
                    continue
                turns.append({"x": x, "theta": float(_t(x)),
                              "value": float(f(_t(x))),
                              "kind": "max" if sgs[i] > 0 else "min"})
                found = True
        if not found:
            for k in range(len(xs) - 1):
                refine(xs[k], xs[k + 1], depth + 1)

    # Quarter-point samples for the top-level escape test: the scan
    # grid is uniform, so the cells' quarter points together form a
    # uniform grid four times finer, evaluated in a single _f_at call.
    xs_q = np.linspace(xgrid[0], xgrid[-1], 4 * (len(xgrid) - 1) + 1)
    vals_q = _f_at(xs_q)
    n_cells = len(xgrid) - 1
    cells = vals_q[4 * np.arange(n_cells)[:, None] + np.arange(5)[None, :]]
    # Vectorised pre-filter: refine()'s own gate (finite check, then
    # the escape/signal test) applied to every cell at once.  Only
    # cells that pass the gate -- non-finite samples, or a triggered
    # escape -- need refine() itself; for every other cell refine()
    # would return without acting, so skipping the call changes
    # nothing but the runtime (a Python-level refine() call per cell
    # was most of the cost the vectorised _f_at had just removed).
    c_va, c_vb = cells[:, 0], cells[:, -1]
    c_probes = cells[:, 1:-1]
    c_finite = np.isfinite(cells).all(axis=1)
    c_scale = np.maximum(1.0, np.abs(cells).max(axis=1))
    c_lo = np.minimum(c_va, c_vb)
    c_hi = np.maximum(c_va, c_vb)
    c_escapes = ((c_probes > c_hi[:, None]) | (c_probes < c_lo[:, None])).any(axis=1)
    c_signal = np.abs(c_probes - (0.5 * (c_va + c_vb))[:, None]).max(axis=1)
    c_trigger = c_finite & c_escapes & (c_signal > REFINE_RTOL * c_scale)
    for k in range(n_cells):
        if not c_finite[k]:
            unresolved.append({"lo": float(xgrid[k]), "hi": float(xgrid[k + 1]),
                               "reason": "non-finite curve value in cell"})
        elif c_trigger[k]:
            refine(xgrid[k], xgrid[k + 1], 0, samples=cells[k])
    turns.sort(key=lambda t: t["x"])
    deduped = []
    for t in turns:
        if deduped and abs(t["x"] - deduped[-1]["x"]) <= 1e-7:
            continue  # same turning point found by both scans
        deduped.append(t)
    turns = deduped

    Lm = _lim(f, lim_lo, "L_minus (theta -> 0)")
    Lp = _lim(f, lim_hi, "L_plus (theta -> inf)")
    chk = []
    for L, xc, which in ((Lm, LIM_CHK_LO, "L_minus check (theta -> 0)"),
                         (Lp, LIM_CHK_HI, "L_plus check (theta -> inf)")):
        v = _lim(f, xc, which)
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
            direction = 0  # mixed signs: direction not determined
        pieces.append({"lo": bounds[p], "hi": bounds[p + 1],
                       "a": vals[p], "b": vals[p + 1], "dir": direction})
    # A piece whose direction could not be determined is reported, not
    # silently trusted (finding 1 of the 2026-12-09 review).
    for P in pieces:
        if P["dir"] == 0 and not any(u["lo"] == P["lo"] and u["hi"] == P["hi"]
                                     for u in unresolved):
            unresolved.append({"lo": P["lo"], "hi": P["hi"],
                               "reason": "piece direction undetermined "
                                         "(df zero or mixed on the scan grid)"})
    unresolved.sort(key=lambda u: (u["lo"], u["hi"]))
    return {"f": f, "df": df, "turns": turns, "L_minus": Lm, "L_plus": Lp,
            "limit_check": chk, "pieces": pieces,
            "unresolved": unresolved,
            "df_underflow_count": df_underflow_count,
            # Approach directions are derived from the sampled curve
            # values on the end pieces (see _approach_side), not from
            # the pieces' dir alone: a directionless end piece must not
            # inherit a defaulted direction.
            "approach_minus": _approach_side(f, pieces[0], Lm, xgrid),
            "approach_plus": _approach_side(f, pieces[-1], Lp, xgrid)}


def critical(A):
    """The finite critical values of an analysis: endpoint limits and
    turning-point values.  The failure-set class can only change when the
    tolerance ``R2`` crosses one of these values."""
    c = [A["L_minus"], A["L_plus"]] + [t["value"] for t in A["turns"]]
    return [v for v in c if np.isfinite(v)]


def _piece_range(A, j, P):
    """``(lo_v, hi_v, lo_src, hi_src)``: the extreme values of piece
    ``j`` and where each extreme sits.

    A source is ``("turn", i)`` for the turning point
    ``A["turns"][i]`` or ``("limit", "L_minus" / "L_plus")`` for an
    endpoint limit.  For a directionless piece (finding 1 of the
    2026-12-09 review: never assume it is monotone) the extremes are
    the endpoint range as-is; analyse() has already flagged such a
    piece in ``A["unresolved"]``.  When both endpoints attain the
    same extreme, a turning-point source is preferred, so that a
    borderline extreme can be refined by :func:`separate_borderline`.
    """
    turns = A["turns"]
    left = ("turn", j - 1) if j > 0 else ("limit", "L_minus")
    right = ("turn", j) if j < len(turns) else ("limit", "L_plus")
    if P["dir"] > 0:
        return P["a"], P["b"], left, right
    if P["dir"] < 0:
        return P["b"], P["a"], right, left
    if P["a"] < P["b"]:
        return P["a"], P["b"], left, right
    if P["b"] < P["a"]:
        return P["b"], P["a"], right, left
    src = left if left[0] == "turn" else right
    return P["a"], P["b"], src, src


def _classify_pieces(A, R2, crossings=True):
    """The piece-by-piece core of :func:`classify`, without the
    borderline separation step.  Returns the same dict classify
    returns (including the ``borderline`` list)."""
    f = A["f"]
    parts = []  # per piece: (touch_left, touch_right, crossing x or None)
    borderline = []

    def _note_borderline(j, P, boundary, value, src):
        # A decision is borderline when it would flip if the boundary
        # value moved by EQ_RTOL * max(|value|, |R2|).  The tolerance
        # only ever flags the decision (directive fixes, 2026-12-11);
        # it never makes it -- the branch tests below are strict.
        if not (np.isfinite(value) and np.isfinite(R2)):
            return
        if abs(value - R2) <= EQ_RTOL * max(abs(value), abs(R2)):
            if src[0] == "turn":
                source = {"kind": "turn", "index": src[1]}
            else:
                source = {"kind": "limit", "which": src[1]}
            borderline.append({"piece": j, "lo": P["lo"], "hi": P["hi"],
                               "boundary": boundary,
                               "value": float(value), "R2": float(R2),
                               "gap": float(value - R2),
                               "source": source})

    for j, P in enumerate(A["pieces"]):
        lo_v, hi_v, lo_src, hi_src = _piece_range(A, j, P)
        if R2 >= hi_v:
            # Strict comparison: the piece's maximum is at or below
            # the tolerance, so the piece contributes nothing -- at
            # exact float equality by the boundary convention (the
            # failure set {sigma2 > R2} is open).  Until the
            # 2026-12-11 directive fixes, _eq's EQ_RTOL band decided
            # this branch, silently returning Empty for a peak that
            # clears R2 by less than the tolerance.
            parts.append((False, False, None))
            _note_borderline(j, P, "hi", hi_v, hi_src)
        elif R2 <= lo_v:
            parts.append((True, True, None))
            _note_borderline(j, P, "lo", lo_v, lo_src)
        else:
            _note_borderline(j, P, "hi", hi_v, hi_src)
            _note_borderline(j, P, "lo", lo_v, lo_src)
            xc = None
            if crossings:
                with np.errstate(all="ignore"):
                    if P["dir"] == 0:
                        try:
                            xc = brentq(lambda x: _fin(f(_t(x))) - R2,
                                        P["lo"], P["hi"], xtol=XTOL)
                        except (ValueError, RuntimeError) as exc:
                            raise ValueError(
                                "classify: could not bracket the R2 "
                                f"crossing on the undetermined piece "
                                f"[{P['lo']:g}, {P['hi']:g}] (see "
                                "analyse()'s 'unresolved' list); the "
                                "curve may be discontinuous or non-finite "
                                "there") from exc
                    else:
                        xc = brentq(lambda x: _fin(f(_t(x))) - R2,
                                    P["lo"], P["hi"], xtol=XTOL)
            if P["dir"] > 0:
                touch = (False, True)
            elif P["dir"] < 0:
                touch = (True, False)
            else:
                # Straddle on an undetermined piece: which ends fail is
                # read off the endpoint values themselves, not a
                # presumed direction.  The crossing brentq finds is one
                # crossing; the piece stays flagged unresolved.
                touch = (P["a"] > R2, P["b"] > R2)
            parts.append((touch[0], touch[1], xc))
    comps, cur = [], None
    for j, (tl, tr, xc) in enumerate(parts):
        if tl and cur is not None:
            pass  # continues across the joint
        elif tl or tr:
            cur = {"start": j, "touch_lo": j == 0 and tl,
                   "lo": (A["pieces"][j]["lo"] if tl else xc)}
        if cur is None:
            continue
        # The join test is strict too: the turning point joins the
        # two sides exactly when its value is strictly above R2; at
        # exact float equality the point itself is not in the open
        # failure set and the components stay separate (the boundary
        # convention).  Until the 2026-12-11 directive fixes this
        # also required ``not _eq(turn value, R2)``; the regression
        # test in tests/test_borderline_tolerance.py proves that
        # clause shared the tolerance-decides defect -- with the
        # piece tests strict but the clause kept, a genuine window
        # whose peak clears R2 by less than EQ_RTOL was split into
        # two components.  (The other _eq use, analyse()'s endpoint
        # limit_check, is a consistency flag rather than a
        # classification decision and was left alone deliberately.)
        joins = (tr and j + 1 < len(parts) and parts[j + 1][0]
                 and A["turns"][j]["value"] > R2)
        if not joins:
            cur["touch_hi"] = (j == len(parts) - 1) and tr
            cur["hi"] = A["pieces"][j]["hi"] if tr else xc
            comps.append(cur)
            cur = None
    ell = int(any(c["touch_lo"] for c in comps))
    u = int(any(c["touch_hi"] for c in comps))
    k = sum(1 for c in comps if not c["touch_lo"] and not c["touch_hi"])
    cls = "All" if (len(comps) == 1 and ell and u) else (ell, u, k)
    return {"class": cls, "components": [(c["lo"], c["hi"]) for c in comps],
            "borderline": borderline}


def classify(A, R2, crossings=True):
    """Classify the failure set ``F(R2) = {sigma2 > R2}`` of an analysis.

    Returns ``{"class": cls, "components": [(lo, hi), ...],
    "borderline": [...]}`` where the component endpoints are in
    log10(theta) coordinates and ``cls`` is either the string
    ``"All"`` or a tuple ``(ell, u, k)`` counting components touching
    the left end, the right end, and the bounded interior components.
    Use :func:`name` for the human-readable class.

    The piece decisions use strict float comparisons; exact float
    equality with a piece's maximum means the piece contributes
    nothing, and with its minimum that the piece lies entirely in the
    failure set (the boundary convention for the open failure set).
    A decision that would flip if the deciding boundary value moved
    by ``EQ_RTOL * max(|value|, |R2|)`` is recorded in the result's
    ``borderline`` list -- each entry names the piece index and
    range, the boundary (``"hi"`` / ``"lo"``), the boundary value,
    ``R2``, the signed gap ``value - R2``, and the boundary's source
    (a turning point or an endpoint limit).  The tolerance flags the
    decision; it never makes it (directive fixes, 2026-12-11).
    Borderline entries tied to a turning point are passed to
    :func:`separate_borderline` automatically before returning.
    """
    result = _classify_pieces(A, R2, crossings)
    if any(e["source"]["kind"] == "turn" for e in result["borderline"]):
        separate_borderline(A, R2, result)
    return result


def _refine_turn(A, i):
    """Re-solve turning point ``i`` of ``A``; return its refined value.

    A fresh brentq solve of ``df`` at xtol = 1e-14, bracketed by
    expanding around the scan's abscissa until the derivative
    straddles zero, with ``f`` re-evaluated at the refined root.
    Returns ``None`` when the analysis carries no ``df`` or no
    straddling bracket is found; the caller then leaves the
    borderline flag standing.
    """
    f, df = A["f"], A.get("df")
    if df is None:
        return None
    t = A["turns"][i]
    x0 = t["x"]
    pieces = A["pieces"]
    span = 1.0
    if 0 <= i < len(pieces):
        span = min(span, max(x0 - pieces[i]["lo"], 1e-12))
    if 0 <= i + 1 < len(pieces):
        span = min(span, max(pieces[i + 1]["hi"] - x0, 1e-12))

    def g(x):
        with np.errstate(all="ignore"):
            return _fin(df(_t(x)))

    if g(x0) == 0.0:
        return float(f(_t(x0)))
    h = 0.25 * span
    for _ in range(80):
        a, b = x0 - h, x0 + h
        ga, gb = g(a), g(b)
        if ga == 0.0:
            return float(f(_t(a)))
        if gb == 0.0:
            return float(f(_t(b)))
        if np.isfinite(ga) and np.isfinite(gb) and ga * gb < 0.0:
            try:
                xr = brentq(g, a, b, xtol=1e-14)
            except (ValueError, RuntimeError):
                return None
            return float(f(_t(xr)))
        h *= 4.0
        if h > 8.0:
            break
    return None


def separate_borderline(A, R2, result):
    """Try to separate the borderline decisions in a classify result.

    For each borderline entry tied to a turning point, the turning
    value is recomputed by :func:`_refine_turn` and stored as the
    entry's ``refined_value``.  If the refined value differs from
    ``R2`` by more than the ``EQ_RTOL`` band, the entry gains
    ``separated: True``; otherwise ``separated: False`` and the flag
    stands -- the refined solve could not separate the peak from the
    threshold, so the decision stays reported as borderline.  When a
    separated refined value changes the decision of its piece, the
    classification is recomputed with the refined turning value in
    place (the recomputation uses crossings, matching classify's
    default) and the entry is marked ``decision_changed: True``.

    Endpoint-limit borderlines are not attempted: a limit is the
    value of ``f`` at the scan's asymptotic probes, not the root of a
    local equation, so there is nothing to re-solve; those entries
    stay flagged, with ``separated: False`` and a note.  The same
    applies when the analysis carries no ``df`` (for example a
    certified analysis built by :mod:`kfclass.interval`).  The
    function is conservative throughout: when in doubt, the flag
    stays.
    """
    entries = result.get("borderline") or []
    patched = None  # working copy of A with refined turning values
    for e in entries:
        src = e.get("source") or {}
        if src.get("kind") != "turn":
            e["separated"] = False
            e["note"] = ("endpoint-limit borderline: a limit has no "
                         "local solve to refine; flag stands")
            continue
        i = src["index"]
        refined = _refine_turn(patched if patched is not None else A, i)
        if refined is None:
            e["separated"] = False
            e["note"] = ("turning point could not be re-solved (no "
                         "df, or no straddling bracket); flag stands")
            continue
        e["refined_value"] = refined
        band = EQ_RTOL * max(abs(refined), abs(R2))
        e["separated"] = bool(abs(refined - R2) > band)
        if not e["separated"]:
            continue
        scan_value = e["value"]
        if e["boundary"] == "hi":
            changed = (R2 >= refined) != (R2 >= scan_value)
        else:
            changed = (R2 <= refined) != (R2 <= scan_value)
        if not changed:
            continue
        if patched is None:
            patched = dict(A)
            patched["turns"] = [dict(t) for t in A["turns"]]
            patched["pieces"] = [dict(p) for p in A["pieces"]]
        patched["turns"][i]["value"] = refined
        # Piece p's "b" and piece p+1's "a" are both turns[p]'s value.
        if 0 <= i < len(patched["pieces"]):
            patched["pieces"][i]["b"] = refined
        if 0 <= i + 1 < len(patched["pieces"]):
            patched["pieces"][i + 1]["a"] = refined
        new = _classify_pieces(patched, R2, crossings=True)
        result["class"] = new["class"]
        result["components"] = new["components"]
        e["decision_changed"] = True
    return result


NAMES = {(0, 0, 0): "Empty", (1, 0, 0): "lower ray", (0, 1, 0): "upper ray",
         (1, 1, 0): "two rays", (0, 0, 1): "window", "All": "All"}


def name(cls):
    """Human-readable name of a class returned by :func:`classify`."""
    if cls in NAMES:
        return NAMES[cls]
    ell, u, k = cls
    return f"multi-window ({k})" if ell + u == 0 else f"mixed {cls}"
