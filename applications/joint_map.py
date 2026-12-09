"""EXPLORATION -- joint two-parameter class maps of the scalar families.

This module is exploration, not thesis content.  The thesis (Holder
2026) is a *scalar* theory: its classification (Theorem 2.2) covers
one-parameter sweeps, and nothing in it speaks about two-parameter
families, joint maps, or multivariate filters.  What is built here is
only a bookkeeping device on top of the existing scalar machinery:
each cell of a map is one ordinary scalar sweep, built by an existing
``kfclass.core`` constructor, analysed by ``analyse`` and classified
by ``classify`` at one fixed tolerance ``R2``.  A map therefore shows
*where in a two-parameter plane the scalar classes sit*; it proves
nothing, and any structure visible in it is a computed observation at
grid resolution, not a theorem.

Contents:

* ``class_grid`` -- the generic map builder.  ``build(u, v)`` returns
  the ``(f, df)`` pair of a scalar sweep; the map evaluates it on a
  grid over ``(log10 u, log10 v)`` and records the class code and the
  signature components ``(ell, u_, k)`` of every cell.
* ``precision_map`` -- ``precision_sweep`` over ``(Pi0, c)``.
* ``hill_precision_map`` / ``hill_precision_maps`` --
  ``hill_precision_sweep`` over ``(Pi0, c)``, one map per Hill
  exponent ``n``.
* ``relay_surface`` -- the raw two-parameter surface
  ``sigma2(G, Pi)`` itself, with its superlevel (failure) mask at
  ``R2``; ``relay_column_edges`` extracts the failure-region boundary
  along a fixed-``Pi`` column by a direct scan of ``sigma2`` (an
  independent path from ``analyse``/``classify``, used by the tests
  as a cross-check); ``optimal_envelope`` returns the optimal-gain
  curve ``G*(Pi)`` and the envelope values ``sigma_*^2(Pi)`` as data.
* ``ordering_probe`` -- a numerical *consistency check* of the
  ordering predictions of thesis sections 7.1-7.2.  See its
  docstring for exactly what it does and does not check.

Class codes used in the maps (the full signature is always kept
alongside, so the code is only a summary)::

    0 Empty        1 lower ray    2 upper ray    3 two rays
    4 window       5 All          6 other (mixed / multi-window;
                                     see the ell/up/k arrays)
"""

import numpy as np
from scipy.optimize import brentq

from kfclass.core import (
    C,
    LAM,
    SIG,
    analyse,
    classify,
    g_star,
    hill_precision_sweep,
    name,
    precision_sweep,
    sigma2,
)
from applications.correlated_noise import p_matched_power, p_matched_variance

CODE_EMPTY, CODE_LOWER, CODE_UPPER, CODE_TWO_RAYS, CODE_WINDOW, \
    CODE_ALL, CODE_OTHER = range(7)

CODE_NAMES = {CODE_EMPTY: "Empty", CODE_LOWER: "lower ray",
              CODE_UPPER: "upper ray", CODE_TWO_RAYS: "two rays",
              CODE_WINDOW: "window", CODE_ALL: "All",
              CODE_OTHER: "other (mixed/multi-window)"}

_NAMED = {(0, 0, 0): CODE_EMPTY, (1, 0, 0): CODE_LOWER,
          (0, 1, 0): CODE_UPPER, (1, 1, 0): CODE_TWO_RAYS,
          (0, 0, 1): CODE_WINDOW}


def _code_of(cls):
    """Map a ``classify`` class to (code, ell, up, k, is_all)."""
    if cls == "All":
        return CODE_ALL, 1, 1, 0, True
    ell, up, k = cls
    return _NAMED.get(cls, CODE_OTHER), ell, up, k, False


def class_grid(build, u_values, v_values, R2, analyse_kwargs=None):
    """Evaluate a two-parameter grid of scalar failure-set classes.

    ``build(u, v)`` must return the ``(f, df)`` pair of a scalar
    sweep (as the ``kfclass.core`` constructors do).  For every grid
    point the sweep is analysed and classified at the fixed
    tolerance ``R2``.  ``u_values`` / ``v_values`` are the parameter
    values themselves (positive); the map axes are their log10.

    Returns a dict with the parameter arrays ``u`` / ``v``, their
    logs ``log_u`` / ``log_v``, ``R2``, and arrays of shape
    ``(len(v), len(u))`` (rows are ``v``, columns are ``u``):
    ``code`` (see the module docstring), the signature components
    ``ell`` / ``up`` / ``k``, the boolean ``is_all``, and ``names``,
    the human-readable class names from ``kfclass.core.name``.
    """
    kw = dict(analyse_kwargs or {})
    u = np.asarray(u_values, dtype=float)
    v = np.asarray(v_values, dtype=float)
    shape = (len(v), len(u))
    code = np.zeros(shape, dtype=int)
    ell = np.zeros(shape, dtype=int)
    up = np.zeros(shape, dtype=int)
    karr = np.zeros(shape, dtype=int)
    is_all = np.zeros(shape, dtype=bool)
    names = np.empty(shape, dtype=object)
    for j, vv in enumerate(v):
        for i, uu in enumerate(u):
            f, df = build(float(uu), float(vv))
            A = analyse(f, df, **kw)
            cls = classify(A, R2)["class"]
            cd, e, p, k, al = _code_of(cls)
            code[j, i], ell[j, i], up[j, i], karr[j, i] = cd, e, p, k
            is_all[j, i] = al
            names[j, i] = name(cls)
    return {"u": u, "v": v, "log_u": np.log10(u), "log_v": np.log10(v),
            "R2": float(R2), "code": code, "ell": ell, "up": up, "k": karr,
            "is_all": is_all, "names": names}


# ------------------------------------------------------------ the maps

def precision_map(R2=0.0105, Pi0_values=None, c_values=None, **kw):
    """Class map of ``precision_sweep`` over ``(Pi0, c)`` at ``R2``.

    Rows are ``c``, columns are ``Pi0``.  The defaults place the grid
    across the window-onset boundary ``kappa = c / (F * Pi0) = 2`` of
    Proposition 5.8 (``F = SIG / LAM = 0.01`` at the defaults).
    """
    if Pi0_values is None:
        Pi0_values = np.logspace(-1, 2, 13)
    if c_values is None:
        c_values = np.logspace(-1, 1, 9)
    return class_grid(lambda Pi0, c: precision_sweep(Pi0, c),
                      Pi0_values, c_values, R2, **kw)


def hill_precision_map(n=2, R2=0.0099, Pi0_values=None, c_values=None,
                       **kw):
    """Class map of ``hill_precision_sweep`` over ``(Pi0, c)``.

    One map per Hill exponent ``n`` (the constructor's ``n`` enters
    through the gain's power, and the maps for different ``n`` are
    separate objects).  Rows are ``c``, columns are ``Pi0``.  The
    default ``Pi0`` grid contains 20 and 28, the two parameter values
    whose tolerance bands Proposition 5.13 prints.
    """
    if Pi0_values is None:
        Pi0_values = [1.0, 2.0, 5.0, 10.0, 20.0, 28.0, 50.0, 100.0]
    if c_values is None:
        c_values = [0.5, 1.0, 2.0]
    return class_grid(lambda Pi0, c: hill_precision_sweep(Pi0, n, c),
                      Pi0_values, c_values, R2, **kw)


def hill_precision_maps(ns=(1, 2, 3), **kw):
    """A dict ``{n: hill_precision_map(n, **kw)}``."""
    return {n: hill_precision_map(n, **kw) for n in ns}


# ------------------------------------------------------- relay surface

def relay_surface(R2, G_values=None, Pi_values=None, lam=LAM, sig=SIG):
    """The surface ``sigma2(G, Pi)`` and its failure mask at ``R2``.

    The failure region is the superlevel set ``{sigma2 > R2}`` in the
    ``(log10 G, log10 Pi)`` plane.  Returns the parameter arrays,
    their logs, the ``values`` array of shape
    ``(len(Pi), len(G))`` (rows are ``Pi``, columns are ``G``), the
    boolean ``fail`` mask, and ``R2``.  This is the raw surface, not
    a classification: no ``analyse`` is involved.
    """
    if G_values is None:
        G_values = np.logspace(-3, 3, 121)
    if Pi_values is None:
        Pi_values = np.logspace(-2, 4, 61)
    G = np.asarray(G_values, dtype=float)
    Pi = np.asarray(Pi_values, dtype=float)
    vals = sigma2(G[None, :], Pi[:, None], lam, sig)
    return {"G": G, "Pi": Pi, "log_G": np.log10(G),
            "log_Pi": np.log10(Pi), "values": np.asarray(vals, dtype=float),
            "fail": np.asarray(vals > R2), "R2": float(R2)}


def relay_column_edges(Pi, R2, lam=LAM, sig=SIG, grid_lo=-60.0,
                       grid_hi=60.0, ppd=20):
    """Crossings of ``sigma2(G, Pi) = R2`` in ``log10 G``, at fixed Pi.

    A direct scan of ``sigma2`` on a log grid plus ``brentq``
    refinement -- deliberately *not* routed through
    ``analyse``/``classify``, so the tests can use it as an
    independent extraction of the same boundary.  Returns the sorted
    list of crossing positions (empty if the column never crosses,
    e.g. the whole column fails or the whole column passes).
    """
    xs = np.linspace(grid_lo, grid_hi, int(round((grid_hi - grid_lo) * ppd)) + 1)
    with np.errstate(all="ignore"):
        ys = np.asarray(sigma2(10.0 ** xs, Pi, lam, sig), dtype=float) - R2
    edges = []
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        if ya == 0.0:
            edges.append(float(a))
        elif ya * yb < 0:
            edges.append(float(brentq(
                lambda x: float(sigma2(10.0 ** x, Pi, lam, sig)) - R2,
                a, b, xtol=1e-12)))
    return edges


def optimal_envelope(Pi_values, lam=LAM, sig=SIG):
    """The optimal-gain curve and the envelope values, as data.

    Returns a dict with ``Pi``, ``G_star`` (``g_star(Pi)``) and
    ``sigma_star2`` (``sigma2(G_star, Pi)``: the optimal steady-state
    error at each ``Pi``, thesis Proposition 3.5).  No plotting: the
    arrays are the deliverable, to be overlaid on the relay surface
    by whoever renders it.
    """
    Pi = np.asarray(Pi_values, dtype=float)
    Gs = g_star(Pi, lam, sig)
    return {"Pi": Pi, "G_star": np.asarray(Gs, dtype=float),
            "sigma_star2": np.asarray(sigma2(Gs, Pi, lam, sig), dtype=float)}


# ------------------------------------------------- ordering probe (7.1-7.2)

def _nonincreasing(vals, rtol=1e-9):
    """True if ``vals`` is non-increasing up to a relative tolerance."""
    vals = np.asarray(vals, dtype=float)
    tol = rtol * np.maximum(1.0, np.abs(vals[:-1]))
    return bool(np.all(np.diff(vals) <= tol))


def ordering_probe(taus=None, Pis=None):
    """Numerical consistency check of the thesis 7.1-7.2 orderings.

    Thesis Proposition 7.7 names three families whose causal-garbling
    status is *explicit* in the text (the equivalence of the causal
    order with spectral dominance is Theorem 7.6; the monotonicity it
    implies is Theorem 7.2):

    * (a) precision: the noise spectrum ``S = 1 / Pi`` decreases in
      ``Pi``, so the family is ordered and the optimal error
      ``sigma_*^2(Pi)`` must be non-increasing in ``Pi``;
    * (b) matched zero-frequency power (section 6.1):
      ``S_tau(omega) = (1 / Pi) / (1 + tau^2 omega^2)`` decreases in
      ``tau`` at every ``omega``, so the family is ordered and the
      optimal error ``p_matched_power(tau)`` must be non-increasing
      in ``tau`` (this is the ordering behind Theorem 6.6);
    * (c) matched variance (section 6.2): the spectra cross, so by
      Theorem 7.6 *no* two values are ordered by any garbling.
      Theorem 7.2 then makes no monotonicity prediction, and indeed
      ``p_matched_variance(tau)`` is not monotone -- it humps, which
      is exactly why this family can window while Corollary 7.3
      forbids windows along ordered sweeps.  (Monotonicity here
      would not have refuted (c): by Proposition 7.13 an ordering is
      sufficient, not necessary.)

    This probe checks exactly those three predictions on the scalar
    optimal-error curves.  It is a *consistency check*, not a test
    of Theorem 7.6: no garbling is constructed, no spectra are
    compared, and nothing about channels beyond these scalar curves
    is touched.  Because cases (a) and (b) are explicit in the
    thesis text, the full probe is implemented; the weaker fallback
    of checking precision monotonicity alone was not needed.

    Returns a dict keyed by family name; each entry has the sampled
    parameter values, the optimal errors, whether the thesis orders
    the family, the observed monotonicity, and whether the two are
    consistent.
    """
    if taus is None:
        taus = np.logspace(-3, 3, 49)
    if Pis is None:
        Pis = np.logspace(-2, 4, 49)
    taus = np.asarray(taus, dtype=float)
    Pis = np.asarray(Pis, dtype=float)

    env = optimal_envelope(Pis)
    prec_vals = env["sigma_star2"]
    prec_mono = _nonincreasing(prec_vals)

    mp_vals = np.asarray(p_matched_power(taus), dtype=float)
    mp_mono = _nonincreasing(mp_vals)

    mv_vals = np.asarray(p_matched_variance(taus, Sig=0.01, v=0.05),
                         dtype=float)
    mv_mono = _nonincreasing(mv_vals)
    mv_hump = bool(mv_vals.max() > mv_vals[0] and mv_vals.max() > mv_vals[-1])

    return {
        "precision": {
            "parameter": "Pi", "values": Pis, "errors": prec_vals,
            "ordered_per_thesis": True,
            "thesis_reference": "Proposition 7.7(a)",
            "monotone_nonincreasing": prec_mono,
            "consistent": prec_mono,
        },
        "matched_power": {
            "parameter": "tau", "values": taus, "errors": mp_vals,
            "ordered_per_thesis": True,
            "thesis_reference": "Proposition 7.7(b) (behind Theorem 6.6)",
            "monotone_nonincreasing": mp_mono,
            "consistent": mp_mono,
        },
        "matched_variance": {
            "parameter": "tau", "values": taus, "errors": mv_vals,
            "ordered_per_thesis": False,
            "thesis_reference": "Proposition 7.7(c)",
            "monotone_nonincreasing": mv_mono,
            "hump": mv_hump,
            # No ordering -> no monotonicity prediction; consistency
            # is the observed failure of monotonicity together with
            # the hump (a monotone curve would also be consistent
            # with (c), by Proposition 7.13 -- it just is not what
            # this family does).
            "consistent": (not mv_mono) and mv_hump,
        },
    }
