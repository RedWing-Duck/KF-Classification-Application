"""Regression tests for the two residuals from DarkSnail's HEAD
re-run (verdict at HEAD 4646a25, sections 2(b), 2(d) and 4), plus the
performance regression that re-run measured.

Residual 1 -- finding 4, sub-claim (ii), verified with exact
parameters supplied in the re-run: ``lower_ray_edge_matched_power``
probed ``p_matched_power(1e-12)`` as a proxy for the tau -> 0 limit
P(0+).  At large ``lam`` the probe point sits at dimensionless
t = lam * 1e-12, already far along the decayed curve, so tolerances
the curve does cross near tau = 0 falsely returned ``None``.  Both
reproducers below hold F = Sig/lam = 0.01 and nu = 2*Sig*Pi/lam^2
= 0.02 fixed, so the true P(0+) = F * 2/(1 + sqrt(1 + nu))
= 9.950494e-3 is independent of lam.

Residual 2 -- the narrow-window witness of finding 2, shifted
off-midpoint: the bump at x0 = 0.0125 (cell midpoint of [0, 0.025])
was found by the Phase 1 refinement, but the same bump at x0 = 0.005
inside the same cell returned turns=[], class Empty, unresolved=0 --
silent -- because the refinement trigger sampled only the cell
midpoint, where the shifted bump contributes ~4e-5, inside the
endpoint range.  The trigger now samples the quarter points.

Residual 3 -- performance: the Phase 1 suspicious-cell scan looped
scalar f evaluations over all 4,800 cells (~161 ms for
analyse(prior_sweep(60)) on the machine used here, vs ~3 ms for the
pre-refinement code on the re-run's machine).  The escape samples are
now evaluated in one vectorised call when f accepts array input,
with a scalar-loop fallback; median-of-5 on that machine after the
fix: ~10.7 ms.  The test below pins the mechanism (a single large
array call), not a wall-clock bound.
"""

import math

import numpy as np
from scipy.optimize import brentq

from applications.correlated_noise import (
    lower_ray_edge_matched_power,
    p_matched_power,
)
from kfclass import core


# ---------------------------------------------------------- residual 1

def _true_p0(Sig, Pi, lam):
    F = Sig / lam
    nu = 2.0 * Sig * Pi / lam ** 2
    return F * 2.0 / (1.0 + math.sqrt(1.0 + nu))


def _independent_edge(R2, lam, Sig, Pi):
    """Edge from a fine log-space bracket, computed independently of
    the implementation's own bracket construction."""
    g = lambda u: float(p_matched_power(10.0 ** u, lam, Sig, Pi)) - R2
    return 10.0 ** brentq(g, -30.0, 5.0, xtol=1e-13)


def test_finding4_large_lam_reproducer_1e12():
    R2, lam, Sig, Pi = 0.0099, 1e12, 1e10, 1e12
    assert _true_p0(Sig, Pi, lam) > R2  # the curve does cross R2
    edge = lower_ray_edge_matched_power(R2, lam=lam, Sig=Sig, Pi=Pi)
    assert edge is not None and np.isfinite(edge)
    assert abs(float(p_matched_power(edge, lam, Sig, Pi)) - R2) < 1e-9
    ref = _independent_edge(R2, lam, Sig, Pi)
    assert abs(edge / ref - 1.0) < 1e-6


def test_finding4_large_lam_reproducer_1e14():
    R2, lam, Sig, Pi = 0.005, 1e14, 1e12, 1e14
    assert _true_p0(Sig, Pi, lam) > R2
    edge = lower_ray_edge_matched_power(R2, lam=lam, Sig=Sig, Pi=Pi)
    assert edge is not None and np.isfinite(edge)
    # The re-run's externally computed edge is tau* ~= 1.72e-13, below
    # the old code's 1e-12 probe point.
    assert abs(edge / 1.72e-13 - 1.0) < 0.01
    assert abs(float(p_matched_power(edge, lam, Sig, Pi)) - R2) < 1e-9
    ref = _independent_edge(R2, lam, Sig, Pi)
    assert abs(edge / ref - 1.0) < 1e-6


def test_finding4_default_edges_unchanged():
    # Previously correct cases (recorded before the fix): the start
    # value at lam = 1 is the same analytic limit the old probe
    # approximated, and the edges must not move.
    edge = lower_ray_edge_matched_power(0.001)
    assert abs(edge / 116.4990774876346 - 1.0) < 1e-12
    edge = lower_ray_edge_matched_power(0.0075)
    assert abs(edge / 7.855237904723578 - 1.0) < 1e-9
    assert abs(float(p_matched_power(edge)) - 0.0075) < 1e-9


def test_finding4_none_only_above_true_limit():
    # Above the true P(0+) there is still nothing to fail.
    assert lower_ray_edge_matched_power(0.02) is None
    assert lower_ray_edge_matched_power(
        0.00996, lam=1e12, Sig=1e10, Pi=1e12) is None
    # Just below the true limit at the same parameters, an edge
    # exists (and sits far below the old 1e-12 probe).
    edge = lower_ray_edge_matched_power(
        0.00995, lam=1e12, Sig=1e10, Pi=1e12)
    assert edge is not None and 0.0 < edge < 1e-12
    assert abs(float(p_matched_power(edge, 1e12, 1e10, 1e12)) - 0.00995) < 1e-9


# ---------------------------------------------------------- residual 2

def _witness(x0, scalar_f=False):
    """The narrow-window witness shape of bridges/
    generate_reference_vectors.py (logistic background + Gaussian
    bump of width 0.003 dex), with the bump centred at ``x0``.  With
    ``scalar_f`` the curve ``f`` is scalar-only (math module; raises
    on array input) while ``df`` stays vectorised, exercising the
    escape scan's scalar fallback for ``f``."""
    if scalar_f:
        def f(th):
            x = math.log10(float(th))
            sigm = 0.005 / (1.0 + math.exp(-0.5 * x))
            bump = 0.02 * math.exp(-((x - x0) / 0.003) ** 2)
            return 0.005 + sigm + bump

        def df(th):
            x = np.log10(th)
            with np.errstate(over="ignore", under="ignore"):
                ex = np.exp(-0.5 * x)
                s = 1.0 / (1.0 + ex)
                dsigm_dx = 0.005 * 0.5 * s * (1.0 - s)
                u = (x - x0) / 0.003
                dbump_dx = 0.02 * (-2.0 * u / 0.003) * np.exp(-u * u)
            return (dsigm_dx + dbump_dx) / (th * math.log(10.0))
    else:
        def f(th):
            x = np.log10(th)
            with np.errstate(over="ignore", under="ignore"):
                sigm = 0.005 / (1.0 + np.exp(-0.5 * x))
                bump = 0.02 * np.exp(-((x - x0) / 0.003) ** 2)
            return 0.005 + sigm + bump

        def df(th):
            x = np.log10(th)
            with np.errstate(over="ignore", under="ignore"):
                ex = np.exp(-0.5 * x)
                s = 1.0 / (1.0 + ex)
                dsigm_dx = 0.005 * 0.5 * s * (1.0 - s)
                u = (x - x0) / 0.003
                dbump_dx = 0.02 * (-2.0 * u / 0.003) * np.exp(-u * u)
            return (dsigm_dx + dbump_dx) / (th * math.log(10.0))
    return f, df


def test_narrow_window_off_midpoint_witness():
    # x0 = 0.005 sits inside cell [0, 0.025], off its midpoint; the
    # midpoint-only trigger missed it silently (turns=[], Empty,
    # unresolved=0).  The quarter-point trigger must find it.
    f, df = _witness(0.005)
    A = core.analyse(f, df)
    kinds = [(t["kind"], t["x"]) for t in A["turns"]]
    assert any(k == "max" and abs(x - 0.005) < 0.001 for k, x in kinds)
    assert any(k == "min" for k, x in kinds)
    result = core.classify(A, 0.015)
    assert core.name(result["class"]) == "window"
    (lo, hi), = result["components"]
    assert lo < 0.005 < hi


def test_narrow_window_midpoint_witness_unchanged():
    # The original witness (x0 = 0.0125) and its recorded components
    # must not move.
    f, df = _witness(0.0125)
    A = core.analyse(f, df)
    result = core.classify(A, 0.015)
    assert core.name(result["class"]) == "window"
    (lo, hi), = result["components"]
    assert abs(lo - 0.009527692500558217) < 1e-9
    assert abs(hi - 0.015473058274071886) < 1e-9


def test_narrow_window_witness_scalar_fallback():
    # A scalar-only f (math module; raises on array input) takes the
    # escape scan's fallback path and must give the same
    # classification.
    f, df = _witness(0.005, scalar_f=True)
    A = core.analyse(f, df)
    result = core.classify(A, 0.015)
    assert core.name(result["class"]) == "window"


# ---------------------------------------------------------- residual 3

def test_escape_scan_is_one_vectorised_call():
    # The quarter-point escape samples for all 4,800 cells are
    # evaluated as one array of 19,201 points when f is vectorised,
    # not as ~19,200 scalar calls.
    f0, df0 = core.prior_sweep(60)
    seen_lengths = []

    def f(th):
        seen_lengths.append(int(np.size(th)))
        return f0(th)

    core.analyse(f, df0)
    assert max(seen_lengths) == 4 * 4800 + 1
