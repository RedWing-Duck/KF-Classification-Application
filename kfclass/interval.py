"""Interval arithmetic with outward rounding, and a certified
turning-point scan for the sweep families of :mod:`kfclass.core`.

The design, sources, and scope decisions are written up in
``audits/INTERVAL-CERTIFICATION.md``.  In short: the float scan of
:func:`kfclass.core.analyse` samples the derivative's sign on a
grid, so it can step over a narrow window and it can say nothing
rigorous about regions where the derivative underflows.  This
module evaluates an *interval extension* of each supported family's
derivative instead: if the enclosure over a cell does not contain
0, the cell is **certified empty** of turning points (the
exclusion test); cells that cannot be decided are bisected, and
whatever is still undecided at the minimum width is reported —
as part of a turning-point enclosure when it sits between
certified cells of opposite sign, otherwise in ``unresolved`` —
never silently dropped, never certified.

Guarantee, stated exactly (the same wording as the audit note):
for a supported family, the certified scan's turning-point list is
complete **within the scanned log range** ``[grid_lo, grid_hi]`` —
every region reported certified empty provably contains no turning
point, and every turning point in the range lies in a returned
turning-point enclosure or in a region reported unresolved.  The
guarantee is conditional on the interval derivative
implementations here being correct interval extensions of the
closed-form derivatives the float code evaluates, and on libm's
``exp`` / ``pow`` / ``log10`` / ``tanh`` meeting the ulp error
bounds assumed by the widening steps below (see the audit note).
The endpoint limits ``L_minus`` / ``L_plus`` are **not**
certified: in the analysis dict returned by
:func:`analyse_certified` they are the asymptotic float
evaluations of :mod:`kfclass.core`, exactly as in
:func:`kfclass.core.analyse`.  No certification is claimed for
families or regions the scan returns as unresolved.
"""

import math

import numpy as np

from . import core

__all__ = [
    "Interval",
    "CERTIFIED_FAMILIES",
    "UNDERFLOW_FLOOR",
    "certified_sweep",
    "certified_scan",
    "analyse_certified",
]

_INF = math.inf


# ------------------------------------------------------------ outward steps
def _dn(v, n=1):
    """``v`` stepped ``n`` ulps toward -inf (an overflowed +inf steps
    back to the largest finite float, which is a valid lower bound)."""
    for _ in range(n):
        v = math.nextafter(v, -_INF)
    return v


def _up(v, n=1):
    """``v`` stepped ``n`` ulps toward +inf."""
    for _ in range(n):
        v = math.nextafter(v, _INF)
    return v


class Interval:
    """A closed interval ``[lo, hi]`` of binary64 floats (endpoints
    may be infinite).  Every operation computes in round-to-nearest
    and widens outward with :func:`math.nextafter`, so the result
    is guaranteed to contain the exact result of the operation on
    the operands' exact values, under the libm assumptions stated
    in the module docstring.

    One widening subtlety matters for the certified scan: when an
    operation's exact endpoint is known to lie on one side of 0
    (e.g. the maximum of products that are all <= 0), an endpoint
    that rounds to exactly ``0.0`` is *kept* at ``0.0`` instead of
    being stepped across zero.  Stepping ``-0.0`` up to the
    smallest positive subnormal would still be a valid enclosure,
    but it would make every underflowed derivative enclosure
    straddle 0 in a way no amount of bisection can remove, hiding
    the (detectable) fact that the enclosure only *touches* 0.
    The scan's underflow rule keys on the exact ``0.0`` endpoint
    this preserves.  A NaN produced anywhere collapses the result
    to the whole line: conservative, certifies nothing."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        lo = float(lo)
        hi = float(hi)
        if math.isnan(lo) or math.isnan(hi):
            lo, hi = -_INF, _INF
        if lo > hi:
            raise ValueError(f"empty interval [{lo}, {hi}]")
        self.lo = lo
        self.hi = hi

    # -- constructors / accessors -------------------------------------
    @staticmethod
    def point(v):
        return Interval(v)

    @staticmethod
    def whole():
        return Interval(-_INF, _INF)

    @staticmethod
    def _coerce(v):
        return v if isinstance(v, Interval) else Interval(v)

    def width(self):
        return self.hi - self.lo

    def mid(self):
        return self.lo + 0.5 * (self.hi - self.lo)

    def contains_zero(self):
        return self.lo <= 0.0 <= self.hi

    def __repr__(self):
        return f"Interval({self.lo!r}, {self.hi!r})"

    def __eq__(self, other):
        return (isinstance(other, Interval)
                and self.lo == other.lo and self.hi == other.hi)

    # -- arithmetic ----------------------------------------------------
    def __add__(self, other):
        o = Interval._coerce(other)
        lo_raw = self.lo + o.lo
        hi_raw = self.hi + o.hi
        lo = (lo_raw if lo_raw == 0.0 and self.lo >= 0.0 and o.lo >= 0.0
              else _dn(lo_raw))
        hi = (hi_raw if hi_raw == 0.0 and self.hi <= 0.0 and o.hi <= 0.0
              else _up(hi_raw))
        return Interval(lo, hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        o = Interval._coerce(other)
        lo_raw = self.lo - o.hi
        hi_raw = self.hi - o.lo
        lo = (lo_raw if lo_raw == 0.0 and self.lo >= 0.0 and o.hi <= 0.0
              else _dn(lo_raw))
        hi = (hi_raw if hi_raw == 0.0 and self.hi <= 0.0 and o.lo >= 0.0
              else _up(hi_raw))
        return Interval(lo, hi)

    def __rsub__(self, other):
        return Interval._coerce(other) - self

    def __mul__(self, other):
        o = Interval._coerce(other)
        ps = (self.lo * o.lo, self.lo * o.hi,
              self.hi * o.lo, self.hi * o.hi)
        if any(math.isnan(p) for p in ps):
            return Interval.whole()
        lo_raw, hi_raw = min(ps), max(ps)
        # Rounding never changes a product's sign (an underflowed
        # product is a signed zero of the exact sign), so the float
        # products' signs determine the exact products' signs.
        lo = (lo_raw if lo_raw == 0.0 and all(p >= 0.0 for p in ps)
              else _dn(lo_raw))
        hi = (hi_raw if hi_raw == 0.0 and all(p <= 0.0 for p in ps)
              else _up(hi_raw))
        return Interval(lo, hi)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = Interval._coerce(other)
        if o.contains_zero():
            # Plain (non-extended) interval division: the whole line
            # is a valid enclosure and certifies nothing.
            return Interval.whole()
        rec_lo_raw = 1.0 / o.hi
        rec_hi_raw = 1.0 / o.lo
        rec_lo = (rec_lo_raw if rec_lo_raw == 0.0 and o.hi > 0.0
                  else _dn(rec_lo_raw))
        rec_hi = (rec_hi_raw if rec_hi_raw == 0.0 and o.lo < 0.0
                  else _up(rec_hi_raw))
        return self * Interval(rec_lo, rec_hi)

    def __rtruediv__(self, other):
        return Interval._coerce(other) / self

    # -- elementary functions ------------------------------------------
    def sqr(self):
        """``self**2``, tighter than ``self * self`` (no dependency)."""
        if self.contains_zero():
            return Interval(0.0, _up(max(self.lo * self.lo,
                                         self.hi * self.hi)))
        a, b = self.lo * self.lo, self.hi * self.hi
        lo_raw = min(a, b)
        # A square is >= 0, so a lower end rounding to 0.0 stays 0.0.
        lo = lo_raw if lo_raw == 0.0 else _dn(lo_raw)
        return Interval(lo, _up(max(a, b)))

    def sqrt(self):
        if self.hi < 0.0:
            raise ValueError("sqrt of a negative interval")
        lo_raw = math.sqrt(max(self.lo, 0.0))
        lo = lo_raw if lo_raw == 0.0 else _dn(lo_raw)
        return Interval(lo, _up(math.sqrt(max(self.hi, 0.0))))

    def exp(self):
        # libm exp is assumed accurate to <= 1 ulp; widen by 2.
        # exp > 0, so the lower end is clamped at 0 (also what makes
        # a deep underflow show up as an exact 0.0 endpoint, which
        # the scan reports instead of hiding).
        lo = _dn(math.exp(self.lo), 2) if self.lo > -745.0 else 0.0
        hi = _up(math.exp(self.hi), 2) if self.hi < 709.0 else _INF
        return Interval(max(lo, 0.0), hi)

    def tanh(self):
        # Monotone; libm tanh widened by 4 ulps and clamped to the
        # mathematical range (-1, 1).  A zero endpoint keeps its
        # known sign side, as in the arithmetic operations.
        lo_raw = math.tanh(self.lo)
        hi_raw = math.tanh(self.hi)
        lo = (lo_raw if lo_raw == 0.0 and self.lo >= 0.0
              else _dn(lo_raw, 4))
        hi = (hi_raw if hi_raw == 0.0 and self.hi <= 0.0
              else _up(hi_raw, 4))
        return Interval(max(lo, -1.0), min(hi, 1.0))

    def pow10(self):
        """``10**self`` (monotone); libm pow widened by 2 ulps.
        The lower end of an underflowed power stays exactly 0.0
        (10**x > 0), never a negative subnormal."""
        lo_raw = 10.0 ** self.lo
        lo = lo_raw if lo_raw == 0.0 else _dn(lo_raw, 2)
        return Interval(lo, _up(10.0 ** self.hi, 2))

    def log10(self):
        if self.lo <= 0.0:
            raise ValueError("log10 of a non-positive interval")
        return Interval(_dn(math.log10(self.lo), 2),
                        _up(math.log10(self.hi), 2))


def _pt(v):
    return Interval.point(v)


# ------------------------------------------------- interval model pieces
def _dsigma2_dG_iv(G, Pi, lam, sig):
    """Interval extension of :func:`kfclass.core.dsigma2_dG`.

    Mirrors the float expression term by term:
    ``(G**2 + 2*lam*G - 2*sig*Pi) / (2*Pi*(lam + G)**2)``.
    ``G`` and ``Pi`` are Intervals (Pi is a point except in the
    precision families, where the swept variable occurs in it).
    """
    num = G.sqr() + (2.0 * lam) * G - (2.0 * sig) * Pi
    den = (2.0 * Pi) * (lam + G).sqr()
    return num / den


def _sech2_iv(z):
    """Interval ``sech(z)**2 = 4 s / (1 + s)**2`` with ``s = exp(-2z)``,
    for ``z >= 0`` (the tanh family's argument ``Pi/theta`` is
    positive).  This form never overflows; for ``z >~ 372`` the
    factor ``s`` underflows and the enclosure acquires an exact
    ``0.0`` lower endpoint — the representational limit the scan
    reports as unresolved, exactly as it should."""
    s = (-2.0 * z).exp()
    return (4.0 * s) / (1.0 + s).sqr()


# ------------------------------------------------------- family builders
# Each builder returns (f, df, df_interval): the float pair from
# kfclass.core (unmodified) and an interval extension of df, a
# function of an Interval theta returning an Interval enclosure of
# d(sigma2)/d(theta) over the whole theta-cell.

def _prior_certified(Pi, c=core.C, lam=core.LAM, sig=core.SIG):
    f, df = core.prior_sweep(Pi, c, lam, sig)
    Pi_i, c_i = _pt(Pi), _pt(c)

    def df_iv(T):
        S = Pi_i + T
        G = c_i * Pi_i / S
        dG = -c_i * Pi_i / S.sqr()
        return _dsigma2_dG_iv(G, Pi_i, lam, sig) * dG

    return f, df, df_iv


def _coupling_certified(Pi, Pi0, lam=core.LAM, sig=core.SIG):
    f, df = core.coupling_sweep(Pi, Pi0, lam, sig)
    Pi_i = _pt(Pi)
    K = Pi / (Pi + Pi0)  # the float constant the float code uses

    def df_iv(T):
        G = T * K
        return _dsigma2_dG_iv(G, Pi_i, lam, sig) * K

    return f, df, df_iv


def _tanh_certified(Pi, c=core.C, lam=core.LAM, sig=core.SIG):
    f, df = core.tanh_sweep(Pi, c, lam, sig)
    Pi_i, c_i = _pt(Pi), _pt(c)

    def df_iv(T):
        z = Pi_i / T
        G = c_i * z.tanh()
        dG = -c_i * _sech2_iv(z) * Pi_i / T.sqr()
        return _dsigma2_dG_iv(G, Pi_i, lam, sig) * dG

    return f, df, df_iv


def _exp_certified(Pi, c=core.C, lam=core.LAM, sig=core.SIG):
    f, df = core.exp_sweep(Pi, c, lam, sig)
    Pi_i, c_i = _pt(Pi), _pt(c)

    def df_iv(T):
        w = Pi_i / T
        E = (-w).exp()
        G = c_i * (1.0 - E)
        dG = -c_i * E * Pi_i / T.sqr()
        return _dsigma2_dG_iv(G, Pi_i, lam, sig) * dG

    return f, df, df_iv


def _hill_certified(Pi, c=core.C, lam=core.LAM, sig=core.SIG):
    f, df = core.hill_sweep(Pi, c, lam, sig)
    Pi_i, c_i = _pt(Pi), _pt(c)

    def df_iv(T):
        # Ratio coordinates throughout (mirroring core.hill_sweep):
        # with u = theta / Pi <= 1, G = c / (1 + u**2) and
        # dG/dtheta = -2 c u / (Pi (1 + u**2)**2); with
        # s = Pi / theta < 1, G = c s**2 / (1 + s**2) and
        # dG/dtheta = -2 c s**2 / (theta (1 + s**2)**2).  No
        # Pi**2 is ever formed, so Pi = 1e160 certifies instead of
        # overflowing (thesis-alignment audit 2026-12-09, 2.3.2).
        u = T / Pi_i
        if u.hi <= 1.0:
            q = 1.0 + u.sqr()
            G = c_i / q
            dG = (-2.0 * c_i * u) / (Pi_i * q.sqr())
        else:
            s = Pi_i / T
            q = 1.0 + s.sqr()
            G = c_i * s.sqr() / q
            dG = (-2.0 * c_i * s.sqr()) / (T * q.sqr())
        return _dsigma2_dG_iv(G, Pi_i, lam, sig) * dG

    return f, df, df_iv


def _precision_certified(Pi0, c=core.C, lam=core.LAM, sig=core.SIG):
    f, df = core.precision_sweep(Pi0, c, lam, sig)
    Pi0_i, c_i = _pt(Pi0), _pt(c)
    # Float constants of the factored derivative (thesis
    # Proposition 5.8 / Lemma 3.7), computed exactly as the float
    # code computes them (the pattern of _coupling_certified's K):
    #   d(sigma2)/dP = c * N / (2 * (P + Pi0)**4 * (lam + G)**2),
    #   N = A0 - Cc * P - Bc * P**2.
    # The unfactored chain-rule extension straddled 0 over the whole
    # range x in [-60, -1.42] at the kappa = 2 boundary (Pi0 = 50,
    # defaults) and certification stalled; in the factored form the
    # constant term A0 is the float 0.0 there and the remaining terms
    # are manifestly negative (thesis-alignment audit 2026-12-09,
    # section 2.2).
    F = sig / lam
    A0 = lam * Pi0 * Pi0 * (c - 2.0 * F * Pi0)
    Cc = 4.0 * sig * Pi0 * Pi0
    Bc = c * c + lam * c + 2.0 * sig * Pi0

    def df_iv(P):
        S = P + Pi0_i
        G = c_i * P / S
        N = _pt(A0) - _pt(Cc) * P - _pt(Bc) * P.sqr()
        den = (2.0 * S.sqr().sqr()) * (lam + G).sqr()
        return c_i * N / den

    return f, df, df_iv


def _hill_precision_certified(Pi0, c=core.C, lam=core.LAM, sig=core.SIG):
    """The showcase's fourth shape: Hill gain (n = 2) inside the
    precision sweep, mirroring ``showcase/make_figures.py``'s
    ``hill_precision_curve`` (rebuilt here on core's float model so
    the certified registry does not import the plotting module)."""
    def G(p):
        r = (Pi0 / p) ** 2
        return c / (1.0 + r)

    def f(p):
        return core.sigma2(G(p), p, lam, sig)

    def df(p):
        g = G(p)
        r = (Pi0 / p) ** 2
        dG = c * 2.0 * r / (p * (1.0 + r) ** 2)
        dPi = -g ** 2 / (2 * p ** 2 * (lam + g))
        return core.dsigma2_dG(g, p, lam, sig) * dG + dPi

    Pi0_i, c_i = _pt(Pi0), _pt(c)

    def df_iv(P):
        r = (Pi0_i / P).sqr()
        q = 1.0 + r
        G = c_i / q
        dG = (c_i * 2.0 * r) / (P * q.sqr())
        dPi = -G.sqr() / ((2.0 * P.sqr()) * (lam + G))
        return _dsigma2_dG_iv(G, P, lam, sig) * dG + dPi

    return f, df, df_iv


CERTIFIED_FAMILIES = {
    "prior": _prior_certified,
    "coupling": _coupling_certified,
    "tanh": _tanh_certified,
    "exp": _exp_certified,
    "hill": _hill_certified,
    "precision": _precision_certified,
    "hill_precision": _hill_precision_certified,
}


def certified_sweep(family, **params):
    """Return ``(f, df, df_interval)`` for a registered family.

    Raises ``ValueError`` for anything not registered — the
    certified path never falls back to the float scan silently.
    """
    try:
        builder = CERTIFIED_FAMILIES[family]
    except (KeyError, TypeError):
        raise ValueError(
            f"no certified interval implementation for sweep "
            f"{family!r}; certified families are "
            f"{sorted(CERTIFIED_FAMILIES)}") from None
    return builder(**params)


# ------------------------------------------------------------ the scan
#: Cells whose derivative enclosure straddles 0 only through an
#: exact 0.0 endpoint (binary64 underflow of the true magnitude)
#: are subdivided no finer than this before being reported
#: unresolved: subdivision cannot remove a representational zero.
UNDERFLOW_FLOOR = 0.01


def _sign(D):
    """Certified sign of an enclosure that excludes 0."""
    return 1 if D.lo > 0.0 else -1


def certified_scan(df_iv, grid_lo=core.GRID_LO, grid_hi=core.GRID_HI,
                   min_width=1e-8, tol=1e-9, base_ppd=core.PPD,
                   max_cells=2_000_000):
    """Certified turning-point scan of an interval derivative.

    ``df_iv`` maps an :class:`Interval` theta-cell to an Interval
    enclosure of ``d(sigma2)/d(theta)`` over the cell.  The scan
    range is ``x = log10(theta) in [grid_lo, grid_hi]``, started on
    the ``base_ppd`` grid of :mod:`kfclass.core`.  Cells whose
    enclosure excludes 0 are certified empty; cells whose enclosure
    straddles 0 are bisected down to ``min_width`` dex (or, when
    the straddle is only through an exact ``0.0`` endpoint —
    binary64 underflow — down to :data:`UNDERFLOW_FLOOR`).

    Returns a dict with:

    - ``turns``: one record per sign change between certified
      regions, ``{"x", "x_lo", "x_hi", "run_lo", "run_hi", "kind",
      "verified"}``.  Existence of a turning point in
      ``[run_lo, run_hi]`` is certified (intermediate value
      theorem from the two certified signs; the derivative is
      continuous on theta > 0 for every supported family), and
      ``[x_lo, x_hi]`` is a refined bracket of width <= ``tol``
      (unless certified bisection stalls on an uncertifiable
      midpoint sign), with ``x`` its midpoint.  Uniqueness inside
      the enclosure is **not** claimed.
    - ``certified_empty``: merged ``(lo, hi)`` x-ranges proved to
      contain no turning point;
    - ``unresolved``: ``{"lo", "hi", "reason"}`` x-ranges the scan
      could not decide and which are not part of a turning-point
      enclosure — reported, never dropped, never certified;
    - ``fully_certified``: True iff ``unresolved`` is empty.
    """
    n0 = int(round((grid_hi - grid_lo) * base_ppd))
    edges = [grid_lo + i / base_ppd for i in range(n0 + 1)]
    stack = [(edges[i], edges[i + 1]) for i in range(n0)]
    leaves = []          # (lo, hi, sign) certified-empty cells
    straddles = []       # (lo, hi, reason) undecided cells
    used = 0
    while stack:
        a, b = stack.pop()
        used += 1
        if used > max_cells:
            straddles.append((a, b, "cell budget exhausted"))
            continue
        D = df_iv(Interval(a, b).pow10())
        if not D.contains_zero():
            leaves.append((a, b, _sign(D)))
            continue
        zero_endpoint = (D.lo == 0.0 or D.hi == 0.0)
        floor = UNDERFLOW_FLOOR if zero_endpoint else min_width
        if b - a <= floor:
            straddles.append((a, b,
                              "interval derivative enclosure has an "
                              "exact 0.0 endpoint (binary64 "
                              "underflow of the derivative "
                              "magnitude); sign not certifiable in "
                              "binary64"
                              if zero_endpoint else
                              "interval derivative enclosure "
                              "straddles 0 at the minimum width "
                              f"{min_width:g} dex"))
            continue
        m = 0.5 * (a + b)
        stack.append((a, m))
        stack.append((m, b))
    leaves.sort()
    straddles.sort()

    # Certified segments: maximal runs of certified leaves of one
    # sign with no straddle gap.
    segments = []  # {"lo", "hi", "sign"}
    for a, b, s in leaves:
        if (segments and segments[-1]["sign"] == s
                and abs(segments[-1]["hi"] - a) <= 1e-12):
            segments[-1]["hi"] = b
        else:
            segments.append({"lo": a, "hi": b, "sign": s})
    certified_empty = [(s["lo"], s["hi"]) for s in segments]

    def point_sign(x):
        """Certified sign of df at the single point x, or 0."""
        D = df_iv(Interval(x).pow10())
        return 0 if D.contains_zero() else _sign(D)

    # Partition the straddle cells into runs; a run flanked by
    # certified segments of opposite sign is a turning-point
    # enclosure, anything else stays unresolved.
    runs = []  # (lo, hi, [reasons])
    for a, b, reason in straddles:
        if runs and abs(runs[-1][1] - a) <= 1e-12:
            runs[-1] = (runs[-1][0], b, runs[-1][2] | {reason})
        else:
            runs.append((a, b, {reason}))

    def segment_before(x):
        prev = None
        for s in segments:
            if s["hi"] <= x + 1e-12:
                prev = s
            else:
                break
        return prev

    def segment_after(x):
        for s in segments:
            if s["lo"] >= x - 1e-12:
                return s
        return None

    turns = []
    unresolved = []
    for lo, hi, reasons in runs:
        left = segment_before(lo)
        right = segment_after(hi)
        if (left is not None and right is not None
                and left["sign"] != right["sign"]):
            sa = left["sign"]
            a, b = lo, hi
            while b - a > tol:
                m = 0.5 * (a + b)
                if m <= a or m >= b:
                    break
                sm = point_sign(m)
                if sm == 0:
                    break  # midpoint sign not certifiable
                if sm == sa:
                    a = m
                else:
                    b = m
            turns.append({"x": 0.5 * (a + b), "x_lo": a, "x_hi": b,
                          "run_lo": lo, "run_hi": hi,
                          "kind": "max" if sa > 0 else "min",
                          "verified": True})
        else:
            unresolved.append({"lo": lo, "hi": hi,
                               "reason": "; ".join(sorted(reasons))})
    # Adjacent certified segments of opposite sign with no straddle
    # run between them: the turning point is their shared point.
    for left, right in zip(segments[:-1], segments[1:]):
        if (left["sign"] != right["sign"]
                and abs(left["hi"] - right["lo"]) <= 1e-12):
            x = left["hi"]
            turns.append({"x": x, "x_lo": x, "x_hi": x,
                          "run_lo": x, "run_hi": x,
                          "kind": "max" if left["sign"] > 0 else "min",
                          "verified": True})
    turns.sort(key=lambda t: t["x"])
    unresolved.sort(key=lambda u: (u["lo"], u["hi"]))
    return {"turns": turns,
            "certified_empty": certified_empty,
            "unresolved": unresolved,
            "fully_certified": not unresolved,
            "segments": segments}


def analyse_certified(family, grid_lo=core.GRID_LO,
                      grid_hi=core.GRID_HI, min_width=1e-8, tol=1e-9,
                      lim_lo=core.LIM_LO, lim_hi=core.LIM_HI, **params):
    """Certified counterpart of :func:`kfclass.core.analyse`.

    ``family`` is a registered certified family name (see
    :data:`CERTIFIED_FAMILIES`); anything else raises
    ``ValueError``.  Returns the scan result of
    :func:`certified_scan` plus an ``analysis`` dict shaped like
    :func:`kfclass.core.analyse`'s return (usable by
    :func:`kfclass.core.classify`), in which:

    - turning-point *locations* are the certified enclosures'
      refined midpoints, and turning-point completeness within
      ``[grid_lo, grid_hi]`` carries the certified guarantee on
      the certified region;
    - turning-point *values* and the endpoint limits are float
      evaluations (the limits via :func:`kfclass.core._lim`),
      **not** certified — the same status they have in
      ``core.analyse``;
    - each piece carries a ``certified`` flag: its direction is
      certified iff, on the piece's scanned part, every point is
      covered by certified-empty leaves of a single sign or by the
      enclosure run of one of the piece's own bounding turning
      points; otherwise the direction is the float sign at the
      piece's midpoint and ``certified`` is False.
    """
    f, df, df_iv = certified_sweep(family, **params)
    scan = certified_scan(df_iv, grid_lo, grid_hi,
                          min_width=min_width, tol=tol)

    def fv(x):
        with np.errstate(all="ignore"):
            return float(f(core._t(x)))

    turns = []
    for t in scan["turns"]:
        x = t["x"]
        turns.append({"x": x, "theta": float(core._t(x)),
                      "value": fv(x), "kind": t["kind"],
                      "x_lo": t["x_lo"], "x_hi": t["x_hi"],
                      "run_lo": t["run_lo"], "run_hi": t["run_hi"],
                      "verified": t["verified"]})
    Lm = core._lim(f, lim_lo, "L_minus (theta -> 0)")
    Lp = core._lim(f, lim_hi, "L_plus (theta -> inf)")

    segments = scan["segments"]
    runs = [(t["run_lo"], t["run_hi"]) for t in scan["turns"]]

    def piece_certified_dir(a, b, own_runs):
        """Certified direction on [a, b] (clipped to the scan
        range), or None.  Coverage must be by certified leaves of
        a single sign, except that the enclosure runs of the
        piece's own bounding turning points may cover its ends."""
        a2, b2 = max(a, grid_lo), min(b, grid_hi)
        if a2 >= b2:
            return None
        items = [(s["lo"], s["hi"], s["sign"]) for s in segments]
        items += [(lo, hi, None) for (lo, hi) in own_runs]
        items.sort()
        signs = set()
        covered_to = a2
        for lo, hi, s in items:
            if hi <= a2 or lo >= b2:
                continue
            if lo > covered_to + 1e-9:
                return None  # uncovered gap (unresolved region)
            covered_to = max(covered_to, hi)
            if s is not None:
                signs.add(s)
        if covered_to < b2 - 1e-9 or len(signs) != 1:
            return None
        return signs.pop()

    bounds = [lim_lo] + [t["x"] for t in turns] + [lim_hi]
    vals = [Lm] + [t["value"] for t in turns] + [Lp]
    pieces = []
    for p in range(len(bounds) - 1):
        a, b = bounds[p], bounds[p + 1]
        own = []
        if p > 0:
            own.append(runs[p - 1])
        if p < len(runs):
            own.append(runs[p])
        cdir = piece_certified_dir(a, b, own)
        if cdir is not None:
            direction, certified = cdir, True
        else:
            with np.errstate(all="ignore"):
                d = float(df(core._t(0.5 * (max(a, grid_lo)
                                            + min(b, grid_hi)))))
            direction = int(np.sign(d)) if np.isfinite(d) else 0
            certified = False
        pieces.append({"lo": a, "hi": b, "a": vals[p], "b": vals[p + 1],
                       "dir": direction, "certified": certified})
    analysis = {
        "f": f, "turns": turns, "L_minus": Lm, "L_plus": Lp,
        "limit_check": None,  # float analyse's check; not recomputed
        "pieces": pieces,
        "unresolved": scan["unresolved"],
        "certified_empty": scan["certified_empty"],
        "fully_certified": (scan["fully_certified"]
                            and all(p["certified"] for p in pieces)
                            and all(t["verified"] for t in turns)),
        "endpoint_limits_certified": False,
    }
    out = dict(scan)
    out["analysis"] = analysis
    return out
