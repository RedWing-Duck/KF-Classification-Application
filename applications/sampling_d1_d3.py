"""Sampling applications of the failure-set classification.

Thesis sections 6.3-6.5 (Holder 2026): the point-sampled model
(M-P), in which the continuous observation of the earlier sections is
replaced by samples every ``dt`` (the thesis's Delta t), under matched
floor and matched precision.  Until now the repo implemented only the
continuous-time sections 6.1-6.2 (``applications/correlated_noise``)
and quoted the sampling results in prose; this module implements the
three sampled relay families D1-D3 and the sampled optimal filter so
their failure sets along ``dt`` can be classified with
``kfclass.core.analyse`` / ``classify``.

The model (section 6.3).  With ``a = exp(-lam dt)``,
``s = 1 - a^2``, per-sample noise variance ``vs = 1 / (Pi dt)`` and
``phi = F Pi dt`` (``F = Sig / lam``), the state and samples are

    x_{k+1} = a x_k + w_k,   Var w = F s,
    z_k     = x_k + v_k,     Var v = vs.

Between samples the error is periodic with period ``dt``; the thesis
tracks three metrics of the periodic error curve: the posterior error
``P+`` at sample times, the prior error ``P- = a^2 P+ + F s`` just
before a sample, and the time average ``Pbar`` over the period.  The
averaged error is the thesis's primary metric.  For a fixed gain ``L``
the posterior is

    P+ = [(1 - L)^2 F s + L^2 vs] / [1 - (1 - L)^2 a^2]

and Lemma 6.14 ties the metrics together:

    P- - F   = a^2 (P+ - F),
    Pbar - F = (P+ - F) * s / (2 lam dt),

so all three exceed the floor ``F`` on the same set.

Proposition 6.13 (discrete excess condition): for fixed ``L``,
``P- > F`` iff ``P+ > F`` iff ``Pbar > F`` iff

    L / (2 - L)  >  phi.

The ratio ``L / (2 - L)`` is the discrete variance factor of an
exponentially weighted average (Roberts [26]).  One distinction the
thesis-alignment audit of 2026-12-09 insisted on, made explicit
here: Proposition 6.13's relay is a *sampled-OU relay with
prediction decay* -- the update is
``xhat_k = (1 - L) a xhat_{k-1} + L z_k``, the factor ``a``
propagating the estimate between samples -- and not a pure EWMA
``xhat_k = (1 - alpha) xhat_{k-1} + alpha z_k``.  The two share the
Roberts factor but differ as filters (the pure EWMA carries an extra
AR(1) mean-reversion lag); the netsnail reciprocal audit in this repo
analyses the pure EWMA, this module analyses the thesis's relay.

The four filters compared in section 6.3:

* the optimal filter (steady-state discrete Kalman);
* D1, the sampled relay, ``L = 1 - exp(-G dt)``;
* D2, the discrete Bayesian weight,
  ``L = c Pi dt / (Pi dt + Pi0)`` with ``0 < c < 2``;
* D3, the discrete Kalman filter over-trusting precision by a factor
  ``rho``: its gain is the Kalman gain computed as if the per-sample
  variance were ``vs / rho``.  In the thesis's form (Proposition
  6.17) ``L = m / (1 + m)`` with ``m`` the positive root of
  ``Q(m) = m^2 + s (1 - rho phi) m - s rho phi``; the two forms are
  the same gain, since ``m = M_rho / (vs / rho)`` for the believed
  prior ``M_rho``.  This module evaluates the gain through the
  believed-prior form (numerically safer at extreme ``dt``) and
  exposes :func:`d3_m` for the thesis's ``m``.

Excess sets (the failure set at tolerance ``R2 = F``):

* D1 (Proposition 6.15, the tanh lemma):
  ``L / (2 - L) = tanh(G dt / 2)``, so the excess set is the lower
  ray ``(0, dtE)`` with ``tanh(G dtE / 2) = F Pi dtE`` if
  ``G > 2 F Pi`` -- the continuous-time condition -- and Empty
  otherwise.  Sampling never creates excess continuous time lacks.
* D2 (Proposition 6.16): the excess set is the lower ray
  ``dt < dtE = (c - 2 F Pi0) / ((2 - c) F Pi)`` iff
  ``kappa = c / (F Pi0) > 2``, and Empty otherwise.  (For ``c > 2``
  the characterisation fails; the thesis's printed warning example,
  ``c = 3`` at the defaults, has ``P+ > F`` at every ``dt`` and
  ``P+ -> 4 F``.  The gain formula still evaluates there, but the
  excess-set statement does not apply.)
* D3 (Proposition 6.17): the excess set is
  ``{phi < 1 and s (1 - phi) (rho (1 + phi) - 2) > 4 phi}``
  (:func:`d3_excess_condition`).  Near ``dt = 0``, with
  ``nu = 2 Sig Pi / lam^2``, there is excess iff ``rho > 2 + nu``;
  in the band ``2 < rho <= 2 + nu`` there is none near 0 (the thesis
  counts 178 of its 1,000 census sets in that band).

Endpoint limits (Proposition 6.18): as ``dt -> 0`` every filter tends
to its continuous-time error -- D1 to ``sigma2(G, Pi)``, D2 to
``sigma2(c Pi / Pi0, Pi)``, D3 to ``sigma2(G_rho, Pi)`` with
``G_rho = -lam + sqrt(lam^2 + 2 rho Sig Pi)``, the optimal filter to
``sigma_*^2``.  As ``dt -> inf``: posterior -> 0 (D1, D3, optimal),
D2 posterior -> ``(1 - c)^2 F``, and prior and averaged -> ``F`` from
below for every family.

Theorem 6.19 (the optimal filter along ``dt``): the posterior error
is strictly decreasing from ``sigma_*^2`` to 0, the prior and
averaged errors strictly increasing from ``sigma_*^2`` to ``F``; so
along ``dt`` the posterior's classes are lower ray / Empty, and the
prior's and averaged's are All / upper ray / Empty.

Proposition 6.20: a D1 relay with ``G > 2 F Pi`` has prior and
averaged errors that start above ``F`` and end at ``F`` from below,
hence an interior minimum below ``F`` and two rays for tolerances
between the minimum and ``F``.  (The condition is sufficient, not
necessary: the thesis's ``G = 0.019`` example at the defaults has an
averaged error with a maximum, then a minimum below its starting
value, at ``G < 2 F Pi``.)  The prior's dip is multiplied by
``a^2 = exp(-2 lam dt)`` (Lemma 6.14) and is quickly thinner than
double precision can represent as a value of ``P-`` itself -- the
thesis computed its far-out dips in 80-digit arithmetic.  This module
therefore also exposes the factored gap :func:`prior_gap`,
``a^2 (P+ - F)``, which stays resolvable long after ``P-`` has
rounded to ``F``; classification of the prior at tolerances within
~1e-16 of ``F`` is a statement about the gap, not about the float
curve, and the tests treat it that way.

Conjecture 6.22 (at most two turning points along ``dt`` for D1-D3
in every metric) is *open*: no proof is known and none is claimed
here.  ``applications/run_sampling.py`` runs a numerical census in
the spirit of Numerical result 6.21 and reports the turning-point
counts it finds, as evidence only.

Grid note for the averaged metric: ``Pbar`` approaches its
``dt -> 0`` limit *quadratically* (for D1 at the defaults,
``Pbar - sigma2(G, Pi) ~ -1.507e-4 dt^2``; the averaged derivative
vanishes at ``dt = 0``), so ``Pbar'`` near 0 is a difference of two
O(1) terms whose sum is O(dt), and double precision resolves its
sign only for ``dt`` above ~1e-15.  Analyse averaged sweeps on a
grid starting at ``1e-8`` (``grid_lo=-8``): every structure of these
families lives far above that, and the endpoint limits are probed
separately at ``1e-250`` regardless.  The posterior and prior
derivatives have no such cancellation and are clean on the full
default grid.  A second float artefact, harmless: the posterior's
``L_plus`` decays like ``1 / dt``, so ``analyse``'s two limit probes
(``1e200`` vs ``1e250``) legitimately differ and its
``limit_check`` reports False on that side; the limit is 0.

Worked values used as test oracles (all printed in the thesis):
  6.5 worked example, D1 with G = 0.5, lam = 1, Sig = 0.01, Pi = 1:
      posterior rises from 0.09 to a single maximum 0.20457 at
      dt = 2.4645, then falls to 0; the averaged error crosses F at
      dtE = 100 (to 20 digits), dips to 0.0099875 at dt = 200 (a dip
      of 0.125%), and returns to F from below.
  6.3, Proposition 6.16's warning example: c = 3, Pi = Pi0 = 1,
      P+ > F at every dt and P+ -> 4 F.
  6.3, Proposition 6.17: the onset band 2 < rho <= 2 + nu has no
      excess near dt = 0 (nu = 0.02 at the defaults).
"""

import numpy as np

from kfclass.core import g_star, sigma2

METRICS = ("posterior", "prior", "averaged")


def sigma_star2(Pi, lam=1.0, Sig=0.01):
    """Optimal steady-state error at precision ``Pi`` (thesis sigma_*^2).

    Evaluated through ``kfclass.core`` so the value is the repo's own
    ``sigma2(g_star(Pi), Pi)``, not a re-derived formula.
    """
    return float(sigma2(g_star(Pi, lam, Sig), Pi, lam, Sig))


def _mp(dt, lam, Sig, Pi):
    """M-P state quantities at sampling interval ``dt``.

    Returns ``(F, a2, s, vs, phi)`` with ``s = 1 - a^2`` evaluated as
    ``-expm1(-2 lam dt)`` so it stays accurate (and nonzero) at the
    classifier's limit probes ``dt = 1e-250``.
    """
    dt = np.asarray(dt, dtype=float)
    F = Sig / lam
    a2 = np.exp(-2.0 * lam * dt)
    s = -np.expm1(-2.0 * lam * dt)
    vs = 1.0 / (Pi * dt)
    phi = F * Pi * dt
    return F, a2, s, vs, phi


def _errors(dt, L, lam, Sig, Pi):
    """(P+, P-, Pbar) for gain ``L`` (array-broadcast against ``dt``).

    ``L^2 vs`` is formed as ``(L sqrt(vs))^2``: for the sampled
    families the gain vanishes like ``dt`` as ``dt -> 0`` while
    ``vs`` grows like ``1 / dt``, and the squared-gain intermediate
    would underflow to 0 long before the limit probes (``dt =
    1e-250``) even though the product is order ``dt``.  The
    denominator ``1 - (1 - L)^2 a^2`` is evaluated in the factored
    form ``s + a^2 L (2 - L)``, which stays positive and accurate at
    both ends.  ``P-`` is assembled as ``F + a^2 (P+ - F)`` (Lemma
    6.14's identity, equal to ``a^2 P+ + F s``).
    """
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    L = np.asarray(L, dtype=float)
    w = L * np.sqrt(vs)
    N = (1.0 - L) ** 2 * F * s + w ** 2
    D = s + a2 * L * (2.0 - L)
    Pp = N / D
    Pm = F + a2 * (Pp - F)
    Pbar = F - (F - Pp) * s / (2.0 * lam * dt)
    return Pp, Pm, Pbar


def _g1(y):
    """``(1 - exp(-y) (1 + y)) / y^2``, accurate at ``y = 0`` (limit 1/2).

    Series branch for ``y < 0.01``, where the direct numerator
    cancels; coefficients ``(n - 1) / n!`` with alternating signs.
    """
    y = np.asarray(y, dtype=float)
    with np.errstate(all="ignore"):
        direct = (1.0 - np.exp(-y) * (1.0 + y)) / y ** 2
        series = (0.5 - y / 3.0 + y ** 2 / 8.0 - y ** 3 / 30.0
                  + y ** 4 / 144.0)
    return np.where(y < 0.01, series, direct)


def _derivs(dt, L, dL, ell, dell, lam, Sig, Pi):
    """The three metrics' ``dt`` derivatives for a gain family.

    The family supplies ``L``, ``dL = dL/ddt`` and the *divided gain*
    ``ell = L / dt`` with ``dell = dell/ddt``, each evaluated in
    whatever form is accurate for that family (``expm1`` ratios for
    D1, a rational function for D2, a log-derivative for the Kalman
    gains).  The posterior derivative is then computed from the
    divided numerator and denominator

        P+ = Nhat / Dhat,
        Nhat = (1 - L)^2 F shat + ell^2 / Pi,
        Dhat = shat + a^2 ell (2 - L),     shat = s / dt,

    which are O(1) as ``dt -> 0`` for gains vanishing like ``dt``:
    differentiating the undivided ``N / D`` instead cancels
    catastrophically there (both are O(dt) with O(1) derivatives),
    and the scan reads the residue as hundreds of spurious turning
    points at the left edge.  ``P-`` and ``Pbar`` derivatives follow
    from ``P+`` through Lemma 6.14's identities; the averaged weight
    ``s / (2 lam dt)`` is differentiated through :func:`_g1`.
    """
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    dt = np.asarray(dt, dtype=float)
    L = np.asarray(L, dtype=float)
    dL = np.asarray(dL, dtype=float)
    ell = np.asarray(ell, dtype=float)
    dell = np.asarray(dell, dtype=float)
    a2p = -2.0 * lam * a2
    y = 2.0 * lam * dt
    shat = s / dt
    shatp = -4.0 * lam ** 2 * _g1(y)
    u = 1.0 - L
    Nhat = u ** 2 * F * shat + ell ** 2 / Pi
    Nhatp = (-2.0 * u * dL * F * shat + u ** 2 * F * shatp
             + 2.0 * ell * dell / Pi)
    Dhat = shat + a2 * ell * (2.0 - L)
    Dhatp = (shatp + a2p * ell * (2.0 - L)
             + a2 * dell * (2.0 - L) - a2 * ell * dL)
    Ppp = (Nhatp * Dhat - Nhat * Dhatp) / Dhat ** 2
    Pp, Pm, Pbar = _errors(dt, L, lam, Sig, Pi)
    Pmp = a2p * (Pp - F) + a2 * Ppp
    avg = s / y
    avgp = -2.0 * lam * _g1(y)
    # Pbar = F - (F - P+) avg, so Pbar' = P+' avg - (F - P+) avg'.
    Pbarp = Ppp * avg - (F - Pp) * avgp
    return Ppp, Pmp, Pbarp


def _kf_gain(dt, vs_eff, lam, Sig, Pi):
    """Discrete Kalman gain for believed per-sample variance ``vs_eff``.

    Returns ``(L, dL, M, Mp, vs_eff)``: the believed prior ``M`` is
    the positive root of ``M^2 + s (vs_eff - F) M - s F vs_eff = 0``
    (evaluated in a form stable for either sign of the linear
    coefficient), ``L = M / (M + vs_eff)``, and ``dL`` and ``Mp`` are
    the analytic derivatives by implicit differentiation.  ``Pi`` is
    unused except for signature symmetry with the family gains.
    """
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    dt = np.asarray(dt, dtype=float)
    sp = 2.0 * lam * a2
    ve = np.asarray(vs_eff, dtype=float)
    # b and c0 through r = s * vs_eff (dimensionless, O(1) at both
    # ends): b = r - s F, c0 = F r.  Their derivatives go through
    # r' = shat' * (dt * vs_eff) with shat = s / dt, because the
    # direct forms s' * vs_eff + s * vs_eff' cancel catastrophically
    # as dt -> 0 (both terms are O(1/dt) with an O(1) difference).
    r = s * ve
    rp = -4.0 * lam ** 2 * _g1(2.0 * lam * dt) * (dt * ve)
    b = r - s * F
    c0 = F * r
    bp = rp - sp * F
    c0p = F * rp
    root = np.hypot(b, 2.0 * np.sqrt(c0))
    # Positive root of M^2 + b M - c0: the rationalised form
    # 2 c0 / (b + root) cancels when b < 0 (there root ~ |b| and the
    # sum b + root loses the root entirely, e.g. vs_eff << F at huge
    # dt); use (-b + root) / 2 on that side, where nothing cancels.
    M = np.where(b < 0.0, 0.5 * (-b + root), 2.0 * c0 / (b + root))
    Mp = (c0p - bp * M) / (2.0 * M + b)
    L = M / (M + ve)
    # dL = (Mp vs_eff - M vs_eff') / (M + vs_eff)^2 with
    # vs_eff' = -vs_eff / dt, divided through by vs_eff: stable at
    # both ends, where the direct numerator mixes O(1/dt) terms.
    dL = (Mp + M / dt) / (ve * (1.0 + M / ve) ** 2)
    return L, dL, M, Mp, ve


def _kf_divided(dt, vs_eff, lam, Sig, Pi):
    """``(L, dL, ell, dell)`` for a Kalman gain (see :func:`_derivs`).

    The divided gain ``ell = L / dt`` is evaluated as
    ``M Pi_e / (1 + M / vs_eff)`` with ``Pi_e = 1 / (dt vs_eff)``
    (equal to ``Pi``, resp. ``rho Pi`` for D3): as ``dt -> 0`` the
    gain vanishes like ``dt`` and the direct quotient ``L / dt``
    loses ``ell``'s derivative to cancellation, while this form is
    O(1) throughout.  ``dell`` follows by the log-derivative
    ``ell'/ell = Mp/M - (Mp + M/dt) / (vs_eff + M)``.
    """
    dt = np.asarray(dt, dtype=float)
    L, dL, M, Mp, ve = _kf_gain(dt, vs_eff, lam, Sig, Pi)
    Pi_e = 1.0 / (dt * ve)
    ell = M * Pi_e / (1.0 + M / ve)
    dell = ell * (Mp / M - (Mp + M / dt) / (ve + M))
    return L, dL, ell, dell


# ------------------------------------------------------------------ gains


def gain_fixed(dt, L):
    """A constant gain ``L`` (the fixed-gain case of Proposition 6.13)."""
    dt = np.asarray(dt, dtype=float)
    return np.broadcast_to(np.asarray(L, dtype=float), dt.shape) + np.zeros_like(dt)


def gain_d1(dt, G, lam=1.0):
    """D1 gain ``L = 1 - exp(-G dt)``, via ``-expm1`` for small ``dt``."""
    dt = np.asarray(dt, dtype=float)
    return -np.expm1(-G * dt)


def gain_d2(dt, c, Pi0=1.0, Pi=1.0):
    """D2 gain ``L = c Pi dt / (Pi dt + Pi0)``."""
    dt = np.asarray(dt, dtype=float)
    y = Pi * dt
    return c * y / (y + Pi0)


def gain_optimal(dt, lam=1.0, Sig=0.01, Pi=1.0):
    """The steady-state discrete Kalman gain ``L*`` along ``dt``."""
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    L, dL, M, Mp, ve = _kf_gain(dt, vs, lam, Sig, Pi)
    return L


def optimal_prior(dt, lam=1.0, Sig=0.01, Pi=1.0):
    """The optimal prior error ``P-``'s root ``M`` of Theorem 6.19(b)."""
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    L, dL, M, Mp, ve = _kf_gain(dt, vs, lam, Sig, Pi)
    return M


def d3_m(dt, rho, lam=1.0, Sig=0.01, Pi=1.0):
    """D3's ``m`` of Proposition 6.17: the positive root of ``Q(m)``.

    Computed as ``m = M_rho / (vs / rho)`` from the believed prior;
    this equals the positive root of
    ``Q(m) = m^2 + s (1 - rho phi) m - s rho phi`` exactly (the
    believed-prior equation divided by ``(vs/rho)^2``).  Intended for
    moderate ``dt``: ``m`` itself grows like ``rho phi`` and can
    overflow at the classifier's extreme probes, where only the gain
    ``L = m / (1 + m)`` is meaningful.
    """
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    L, dL, M, Mp, ve = _kf_gain(dt, vs / rho, lam, Sig, Pi)
    return M / (vs / rho)


def gain_d3(dt, rho, lam=1.0, Sig=0.01, Pi=1.0):
    """D3 gain: the Kalman gain computed at precision ``rho * Pi``."""
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    L, dL, M, Mp, ve = _kf_gain(dt, vs / rho, lam, Sig, Pi)
    return L


# ------------------------------------------------------------------ values


def sampled_errors(dt, L, lam=1.0, Sig=0.01, Pi=1.0):
    """(P+, P-, Pbar) at sampling interval ``dt`` for a fixed gain ``L``.

    ``L`` may be a scalar or broadcastable against ``dt``.  This is
    the fixed-gain triple of section 6.3 / Proposition 6.13.
    """
    return _errors(dt, L, lam, Sig, Pi)


def _pick(triple, metric):
    if metric == "posterior":
        return triple[0]
    if metric == "prior":
        return triple[1]
    if metric == "averaged":
        return triple[2]
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def p_d1(dt, G, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """D1 error (chosen metric) at sampling interval ``dt``."""
    return _pick(_errors(dt, gain_d1(dt, G, lam), lam, Sig, Pi), metric)


def p_d2(dt, c, Pi0=1.0, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """D2 error (chosen metric) at sampling interval ``dt``."""
    return _pick(_errors(dt, gain_d2(dt, c, Pi0, Pi), lam, Sig, Pi), metric)


def p_d3(dt, rho, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """D3 error (chosen metric) at sampling interval ``dt``."""
    return _pick(_errors(dt, gain_d3(dt, rho, lam, Sig, Pi), lam, Sig, Pi), metric)


def p_sampled_optimal(dt, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """The sampled optimal filter's error (chosen metric) along ``dt``."""
    return _pick(_errors(dt, gain_optimal(dt, lam, Sig, Pi), lam, Sig, Pi), metric)


def prior_gap(dt, family, param, lam=1.0, Sig=0.01, Pi=1.0, Pi0=1.0):
    """The factored prior gap ``a^2 (P+ - F) = P- - F`` (Lemma 6.14).

    ``family`` is one of ``"D1"`` (``param`` = G), ``"D2"`` (``param``
    = c, with ``Pi0``), ``"D3"`` (``param`` = rho) or ``"optimal"``
    (``param`` ignored).  Unlike ``P-`` itself, the gap stays
    resolvable in double precision until ``a^2`` underflows near
    ``dt ~ 350 / lam``: it is the right object for statements about
    the prior's excess set and dip at large ``dt`` (see the module
    docstring on Proposition 6.20).
    """
    if family == "D1":
        L = gain_d1(dt, param, lam)
    elif family == "D2":
        L = gain_d2(dt, param, Pi0, Pi)
    elif family == "D3":
        L = gain_d3(dt, param, lam, Sig, Pi)
    elif family == "optimal":
        L = gain_optimal(dt, lam, Sig, Pi)
    else:
        raise ValueError(f"unknown family {family!r}")
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    Pp, Pm, Pbar = _errors(dt, L, lam, Sig, Pi)
    return a2 * (Pp - F)


def d3_excess_condition(dt, rho, lam=1.0, Sig=0.01, Pi=1.0):
    """Proposition 6.17's closed excess condition for D3, as a boolean.

    Excess at ``dt`` holds iff ``phi < 1`` and
    ``s (1 - phi) (rho (1 + phi) - 2) > 4 phi``.
    """
    F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
    return (phi < 1.0) & (s * (1.0 - phi) * (rho * (1.0 + phi) - 2.0) > 4.0 * phi)


# ------------------------------------------------------------------ sweeps


def _make_sweep(gain_all, metric, lam, Sig, Pi):
    """Assemble an ``(f, df)`` pair from a gain protocol.

    ``gain_all(dt)`` returns ``(L, dL, ell, dell)`` as in
    :func:`_derivs`; ``f`` evaluates the metric through
    :func:`_errors` and ``df`` through :func:`_derivs`.
    """
    def f(dt):
        L, dL, ell, dell = gain_all(dt)
        return _pick(_errors(dt, L, lam, Sig, Pi), metric)

    def df(dt):
        L, dL, ell, dell = gain_all(dt)
        out = _pick(_derivs(dt, L, dL, ell, dell, lam, Sig, Pi), metric)
        return float(out) if np.ndim(dt) == 0 else out

    return f, df


def fixed_gain_sweep(L, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for a fixed gain ``L`` along ``dt``."""
    def gd(dt):
        dt = np.asarray(dt, dtype=float)
        Lv = (np.broadcast_to(np.asarray(L, dtype=float), dt.shape)
              + np.zeros_like(dt))
        return Lv, np.zeros_like(dt), Lv / dt, -Lv / dt ** 2

    return _make_sweep(gd, metric, lam, Sig, Pi)


def d1_sweep(G, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for D1 (gain ``G``) along ``dt``."""
    def gd(dt):
        dt = np.asarray(dt, dtype=float)
        L = -np.expm1(-G * dt)
        dL = G * np.exp(-G * dt)
        ell = -np.expm1(-G * dt) / dt
        dell = -G ** 2 * _g1(G * dt)
        return L, dL, ell, dell

    return _make_sweep(gd, metric, lam, Sig, Pi)


def d2_sweep(c, Pi0=1.0, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for D2 (weight ``c``, prior precision ``Pi0``)."""
    def gd(dt):
        dt = np.asarray(dt, dtype=float)
        y = Pi * dt
        L = c * y / (y + Pi0)
        dL = c * Pi * Pi0 / (y + Pi0) ** 2
        ell = c * Pi / (y + Pi0)
        dell = -c * Pi ** 2 / (y + Pi0) ** 2
        return L, dL, ell, dell

    return _make_sweep(gd, metric, lam, Sig, Pi)


def d3_sweep(rho, metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for D3 (over-trust factor ``rho``) along ``dt``."""
    def gd(dt):
        F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
        return _kf_divided(dt, vs / rho, lam, Sig, Pi)

    return _make_sweep(gd, metric, lam, Sig, Pi)


def optimal_sweep(metric="averaged", lam=1.0, Sig=0.01, Pi=1.0):
    """``(f, df)`` pair for the sampled optimal filter along ``dt``."""
    def gd(dt):
        F, a2, s, vs, phi = _mp(dt, lam, Sig, Pi)
        return _kf_divided(dt, vs, lam, Sig, Pi)

    return _make_sweep(gd, metric, lam, Sig, Pi)
