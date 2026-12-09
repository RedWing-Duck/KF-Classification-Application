"""Tests for the sampling applications (thesis sections 6.3-6.5).

Witness policy, following the rest of the repo:

* Printed-value reproductions use values printed in the thesis
  itself: the section 6.5 worked example (D1, G = 0.5, lam = 1,
  Sig = 0.01, Pi = 1: posterior maximum 0.20457 at dt = 2.4645;
  averaged error crossing F at dtE = 100 and dipping to 0.0099875 at
  dt = 200), Proposition 6.16's formula dtE = (c - 2 F Pi0) /
  ((2 - c) F Pi) (= 98 at c = Pi = Pi0 = 1), Proposition 6.16's
  printed c = 3 warning example (P+ > F everywhere, P+ -> 4 F),
  Proposition 6.17's onset band (no excess near dt = 0 for
  2 < rho <= 2 + nu, nu = 0.02), and the class lists of Numerical
  result 6.21 spot-checked at the worked parameters.
* Printed *claims* used as witnesses: Proposition 6.13's excess
  equivalence and its optimal-gain bound, Proposition 6.15's
  threshold G > 2 F Pi, Proposition 6.18's endpoint limits,
  Theorem 6.19's monotonicity and classes, Proposition 6.20's two
  rays, and the G = 0.019 max-then-min shape of section 6.5.
* Everything else is a *computed consequence* of the thesis's
  formulas and is labelled as such: the constructed prior two-rays
  case (G = 3, Pi = 100), the finite-difference derivative checks,
  and the turning-point census.
* Conjecture 6.22 is OPEN.  The census tests below are numerical
  evidence only -- they assert that the computed counts match the
  conjecture's direction (at most two turning points) on the sampled
  sets, and are named accordingly.  They are not, and do not claim
  to be, a proof.

One float-precision caveat, inherited from the thesis itself (its
Task 12 check failed on exactly this): the D1 prior's dip below F in
the worked example is ~1e-90 deep, far below what the float value of
P- can represent next to F.  The prior's excess edge there is
therefore tested through Lemma 6.14's factored gap
``a^2 (P+ - F)`` (:func:`prior_gap`), which stays resolvable, and
not through ``classify`` on the prior curve at R2 = F.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from applications.sampling_d1_d3 import (
    METRICS,
    d1_sweep,
    d2_sweep,
    d3_excess_condition,
    d3_m,
    d3_sweep,
    fixed_gain_sweep,
    gain_d3,
    gain_optimal,
    optimal_sweep,
    p_d1,
    p_d2,
    p_d3,
    p_sampled_optimal,
    prior_gap,
    sampled_errors,
    sigma_star2,
)
from kfclass.core import analyse, classify, name, sigma2

F = 0.01            # Sig / lam at the defaults lam = 1, Sig = 0.01
NU = 0.02           # 2 Sig Pi / lam^2 at the defaults
LOG = np.log10


# ------------------------------------------------------- 6.3: fixed gain


def _printed_fixed_gain(dt, L, lam=1.0, Sig=0.01, Pi=1.0):
    """Independent transcription of the thesis's printed formulas.

    P+ as printed in section 6.3 and P- as printed in Proposition
    6.13, evaluated directly (no shared code with the module).
    """
    F = Sig / lam
    a2 = np.exp(-2.0 * lam * dt)
    s = 1.0 - a2
    vs = 1.0 / (Pi * dt)
    Pp = ((1.0 - L) ** 2 * F * s + L ** 2 * vs) / (1.0 - (1.0 - L) ** 2 * a2)
    Pm = (a2 * L ** 2 * vs + F * s) / (1.0 - a2 * (1.0 - L) ** 2)
    return Pp, Pm


def test_prop_613_printed_formulas():
    rng = np.random.default_rng(20261209)
    dt = 10.0 ** rng.uniform(-3, 3, 60)
    L = rng.uniform(0.0, 1.9, 60)
    Pp, Pm, Pbar = sampled_errors(dt, L)
    Pp_t, Pm_t = _printed_fixed_gain(dt, L)
    assert Pp == pytest.approx(Pp_t, rel=1e-12)
    assert Pm == pytest.approx(Pm_t, rel=1e-12)
    # The posterior and prior are the min and sup of the periodic
    # error curve and Pbar its mean (section 6.3), so Pbar lies
    # between them on every sample.
    lo = np.minimum(Pp, Pm)
    hi = np.maximum(Pp, Pm)
    assert np.all(Pbar >= lo - 1e-15) and np.all(Pbar <= hi + 1e-15)


def test_prop_613_excess_equivalence():
    # Proposition 6.13: P- > F iff P+ > F iff Pbar > F iff
    # L / (2 - L) > phi, for fixed gain.  Points within 1e-9 of the
    # boundary are excluded (the equivalence is exact algebra, the
    # float signs are not resolvable there).
    rng = np.random.default_rng(613)
    dt = 10.0 ** rng.uniform(-3, 3, 400)
    L = rng.uniform(0.01, 1.9, 400)
    phi = F * dt                       # Pi = 1
    ratio = L / (2.0 - L)
    keep = np.abs(ratio - phi) > 1e-9
    Pp, Pm, Pbar = sampled_errors(dt[keep], L[keep])
    want = ratio[keep] > phi[keep]
    assert np.array_equal(Pp > F, want)
    assert np.array_equal(Pbar > F, want)
    # The prior's excess is a^2 (P+ - F) (Lemma 6.14): at dt >~ 20
    # the factor a^2 = e^{-2 dt} is below 1e-17 and the float value
    # of P- rounds to exactly F, so its raw sign is unresolvable
    # there.  The equivalence is therefore checked on the raw value
    # where float resolves it (dt <= 10) and on the factored gap
    # everywhere.
    near = dt[keep] <= 10.0
    assert np.array_equal((Pm > F)[near], want[near])
    # Lemma 6.14 factored; beyond dt ~ 350 even e^{-2 dt} underflows
    # float entirely and no float form carries the sign.
    far = dt[keep] <= 350.0
    gap = np.exp(-2.0 * dt[keep][far]) * (Pp[far] - F)
    assert np.array_equal(gap > 0.0, want[far])


def test_prop_613_optimal_gain_below_half_threshold():
    # Proposition 6.13: L* / (2 - L*) < phi / 2 for every dt > 0 --
    # "the optimal gain sits at most halfway to the excess
    # threshold".
    dt = np.logspace(-6, 6, 200)
    L = gain_optimal(dt)
    phi = F * dt
    assert np.all(L / (2.0 - L) < phi / 2.0)
    assert np.all((L > 0.0) & (L < 1.0))


# ------------------------------------------------------- 6.5: D1 example


def test_d1_worked_example_posterior_shape():
    # Thesis, section 6.5 worked example: the posterior "rises from
    # 0.09 to a single maximum 0.20457 at dt = 2.4645, and then falls
    # to 0".  Printed to 5 digits.
    A = analyse(*d1_sweep(0.5, "posterior"))
    assert A["L_minus"] == pytest.approx(0.09, abs=1e-12)
    assert len(A["turns"]) == 1
    turn = A["turns"][0]
    assert turn["kind"] == "max"
    assert turn["theta"] == pytest.approx(2.4645, abs=1e-3)
    assert turn["value"] == pytest.approx(0.20457, abs=1e-5)
    assert A["unresolved"] == []


def test_d1_worked_example_posterior_classes():
    # Numerical result 6.21, D1 posterior row: classes found are
    # Empty, lower ray, window -- all three occur in the worked
    # example as R2 varies.
    A = analyse(*d1_sweep(0.5, "posterior"))
    assert name(classify(A, 0.05)["class"]) == "lower ray"
    out = classify(A, 0.15)
    assert name(out["class"]) == "window"
    lo, hi = out["components"][0]
    assert 10.0 ** lo < 2.4645 < 10.0 ** hi
    assert name(classify(A, 0.21)["class"]) == "Empty"


def test_d1_excess_edge_is_100_posterior():
    # Propositions 6.15 + 6.13: at R2 = F the excess set is the lower
    # ray (0, dtE) with tanh(G dtE / 2) = F Pi dtE; the thesis's
    # worked example gives dtE = 100 "to 20 digits".
    A = analyse(*d1_sweep(0.5, "posterior"))
    out = classify(A, F)
    assert name(out["class"]) == "lower ray"
    assert out["components"][0][1] == pytest.approx(2.0, abs=1e-9)


def test_d1_worked_example_averaged():
    # Thesis, section 6.5: the averaged error "crosses F at
    # dtE = 100 (to 20 digits), dips to 0.0099875 at dt = 200 (a dip
    # of 0.125%), and returns to F from below".  The dip value and
    # location are printed; the two-rays class at R2 = 0.00999 is
    # Proposition 6.20's conclusion at those printed values.
    # grid_lo=-8 per the module's averaged-grid note.
    A = analyse(*d1_sweep(0.5, "averaged"), grid_lo=-8)
    assert len(A["turns"]) == 1
    turn = A["turns"][0]
    assert turn["kind"] == "min"
    assert turn["theta"] == pytest.approx(200.0, abs=1.0)
    assert turn["value"] == pytest.approx(0.0099875, abs=5e-8)
    out = classify(A, F)
    assert name(out["class"]) == "lower ray"
    assert out["components"][0][1] == pytest.approx(2.0, abs=1e-6)
    out = classify(A, 0.00999)
    assert name(out["class"]) == "two rays"
    lo1, hi1 = out["components"][0]
    lo2, hi2 = out["components"][1]
    assert 10.0 ** hi1 < 200.0 < 10.0 ** lo2


def test_d1_prior_excess_edge_via_factored_gap():
    # The prior shares the excess set (Lemma 6.14), but in the
    # worked example its float curve is F to machine precision well
    # before dt = 100, so the edge is located on the factored gap
    # a^2 (P+ - F) instead: its root is dtE = 100.
    assert float(prior_gap(50.0, "D1", 0.5)) > 0.0
    assert float(prior_gap(200.0, "D1", 0.5)) < 0.0
    root = brentq(lambda d: float(prior_gap(d, "D1", 0.5)),
                  90.0, 110.0, xtol=1e-12)
    assert root == pytest.approx(100.0, abs=1e-6)


def test_prop_620_prior_two_rays_constructed():
    # Computed consequence of Proposition 6.20 (not a printed
    # value): at Pi = 100 the prior's minimum below F sits at
    # dt ~ 1.27, where a^2 is still O(1), so the float curve itself
    # resolves the dip and the two rays.  G = 3 > 2 F Pi = 2.
    A = analyse(*d1_sweep(3.0, "prior", Pi=100.0))
    assert len(A["turns"]) == 1
    turn = A["turns"][0]
    assert turn["kind"] == "min" and turn["value"] < F
    assert name(classify(A, F)["class"]) == "lower ray"
    assert name(classify(A, 0.0099)["class"]) == "two rays"


def test_d1_below_threshold_max_min_shape():
    # Thesis, section 6.5: "G = 0.019, lam = 1, Sig = 0.01, Pi = 1
    # gives a maximum, then a minimum below the starting value" for
    # the averaged error, at G < 2 F Pi = 0.02 -- Proposition 6.20's
    # condition is sufficient, not necessary.  And by Proposition
    # 6.15 the excess set is Empty at this G.
    A = analyse(*d1_sweep(0.019, "averaged"), grid_lo=-8)
    assert [t["kind"] for t in A["turns"]] == ["max", "min"]
    start = float(sigma2(0.019, 1.0, 1.0, 0.01))
    assert A["turns"][1]["value"] < start
    assert name(classify(A, F)["class"]) == "Empty"
    A_post = analyse(*d1_sweep(0.019, "posterior"))
    assert name(classify(A_post, F)["class"]) == "Empty"


# ------------------------------------------------------------------ D2


def test_d2_excess_edge_formula():
    # Proposition 6.16: at c = Pi = Pi0 = 1 (kappa = 100 > 2) the
    # excess set is the lower ray dt < dtE with
    # dtE = (c - 2 F Pi0) / ((2 - c) F Pi) = 0.98 / 0.01 = 98,
    # shared by all three metrics (Lemma 6.14).
    A = analyse(*d2_sweep(1.0, 1.0, "posterior"))
    out = classify(A, F)
    assert name(out["class"]) == "lower ray"
    assert out["components"][0][1] == pytest.approx(LOG(98.0), abs=1e-9)
    A = analyse(*d2_sweep(1.0, 1.0, "averaged"), grid_lo=-8)
    out = classify(A, F)
    assert name(out["class"]) == "lower ray"
    assert out["components"][0][1] == pytest.approx(LOG(98.0), abs=1e-9)


def test_d2_excess_empty_below_kappa_2():
    # Proposition 6.16: kappa = c / (F Pi0) = 1 <= 2 at c = 0.01, so
    # the excess set is Empty.
    A = analyse(*d2_sweep(0.01, 1.0, "posterior"))
    assert name(classify(A, F)["class"]) == "Empty"
    A = analyse(*d2_sweep(0.01, 1.0, "averaged"), grid_lo=-8)
    assert name(classify(A, F)["class"]) == "Empty"


def test_d2_c3_warning_example():
    # Thesis, Proposition 6.16's printed warning example (outside
    # the model's 0 < c < 2 range): "with lam = 1, Sig = 0.01,
    # Pi = Pi0 = 1 and c = 3, P+ > F at every dt, and P+ -> 4F".
    dt = np.logspace(-6, 6, 400)
    assert np.all(p_d2(dt, 3.0, 1.0, "posterior") > F)
    assert float(p_d2(1e10, 3.0, 1.0, "posterior")) == pytest.approx(
        4.0 * F, abs=1e-7)


# ------------------------------------------------------------------ D3


def test_d3_excess_condition_agrees_with_direct():
    # Proposition 6.17's closed condition must reproduce the direct
    # computation P+ > F exactly (it is the same algebra, derived in
    # the thesis from Lemma 6.14 and Q(T) < 0).
    dt = np.logspace(-4, 2, 500)
    for rho in (1.5, 2.01, 2.02, 3.0, 10.0):
        cond = d3_excess_condition(dt, rho)
        direct = p_d3(dt, rho, "posterior") > F
        assert np.array_equal(cond, direct)


def test_d3_onset_band():
    # Proposition 6.17: with nu = 0.02, excess near dt = 0 holds iff
    # rho > 2 + nu.  At rho = 2 + nu exactly the first two orders
    # cancel and the difference is negative, so the boundary itself
    # has no excess near 0; the band 2 < rho <= 2 + nu (178 of the
    # thesis's 1,000 census sets) has none either.
    dt = np.logspace(-6, -2, 400)
    for rho in (2.01, 2.02):
        assert not d3_excess_condition(dt, rho).any()
    for rho in (2.05, 3.0):
        assert d3_excess_condition(dt, rho).any()


def test_d3_m_satisfies_thesis_Q():
    # Proposition 6.17's Q(m) = m^2 + s (1 - rho phi) m - s rho phi,
    # transcribed independently here; the module's m must be its
    # positive root and give the module's gain via L = m / (1 + m).
    dt = np.logspace(-2, 2, 50)
    for rho in (1.5, 3.0, 10.0):
        m = d3_m(dt, rho)
        a2 = np.exp(-2.0 * dt)
        s = 1.0 - a2
        phi = F * dt                       # Pi = 1
        Q = m ** 2 + s * (1.0 - rho * phi) * m - s * rho * phi
        assert np.all(np.abs(Q) < 1e-9)
        assert m / (1.0 + m) == pytest.approx(gain_d3(dt, rho), rel=1e-12)


def test_d3_posterior_excess_census_spot():
    # Numerical result 6.21, as printed: "The D3 excess set at
    # R2 = F (posterior) was a lower ray or Empty in 1,000 of 1,000
    # sets."  Spot check at three rho: below onset Empty, above
    # onset lower ray.
    assert name(classify(analyse(*d3_sweep(1.5, "posterior")), F)
                ["class"]) == "Empty"
    for rho in (3.0, 10.0):
        assert name(classify(analyse(*d3_sweep(rho, "posterior")), F)
                    ["class"]) == "lower ray"


# ------------------------------------------- 6.18 limits, 6.19 optimal


def test_prop_618_small_dt_limits():
    # Proposition 6.18, dt -> 0 column: every family tends to its
    # continuous-time error, evaluated here through kfclass.core's
    # own sigma2 (the repo's continuous formulas, not this module's).
    dt = 1e-7
    assert float(p_d1(dt, 0.5, "posterior")) == pytest.approx(
        float(sigma2(0.5, 1.0, 1.0, 0.01)), rel=1e-5)
    assert float(p_d2(dt, 1.0, 1.0, "posterior")) == pytest.approx(
        float(sigma2(1.0, 1.0, 1.0, 0.01)), rel=1e-5)
    G_rho = -1.0 + np.sqrt(1.0 + 2.0 * 3.0 * 0.01 * 1.0)
    assert float(p_d3(dt, 3.0, "posterior")) == pytest.approx(
        float(sigma2(G_rho, 1.0, 1.0, 0.01)), rel=1e-5)
    assert float(p_sampled_optimal(dt, "posterior")) == pytest.approx(
        sigma_star2(1.0), rel=1e-5)


def test_prop_618_large_dt_limits():
    # Proposition 6.18, dt -> inf column: D2 posterior tends to
    # (1 - c)^2 F; D1 prior tends to F from below; D3 posterior
    # tends to 0.
    assert float(p_d2(1e7, 0.5, 1.0, "posterior")) == pytest.approx(
        0.25 * F, abs=1e-7)
    # D1 prior -> F from below (Proposition 6.18): the approach is
    # through the gap a^2 (P+ - F), which is ~e^{-2 dt} deep, so the
    # float value of P- is exactly F long before dt = 1e7; the
    # direction of approach is asserted on the factored gap.
    assert float(p_d1(1e7, 0.5, "prior")) == F
    assert float(prior_gap(150.0, "D1", 0.5)) < 0.0
    assert float(p_d3(1e7, 3.0, "posterior")) == pytest.approx(0.0, abs=1e-6)


def test_thm_619_monotonicity():
    # Theorem 6.19: posterior strictly decreasing, prior and
    # averaged strictly increasing along dt.  Checked on
    # [1e-3, 10], where all three are resolved in float; beyond
    # that the prior and averaged saturate at F.
    dt = np.logspace(-3, 1, 400)
    assert np.all(np.diff(p_sampled_optimal(dt, "posterior")) < 0.0)
    assert np.all(np.diff(p_sampled_optimal(dt, "prior")) > 0.0)
    assert np.all(np.diff(p_sampled_optimal(dt, "averaged")) > 0.0)


def test_thm_619_classes():
    # Theorem 6.19's stated classes: posterior lower ray (R2 <
    # sigma_*^2) or Empty (R2 >= sigma_*^2); prior and averaged All
    # (R2 <= sigma_*^2), upper ray (sigma_*^2 < R2 < F), Empty
    # (R2 >= F).  sigma_*^2 = 0.0099505 at the defaults.
    A = analyse(*optimal_sweep("posterior"))
    assert len(A["turns"]) == 0
    assert name(classify(A, 0.005)["class"]) == "lower ray"
    assert name(classify(A, 0.00999)["class"]) == "Empty"
    for metric in ("prior", "averaged"):
        A = analyse(*optimal_sweep(metric), grid_lo=-8, grid_hi=8)
        assert len(A["turns"]) == 0
        assert name(classify(A, 0.0099)["class"]) == "All"
        assert name(classify(A, 0.00997)["class"]) == "upper ray"
        assert name(classify(A, 0.02)["class"]) == "Empty"


# ------------------------------------------------------- derivative check


def test_sweep_derivatives_match_finite_differences():
    # Computed consequence (internal consistency): each sweep's
    # analytic df against a central difference of its own f, on
    # dt in [1e-2, 1e2] where both are resolved.
    rng = np.random.default_rng(7)
    sweeps = [
        d1_sweep(0.5, "posterior"), d1_sweep(0.5, "prior"),
        d1_sweep(0.5, "averaged"), d2_sweep(1.3, 2.0, "posterior"),
        d2_sweep(1.3, 2.0, "averaged"), d3_sweep(3.0, "posterior"),
        d3_sweep(3.0, "prior"), optimal_sweep("posterior"),
        optimal_sweep("averaged"), fixed_gain_sweep(0.3, "averaged"),
    ]
    h = 1e-6
    for f, df in sweeps:
        xs = 10.0 ** rng.uniform(-2, 2, 10)
        num = (f(xs * (1.0 + h)) - f(xs * (1.0 - h))) / (2.0 * h * xs)
        ana = df(xs)
        err = np.max(np.abs(num - ana) / np.maximum(1e-6, np.abs(ana)))
        assert err < 1e-3


# ------------------------------------------- Conjecture 6.22 (evidence)


def _census_turn_counts():
    """Turning-point counts over the census sets, grid [1e-6, 1e6]."""
    counts = {}
    for G, Pi in ((0.019, 1.0), (0.1, 1.0), (0.5, 1.0), (2.0, 1.0),
                  (3.0, 100.0), (0.5, 100.0)):
        for metric in METRICS:
            A = analyse(*d1_sweep(G, metric, Pi=Pi),
                        grid_lo=-6, grid_hi=6)
            counts[("D1", G, Pi, metric)] = len(A["turns"])
    for c, Pi0 in ((0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 5.0),
                   (1.9, 2.0)):
        for metric in METRICS:
            A = analyse(*d2_sweep(c, Pi0, metric), grid_lo=-6, grid_hi=6)
            counts[("D2", c, Pi0, metric)] = len(A["turns"])
    for rho in (1.5, 3.0, 10.0):
        for metric in METRICS:
            A = analyse(*d3_sweep(rho, metric), grid_lo=-6, grid_hi=6)
            counts[("D3", rho, metric)] = len(A["turns"])
    return counts


def test_conjecture_6_22_evidence_d1():
    # NUMERICAL EVIDENCE ONLY for Conjecture 6.22 (at most two
    # turning points along dt), D1 sets: the computed counts match
    # the conjecture's direction.  This is not a proof; the
    # conjecture is open (thesis, Chapter 9).
    counts = {k: v for k, v in _census_turn_counts().items()
              if k[0] == "D1"}
    assert counts
    assert max(counts.values()) <= 2
    # The thesis's own G = 0.019 averaged example attains the bound.
    assert counts[("D1", 0.019, 1.0, "averaged")] == 2


def test_conjecture_6_22_evidence_d2_d3():
    # NUMERICAL EVIDENCE ONLY for Conjecture 6.22, D2 and D3 sets:
    # computed counts match the conjecture's direction (<= 2).  Not
    # a proof.
    counts = {k: v for k, v in _census_turn_counts().items()
              if k[0] in ("D2", "D3")}
    assert counts
    assert max(counts.values()) <= 2
