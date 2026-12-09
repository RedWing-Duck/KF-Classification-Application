"""Tests for the interval-certification module (Phase 2).

See audits/INTERVAL-CERTIFICATION.md for the design and the exact
guarantee wording.  These tests check:

- the Interval arithmetic itself (enclosure against exact rational
  arithmetic, the dependency example, the zero-endpoint sign rule
  the scan's underflow detection keys on);
- the equivalence gate: the certified scan agrees with the float
  ``analyse`` on every case the suite exercises for the supported
  families — same turning points (the float location inside the
  certified bracket), same classes at the Prop 4.3 / 4.5 rows and
  at the showcase four-shapes parameters;
- the two adversarial cases from the 2026-12-09 review: the narrow
  peak (sigma = 0.0004 dex) and Pi = 1e80.
"""

from fractions import Fraction

import numpy as np
import pytest

from kfclass import core
from kfclass.core import analyse, classify, name
from kfclass.interval import (
    CERTIFIED_FAMILIES, Interval, analyse_certified, certified_scan,
    certified_sweep, _sech2_iv,
)


# ------------------------------------------------------- Interval basics
def _rand_pair(rng):
    a, b = sorted(rng.uniform(-100, 100, 2))
    return Interval(a, b)


def test_interval_ops_contain_exact_results():
    rng = np.random.default_rng(20261209)
    for _ in range(200):
        X, Y = _rand_pair(rng), _rand_pair(rng)
        xa, xb, ya, yb = (Fraction(v) for v in (X.lo, X.hi, Y.lo, Y.hi))
        for iv, exact_lo, exact_hi in [
            (X + Y, xa + ya, xb + yb),
            (X - Y, xa - yb, xb - ya),
            (X * Y, min(xa * ya, xa * yb, xb * ya, xb * yb),
             max(xa * ya, xa * yb, xb * ya, xb * yb)),
        ]:
            assert Fraction(iv.lo) <= exact_lo
            assert Fraction(iv.hi) >= exact_hi
        if not Y.contains_zero():
            qs = [xa / ya, xa / yb, xb / ya, xb / yb]
            iv = X / Y
            assert Fraction(iv.lo) <= min(qs)
            assert Fraction(iv.hi) >= max(qs)


def test_interval_dependency_example():
    # The textbook dependency example: X - X is not 0.
    X = Interval(1.0, 2.0)
    D = X - X
    assert D.lo <= -1.0 and D.hi >= 1.0 and D.contains_zero()


def test_interval_division_by_zero_containing_is_whole_line():
    D = Interval(1.0, 2.0) / Interval(-1.0, 1.0)
    assert D.lo == -np.inf and D.hi == np.inf


def test_interval_sqrt_enclosure():
    rng = np.random.default_rng(7)
    for _ in range(100):
        v = float(rng.uniform(0, 1e6))
        S = Interval(v).sqrt()
        assert Fraction(S.lo) ** 2 <= Fraction(v) or S.lo == 0.0
        assert Fraction(S.hi) ** 2 >= Fraction(v)


def test_interval_exp_underflow_has_exact_zero_lower_endpoint():
    E = Interval(-1000.0, -900.0).exp()
    assert E.lo == 0.0
    assert 0.0 < E.hi < 1e-300
    E1 = Interval(0.0).exp()
    assert E1.lo <= 1.0 <= E1.hi


def test_interval_mul_keeps_zero_endpoint_on_its_sign_side():
    # Product of a non-negative and a non-positive interval: the
    # upper end is <= 0 mathematically; widening must not push it
    # to a positive subnormal (that artifact would make every
    # underflowed derivative enclosure straddle 0 undecidably).
    P = Interval(0.0, 1e-320) * Interval(-3.0, -2.0)
    assert P.hi == 0.0 and P.lo < 0.0
    Q = Interval(0.0, 1e-320) * Interval(2.0, 3.0)
    assert Q.lo == 0.0 and Q.hi > 0.0


def test_interval_pow10_underflow_lower_endpoint_is_zero():
    P = Interval(-400.0, -390.0).pow10()
    assert P.lo == 0.0 and P.hi > 0.0


def test_interval_tanh_enclosure():
    T = Interval(-1.0, 1.0).tanh()
    xs = np.linspace(-1, 1, 41)
    assert T.lo <= min(np.tanh(xs)) and T.hi >= max(np.tanh(xs))
    assert -1.0 <= T.lo and T.hi <= 1.0


# ------------------------------------------------------- certified API
def test_certified_registry_contents():
    assert set(CERTIFIED_FAMILIES) == {
        "prior", "coupling", "tanh", "exp", "hill",
        "precision", "hill_precision"}


def test_certified_unknown_family_refused_loudly():
    with pytest.raises(ValueError, match="no certified interval"):
        analyse_certified("relay", Pi=1.0)
    with pytest.raises(ValueError, match="no certified interval"):
        certified_sweep(core.prior_sweep)  # a builder is not a name


def _assert_turns_match(cert_analysis, float_analysis):
    ct, ft = cert_analysis["turns"], float_analysis["turns"]
    assert len(ct) == len(ft), (ct, ft)
    for c, f in zip(ct, ft):
        assert c["kind"] == f["kind"]
        assert c["x_lo"] - 1e-6 <= f["x"] <= c["x_hi"] + 1e-6
        assert c["verified"]


def _assert_classes_match(cert_analysis, float_analysis, r2_values):
    for R2 in r2_values:
        got = name(classify(cert_analysis, R2)["class"])
        want = name(classify(float_analysis, R2)["class"])
        assert got == want, f"R2={R2}: certified {got} != float {want}"


def _interior_r2_values(float_analysis):
    crits = sorted(set(core.critical(float_analysis)))
    vals = [crits[0] * 0.5, crits[-1] * 2.0]
    vals += [0.5 * (a + b) for a, b in zip(crits[:-1], crits[1:])]
    return vals


# ------------------------------------------------- equivalence: Prop rows
PROP42 = {500.0: [(0.00275, "All"), (0.00775, "upper ray"),
                  (0.015, "Empty")],
          60.0: [(0.004026997478492772, "All"),
                 (0.008610330811826106, "two rays"),
                 (0.009583333333333333, "upper ray"), (0.015, "Empty")],
          1.0: [(0.004975246918103915, "All"),
                (0.009975246918103916, "two rays"),
                (0.1325, "lower ray"), (0.3825, "Empty")]}
PROP52 = [(0.004975246918103915, "All"), (0.009975246918103916, "two rays"),
          (0.015, "upper ray"), (0.01, "upper ray")]


@pytest.fixture(scope="module")
def prior_certified():
    return {Pi: analyse_certified("prior", Pi=Pi)
            for Pi in (500.0, 60.0, 1.0)}


@pytest.fixture(scope="module")
def prior_float():
    return {Pi: analyse(*core.prior_sweep(Pi, 1.0))
            for Pi in (500.0, 60.0, 1.0)}


@pytest.mark.parametrize("Pi", [500.0, 60.0, 1.0])
def test_equivalence_prior_turns_and_rows(prior_certified, prior_float, Pi):
    R = prior_certified[Pi]
    A = R["analysis"]
    assert R["fully_certified"] and A["fully_certified"]
    _assert_turns_match(A, prior_float[Pi])
    for R2, expected in PROP42[Pi]:
        assert name(classify(A, R2)["class"]) == expected
    _assert_classes_match(A, prior_float[Pi],
                          _interior_r2_values(prior_float[Pi]))


@pytest.fixture(scope="module")
def coupling_certified():
    return analyse_certified("coupling", Pi=1.0, Pi0=1.0)


def test_equivalence_coupling_rows(coupling_certified):
    A = coupling_certified["analysis"]
    Af = analyse(*core.coupling_sweep(1.0, 1.0))
    assert coupling_certified["fully_certified"] and A["fully_certified"]
    _assert_turns_match(A, Af)
    for R2, expected in PROP52:
        assert name(classify(A, R2)["class"]) == expected


# ------------------------------------------- equivalence: showcase shapes
def test_four_shapes_classes_and_certification():
    cases = [
        ("coupling", dict(Pi=1.0, Pi0=1.0), 0.015, "upper ray"),
        ("precision", dict(Pi0=1.0), 0.03, "window"),
        ("prior", dict(Pi=60.0), 0.008610330811826106, "two rays"),
        ("hill_precision", dict(Pi0=20.0), 0.0099, "mixed (1, 0, 1)"),
    ]
    for family, params, R2, expected in cases:
        R = analyse_certified(family, **params)
        A = R["analysis"]
        assert R["fully_certified"] and A["fully_certified"], family
        assert name(classify(A, R2)["class"]) == expected, family


# -------------------------------------- equivalence: saturating families
@pytest.mark.parametrize("family,tail_edge", [("tanh", -2.75),
                                              ("exp", -3.0)])
def test_saturating_family_pi1(family, tail_edge):
    R = analyse_certified(family, Pi=1.0)
    A = R["analysis"]
    builder = getattr(core, f"{family}_sweep")
    Af = analyse(*builder(1.0))
    _assert_turns_match(A, Af)
    _assert_classes_match(A, Af, _interior_r2_values(Af))
    # The deep-underflow tail is reported unresolved, with the
    # underflow reason, and no part of it is certified empty.
    assert R["unresolved"], family
    assert all("underflow" in u["reason"] for u in R["unresolved"])
    for lo, hi in R["certified_empty"]:
        assert lo >= tail_edge, (family, lo, hi)
    assert not A["fully_certified"]


def test_hill_family_pi1_fully_certified():
    R = analyse_certified("hill", Pi=1.0)
    A = R["analysis"]
    Af = analyse(*core.hill_sweep(1.0))
    assert R["fully_certified"] and A["fully_certified"]
    _assert_turns_match(A, Af)
    _assert_classes_match(A, Af, _interior_r2_values(Af))


def test_endpoint_limits_are_float_and_flagged_not_certified():
    R = analyse_certified("prior", Pi=60.0)
    A = R["analysis"]
    Af = analyse(*core.prior_sweep(60.0, 1.0))
    assert A["endpoint_limits_certified"] is False
    assert A["L_minus"] == Af["L_minus"] and A["L_plus"] == Af["L_plus"]


# ------------------------------------------------------- adversarial (a)
def _abs_iv(X):
    if X.lo >= 0.0:
        return X
    if X.hi <= 0.0:
        return Interval(-X.hi, -X.lo)
    return Interval(0.0, max(-X.lo, X.hi))


def test_adversarial_narrow_peak_never_certified_empty():
    # The Phase 1 regression construction (tests/
    # test_review_fixes_20261209.py): a Gaussian peak of width
    # sigma = 0.0004 dex centred mid-cell at x = 0.0125, on a
    # bounded background.  Its interval derivative is built from
    # the same Interval primitives.
    centre, sigma = 0.0125, 0.0004

    def df_iv(T):
        X = T.log10()
        d = (X - centre) / sigma
        E = (-d.sqr()).exp()
        bump = 0.02 * E * (-2.0 * (X - centre) / sigma ** 2)
        slope = 0.0005 * _sech2_iv(_abs_iv(X))
        return (slope + bump) / (T * np.log(10.0))

    S = certified_scan(df_iv, grid_lo=-1.0, grid_hi=1.0)
    # The peak is either enclosed as a (verified) turning point or
    # covered by an unresolved region — never certified empty.
    enclosed = any(t["run_lo"] <= centre <= t["run_hi"]
                   and t["kind"] == "max" and t["verified"]
                   for t in S["turns"])
    flagged = any(u["lo"] <= centre <= u["hi"] for u in S["unresolved"])
    assert enclosed or flagged
    assert not any(lo <= centre <= hi for lo, hi in S["certified_empty"])


# ------------------------------------------------------- adversarial (b)
@pytest.mark.parametrize("family", ["exp", "tanh"])
def test_adversarial_pi_1e80_nothing_certified(family):
    # At Pi = 1e80 the float derivative underflows on the whole
    # scanned range.  The certified scan must not certify the
    # transition region (or anything else) empty: the whole range
    # comes back unresolved with the underflow reason.
    R = analyse_certified(family, Pi=1e80)
    assert R["turns"] == []
    assert R["certified_empty"] == []
    assert len(R["unresolved"]) == 1
    u = R["unresolved"][0]
    assert u["lo"] <= -59.999 and u["hi"] >= 59.999
    assert "underflow" in u["reason"]
    assert not R["fully_certified"]


def test_adversarial_pi_1e80_hill_certifies_no_turning_point():
    # The Hill family at the same Pi: its scaled interval form does
    # not underflow, and the scan *proves* there is no turning
    # point in the scanned range (the float scan's upper-ray class
    # for this case rests on the endpoint limit, which is
    # separately not certified).
    R = analyse_certified("hill", Pi=1e80)
    assert R["fully_certified"]
    assert R["turns"] == []
    assert R["unresolved"] == []
    cover = sum(hi - lo for lo, hi in R["certified_empty"])
    assert cover == pytest.approx(120.0)
