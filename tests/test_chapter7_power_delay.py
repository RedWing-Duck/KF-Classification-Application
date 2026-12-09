"""Tests for the Chapter 7 applications (thesis sections 7.3 and 7.4).

Witness policy, following the rest of the repo:

* Printed-value reproductions use values printed in the thesis
  itself: Proposition 7.11's worked example (P(0) = 0.0099505,
  P(1/e) = 0.0099763 at lam = 1, Sig = 0.01, Pi = 1), and the
  section 6.2 / Figure B.7 example read through section 7.3's
  beta = 1 identification (lam = 1, Sig = 0.01, v = 0.05, i.e.
  K = 2v = 0.1: Pmax = 0.008333, window (0.091673, 10.908327) at
  R2 = 0.8 * Pmax).
* Everything else is a *computed consequence* of the thesis's
  formulas and is labelled as such: the beta = 3/2 window, the
  beta = 0 / beta = 1 equivalences with the section 6 modules
  (exact algebra, checked numerically), the Proposition 7.10
  duality identity, and the Theorem 7.8 boundary limits.
"""

import numpy as np
import pytest

from applications.chapter7_power_delay import (
    delay_sweep,
    p_delay,
    p_delay_sweep,
    p_power_family,
    power_sweep,
    sigma_star2,
)
from applications.correlated_noise import p_matched_power, p_matched_variance
from kfclass.core import analyse, classify, name

# ---------------------------------------------------------------- 7.4 delay


def test_prop_711_printed_values():
    # Thesis, section 7.4 worked example (lam = 1, Sig = 0.01, Pi = 1):
    # "P(0) = 0.0099505 and P(1/e) = 0.0099763", printed to 7 digits.
    assert float(p_delay(0.0)) == pytest.approx(0.0099505, abs=5e-8)
    assert float(p_delay(np.exp(-1.0))) == pytest.approx(0.0099763, abs=5e-8)
    # Along the sweep, the maximum sits at theta = 1, where d = 1/e.
    assert float(p_delay_sweep(1.0)) == pytest.approx(0.0099763, abs=5e-8)
    assert float(p_delay_sweep(0.0 + 1e-12)) == pytest.approx(0.0099505, abs=5e-8)


def test_prop_711_classes_along_theta():
    # Proposition 7.11: classes along theta are All (R2 <= sigma_*^2),
    # window (sigma_*^2 < R2 < P(1/e)), Empty (R2 >= P(1/e)); both
    # endpoint limits are sigma_*^2.  The window *edges* below are a
    # computed consequence of the printed curve, not printed values.
    f, df = delay_sweep()
    A = analyse(f, df)
    assert len(A["turns"]) == 1
    turn = A["turns"][0]
    assert turn["theta"] == pytest.approx(1.0, rel=1e-9)
    assert turn["value"] == pytest.approx(0.0099763, abs=5e-8)
    assert A["L_minus"] == pytest.approx(sigma_star2(1.0), rel=1e-12)
    assert A["L_plus"] == pytest.approx(sigma_star2(1.0), rel=1e-12)

    assert name(classify(A, 0.00994)["class"]) == "All"
    out = classify(A, 0.00996)
    assert name(out["class"]) == "window"
    (lo, hi), = [(10.0 ** a, 10.0 ** b) for a, b in out["components"]]
    assert lo == pytest.approx(0.120229, rel=1e-4)
    assert hi == pytest.approx(3.487884, rel=1e-4)
    assert name(classify(A, 0.00999)["class"]) == "Empty"


# ------------------------------------------------------- 7.3 power family


def test_beta1_is_section62_printed_example():
    # Section 7.3 at beta = 1 is section 6.2 with K = 2v.  The
    # thesis's section 6.2 / Figure B.7 example (lam = 1, Sig = 0.01,
    # v = 0.05): Pmax = 0.008333 at tau = 1, window at R2 = 0.8 Pmax
    # equal to (0.091673, 10.908327).  Printed values, 6 digits.
    pmax = float(p_power_family(1.0, 1.0, K=0.1, Sig=0.01))
    assert pmax == pytest.approx(0.008333, abs=5e-7)

    f, df = power_sweep(1.0, K=0.1, Sig=0.01)
    A = analyse(f, df)
    assert len(A["turns"]) == 1
    assert A["turns"][0]["value"] == pytest.approx(pmax, rel=1e-9)
    out = classify(A, 0.8 * (0.01 * 0.05 / (0.01 + 0.05)))
    assert name(out["class"]) == "window"
    (lo, hi), = [(10.0 ** a, 10.0 ** b) for a, b in out["components"]]
    assert lo == pytest.approx(0.091673, rel=1e-5)
    assert hi == pytest.approx(10.908327, rel=1e-5)


def test_beta1_matches_matched_variance_module():
    # Exact algebra (section 7.3: beta = 1 is matched variance,
    # K = 2v), checked numerically against the section 6.2 module.
    for tau in (0.05, 0.5, 1.0, 3.0, 20.0):
        assert float(p_power_family(tau, 1.0, K=0.1, Sig=0.01)) == pytest.approx(
            float(p_matched_variance(tau, Sig=0.01, v=0.05)), rel=1e-12)


def test_beta0_matches_matched_power_module():
    # Exact algebra (section 7.3: beta = 0 is matched zero-frequency
    # power, K = 1/Pi), checked numerically against section 6.1.
    for tau in (0.1, 1.0, 10.0):
        assert float(p_power_family(tau, 0.0, K=1.0, Sig=0.01)) == pytest.approx(
            float(p_matched_power(tau, Sig=0.01, Pi=1.0)), rel=1e-12)


def test_beta_three_halves_window_computed_consequence():
    # Computed consequence of Theorem 7.8(3) / 7.9 -- the thesis
    # prints no numbers for beta = 3/2.  The peak value and window
    # edges are computed by this module and the classifier; the
    # assertions pin the computed values so regressions show.
    f, df = power_sweep(1.5, K=2.0, Sig=0.01)
    A = analyse(f, df)
    assert len(A["turns"]) == 1
    assert A["unresolved"] == []
    pmax = A["turns"][0]["value"]
    assert pmax == pytest.approx(0.00992375, abs=1e-7)
    out = classify(A, 0.8 * pmax)
    assert name(out["class"]) == "window"
    (lo, hi), = [(10.0 ** a, 10.0 ** b) for a, b in out["components"]]
    assert lo == pytest.approx(0.0420951, rel=1e-4)
    assert hi == pytest.approx(17102.387, rel=1e-4)


def test_beta_one_half_single_turn():
    # Theorem 7.9: exactly one turning point (a maximum) throughout
    # the band; checked at the band's other half too.
    f, df = power_sweep(0.5, K=1.0, Sig=0.01)
    A = analyse(f, df)
    assert len(A["turns"]) == 1
    assert A["turns"][0]["kind"] == "max"
    assert A["unresolved"] == []


def test_prop_710_duality():
    # Proposition 7.10 (printed identity, checked numerically):
    # P_{beta,K}(tau) = P_{2-beta, K lam^(2-2beta)}(1/(lam^2 tau)).
    for beta, K, lam, tau in ((0.5, 1.7, 1.0, 3.0),
                              (1.5, 0.3, 1.0, 0.2),
                              (0.5, 1.7, 2.0, 3.0)):
        lhs = float(p_power_family(tau, beta, K=K, lam=lam, Sig=0.01))
        rhs = float(p_power_family(1.0 / (lam ** 2 * tau), 2.0 - beta,
                                   K=K * lam ** (2.0 - 2.0 * beta),
                                   lam=lam, Sig=0.01))
        assert lhs == pytest.approx(rhs, rel=1e-12)


def test_beta2_boundary_monotone_to_sigma_star():
    # Theorem 7.8(2) and the paragraph after it: at beta = 2, P is
    # non-decreasing and P -> sigma_*^2(lam^2/K) as tau -> inf
    # (here lam^2/K = 1), NOT to F.
    taus = (1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6)
    vals = [float(p_power_family(t, 2.0, K=1.0, Sig=0.01)) for t in taus]
    assert vals == sorted(vals)
    assert vals[-1] == pytest.approx(sigma_star2(1.0), abs=1e-8)
    # On the resolved grid (see the module's grid note): no turning
    # point, and the classes are the ordered ones.
    f, df = power_sweep(2.0, K=1.0, Sig=0.01)
    A = analyse(f, df, grid_hi=8.0)
    assert A["turns"] == []
    assert name(classify(A, 0.005)["class"]) == "upper ray"
    assert name(classify(A, 0.02)["class"]) == "Empty"


def test_beta_negative_boundary_monotone_from_F():
    # Theorem 7.8(1) and the paragraph after it: for beta < 0, P is
    # non-increasing and P -> F as tau -> 0.
    taus = (1e-8, 1e-4, 1.0, 1e4)
    vals = [float(p_power_family(t, -0.5, K=1.0, Sig=0.01)) for t in taus]
    assert vals == sorted(vals, reverse=True)
    assert vals[0] == pytest.approx(0.01, abs=1e-8)  # F = Sig/lam
    f, df = power_sweep(-0.5, K=1.0, Sig=0.01)
    A = analyse(f, df, grid_lo=-12.0)
    assert A["turns"] == []
    assert name(classify(A, 0.005)["class"]) == "lower ray"


def test_beta_above_2_limit_is_F():
    # Theorem 7.8, following paragraph: for beta > 2, P -> F as
    # tau -> inf (approached like tau^(2-beta)).
    assert float(p_power_family(1e6, 2.5, K=1.0, Sig=0.01)) == pytest.approx(
        0.01, abs=1e-6)
