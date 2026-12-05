"""Tests for the ControlSystems.jl alpha-beta(-gamma) audit.

Anchors: the two worked examples printed on the library's
synthesis documentation page -- the default gains at
alpha = 0.5 (beta ~ 0.1716, gamma ~ 0.0294), the critically
damped triple at s = 0.9 (0.271, 0.0285, 0.001), and the Kalata
defaults at alpha = 0.271 (beta = 0.0427, gamma = 0.0034) -- all
reproduced from the page's own documented formulas, with the
Kalata relation imported from the Saho audit (shared code, not a
second implementation).
"""

import numpy as np
import pytest

from audits.controlsystems_jl import (
    PUBLISHED, critically_damped_ab, critically_damped_abg,
    gamma_default, kalata_beta,
)
from audits.saho2016 import kalata_beta as saho_kalata_beta


def test_kalata_is_the_shared_implementation():
    assert kalata_beta is saho_kalata_beta


def test_defaults_at_half():
    assert float(kalata_beta(0.5)) == pytest.approx(
        PUBLISHED["beta_at_half"], abs=5e-5)
    assert gamma_default(0.5) == pytest.approx(
        PUBLISHED["gamma_at_half"], abs=5e-5)
    # The page's gamma formula, spelt out:
    assert gamma_default(0.5) == pytest.approx(
        float(kalata_beta(0.5)) ** 2 / (2 * 0.5), abs=1e-15)


def test_critically_damped_abg_at_s_0p9():
    a, b, g = critically_damped_abg(0.9)
    assert a == pytest.approx(PUBLISHED["cd_alpha"], abs=5e-5)
    assert b == pytest.approx(PUBLISHED["cd_beta"], abs=5e-5)
    assert g == pytest.approx(PUBLISHED["cd_gamma"], abs=5e-5)
    assert (a, b, g) == pytest.approx((0.271, 0.0285, 0.001),
                                      abs=1e-12)


def test_defaults_at_cd_alpha():
    assert float(kalata_beta(0.271)) == pytest.approx(
        PUBLISHED["beta_default_at_cd_alpha"], abs=5e-5)
    assert gamma_default(0.271) == pytest.approx(
        PUBLISHED["gamma_default_at_cd_alpha"], abs=5e-5)


def test_critically_damped_ab_and_page_condition():
    a, b = critically_damped_ab(0.9)
    assert (a, b) == pytest.approx((0.19, 0.01), abs=1e-12)
    # The page's stated condition for alpha_beta: 0 < beta <=
    # 2 - alpha.  The Kalata default satisfies it up to
    # alpha = 4 sqrt(3) - 6 = 0.9282...
    for alpha in np.linspace(0.01, 0.92, 92):
        assert 0.0 < float(kalata_beta(alpha)) <= 2.0 - alpha
    # ...and violates it above the crossover -- a discrepancy
    # within the page's own documentation, recorded in the audit
    # note rather than adjusted away.
    assert float(kalata_beta(0.95)) > 2.0 - 0.95
    cross = 4.0 * np.sqrt(3.0) - 6.0
    assert float(kalata_beta(cross)) == pytest.approx(2.0 - cross,
                                                      abs=1e-9)
