"""Tests for the Saho (2016) alpha-beta audit.

Anchors: the printed Benedict-Bordner and Kalata gain relations;
the stability region of Eq. (7); the predicted-error variance
index (closed form checked against an independent discrete
Lyapunov solution of the paper's error system -- the formula was
derived from the paper's Eqs. (1)-(3), the PDF text layer of
Eq. (5) being fragmented); and the printed design value
``beta = 0.417`` at ``a_d = 0.3``, reproduced by minimising the
paper's objective ``J``.
"""

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov

from audits.saho2016 import (
    PUBLISHED, benedict_bordner_beta, in_stability_region, kalata_beta,
    mv_alpha, optimal_gains, performance_index, sigma_p2_over_B,
)


def test_gain_relations_at_half():
    assert benedict_bordner_beta(0.5) == pytest.approx(1.0 / 6.0,
                                                       abs=1e-12)
    assert benedict_bordner_beta(0.5) == pytest.approx(0.166667,
                                                       abs=1e-6)
    assert kalata_beta(0.5) == pytest.approx(0.171573, abs=1e-5)
    assert kalata_beta(0.5) == pytest.approx(
        3.0 - 4.0 * np.sqrt(0.5), abs=1e-12)


def test_relations_inside_stability_region():
    for alpha in np.linspace(0.01, 0.99, 99):
        assert in_stability_region(alpha,
                                   float(benedict_bordner_beta(alpha)))
        assert in_stability_region(alpha, float(kalata_beta(alpha)))


def test_stability_region_boundaries():
    assert in_stability_region(0.5, 2.9)
    assert not in_stability_region(0.5, 3.0)   # beta = 4 - 2 alpha
    assert not in_stability_region(0.5, 0.0)
    assert not in_stability_region(0.0, 0.5)
    assert not in_stability_region(1.0, 0.5)


def _sigma_p2_lyapunov(alpha, beta):
    a, b = alpha, beta
    M = np.array([[(1 - a), (1 - a)], [-b, 1 - b]])
    Sigma = solve_discrete_lyapunov(M, np.outer([a, b], [a, b]))
    return float(np.array([1.0, 1.0]) @ Sigma @ np.array([1.0, 1.0]))


def test_sigma_p2_matches_lyapunov():
    for alpha, beta in [(0.5, 0.171573), (0.4371, 0.4164),
                        (0.3, 0.2), (0.8, 0.5), (0.2, 0.05),
                        (0.65, 0.3)]:
        assert sigma_p2_over_B(alpha, beta) == pytest.approx(
            _sigma_p2_lyapunov(alpha, beta), rel=1e-9)


def test_design_example_reproduces_printed_beta():
    alpha, beta, J = optimal_gains(PUBLISHED["a_d"])
    assert beta == pytest.approx(PUBLISHED["beta_design_printed"],
                                 abs=2e-3)
    # The minimiser lies on the paper's MV curve, as the paper's
    # Fig. 2 discussion asserts.
    assert alpha == pytest.approx(float(mv_alpha(beta)), abs=1e-3)
    # And it beats the gains either printed relation gives at
    # alpha = 0.5.
    assert J < performance_index(0.5, float(kalata_beta(0.5)),
                                 PUBLISHED["a_d"])
