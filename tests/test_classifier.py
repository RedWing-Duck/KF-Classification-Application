"""Tests for the failure-set classifier.

The classification rows are taken from the verification record
``classification/results/t8_3.json`` of the Bounded-Failure-Window
repository (Proposition 4.3 cases P1/P2/P3 and the Proposition 4.5
coupling case).  Each row's R2 and expected class name are copied from
that record; a row passes only if the classifier reproduces it.
"""

import numpy as np
import pytest

from kfclass import (
    analyse, classify, coupling_sweep, g_star, name, prior_sweep, sigma2,
)


@pytest.fixture(scope="module")
def prior_analyses():
    return {Pi: analyse(*prior_sweep(Pi, 1.0)) for Pi in (500.0, 60.0, 1.0)}


@pytest.fixture(scope="module")
def coupling_analysis():
    return analyse(*coupling_sweep(1.0, 1.0))


# (Pi, R2, expected) -- Proposition 4.3 prior-sweep rows from t8_3.json
PROP42_ROWS = [
    (500.0, 0.00275, "All"),
    (500.0, 0.00775, "upper ray"),
    (500.0, 0.015, "Empty"),
    (60.0, 0.004026997478492772, "All"),
    (60.0, 0.008610330811826106, "two rays"),
    (60.0, 0.009583333333333333, "upper ray"),
    (60.0, 0.015, "Empty"),
    (1.0, 0.004975246918103915, "All"),
    (1.0, 0.009975246918103916, "two rays"),
    (1.0, 0.1325, "lower ray"),
    (1.0, 0.3825, "Empty"),
]

# (R2, expected) -- Proposition 4.5 coupling rows from t8_3.json
PROP52_ROWS = [
    (0.004975246918103915, "All"),
    (0.009975246918103916, "two rays"),
    (0.015, "upper ray"),
    (0.01, "upper ray"),
]


@pytest.mark.parametrize("Pi,R2,expected", PROP42_ROWS)
def test_prop42_prior_rows(prior_analyses, Pi, R2, expected):
    got = name(classify(prior_analyses[Pi], R2)["class"])
    assert got == expected


@pytest.mark.parametrize("R2,expected", PROP52_ROWS)
def test_prop52_coupling_rows(coupling_analysis, R2, expected):
    got = name(classify(coupling_analysis, R2)["class"])
    assert got == expected


def test_g_star_minimises_sigma2():
    """g_star(Pi) is the minimiser of sigma2 over G (dense grid check)."""
    for Pi in (0.5, 1.0, 10.0, 60.0, 500.0):
        Gs = g_star(Pi)
        grid = np.linspace(1e-6, 3 * Gs + 1.0, 20001)
        vals = sigma2(grid, Pi)
        assert sigma2(Gs, Pi) <= vals.min() + 1e-12
        assert abs(grid[np.argmin(vals)] - Gs) < 0.01 * (Gs + 1.0)


def test_sigma2_at_g_star():
    """At the optimal gain, sigma2(g_star(Pi), Pi) equals g_star(Pi)/Pi
    for the worked example lam=1, sig=0.01 (thesis identity)."""
    for Pi in (1.0, 60.0, 500.0):
        assert sigma2(g_star(Pi), Pi) == pytest.approx(g_star(Pi) / Pi, rel=1e-12)
