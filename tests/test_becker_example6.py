"""Tests for the kalmanfilter.net Example 6 (Becker) audit.

Anchors: the setup and the five headline values printed on the
page (K_1 = 0.999999, K_2 = 0.5, K_10 = 0.1265, p(10,10) = 0.0013,
x_hat(10,10) = 49.999), with tolerances reflecting the page's own
display rounding -- K_2 is displayed as 0.5 while the exact
recursion gives 0.502487, and x_hat(10,10) is printed as 49.999
while the exact recursion gives 49.9984 (the page's worked steps
carry rounded intermediates).  The measurement sequence is the
one printed on the page.
"""

import pytest

from audits.becker_example6 import (
    MEASUREMENTS, PUBLISHED, TRUE_VALUE, run_filter,
)


def test_measurement_sequence_as_printed():
    assert MEASUREMENTS == [49.986, 49.963, 50.09, 50.001, 50.018,
                            50.05, 49.938, 49.858, 49.965, 50.114]
    assert len(MEASUREMENTS) == 10


def test_headline_values():
    rows = run_filter()
    assert rows[0]["K"] == pytest.approx(PUBLISHED["K1"], abs=1e-6)
    # The page displays K_2 = 0.5; exact value 0.502487.
    assert round(rows[1]["K"], 2) == PUBLISHED["K2"]
    assert rows[1]["K"] == pytest.approx(PUBLISHED["K2"], abs=3e-3)
    assert rows[9]["K"] == pytest.approx(PUBLISHED["K10"], abs=1e-4)
    assert rows[9]["p"] == pytest.approx(PUBLISHED["p10"], abs=1e-4)
    # Exact recursion: 49.9984; the page's rounded chain gives
    # 49.9987, printed as 49.999.
    assert rows[9]["x"] == pytest.approx(PUBLISHED["x10"], abs=1e-3)


def test_transient_behaviour():
    rows = run_filter()
    # Constant dynamics: gains and posterior uncertainties decrease
    # strictly at every step of this transient.
    for prev, cur in zip(rows, rows[1:]):
        assert cur["K"] < prev["K"]
        assert cur["p"] < prev["p"]
    # The estimate walks from the (wrong) initial 60 to the true
    # constant and stays near it.
    assert abs(rows[9]["x"] - TRUE_VALUE) < 0.01
    assert abs(rows[0]["x"] - MEASUREMENTS[0]) < 1e-3
