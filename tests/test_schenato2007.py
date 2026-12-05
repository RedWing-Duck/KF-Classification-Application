"""Tests for the Schenato et al. (2007) critical-bounds audit.

The published anchors are the Theorem 5.3 / Lemma 5.4 formulas
``p_min = 1 - 1/max|mu_i|^2`` and ``p_max = 1 - 1/prod|mu_i|^2``
over unstable eigenvalues, and the Section VI scalar example
(``|A| = 1.1``, printed critical probability 0.173 -- the
truncation, to three decimals, of the formula value
0.173553719...).
"""

import pytest

from audits.schenato2007 import PUBLISHED, critical_bounds, p_max, p_min


def test_formula_values_exact():
    # Single unstable eigenvalue: the bracket collapses.
    assert p_min([1.1]) == pytest.approx(1.0 - 1.0 / 1.21, abs=1e-12)
    assert p_max([1.1]) == pytest.approx(1.0 - 1.0 / 1.21, abs=1e-12)
    # Two eigenvalues: max vs product.
    assert p_min([2.0, -2.0]) == pytest.approx(0.75, abs=1e-12)
    assert p_max([2.0, -2.0]) == pytest.approx(1.0 - 1.0 / 16.0,
                                                abs=1e-12)
    # Unequal pair.
    assert p_min([3.0, 2.0]) == pytest.approx(1.0 - 1.0 / 9.0, abs=1e-12)
    assert p_max([3.0, 2.0]) == pytest.approx(1.0 - 1.0 / 36.0,
                                              abs=1e-12)


def test_scalar_case_bounds_collapse():
    lo, hi = critical_bounds([PUBLISHED["scalar_abs_A"]])
    assert lo == hi


def test_scalar_printed_value_is_truncation():
    lo, _ = critical_bounds([1.1])
    printed = PUBLISHED["scalar_nu_c_printed"]
    # The paper prints 0.173; the formula gives 0.1735537..., whose
    # truncation to three decimals is 0.173 (ordinary rounding would
    # give 0.174).  Agreement is to the printed precision, < 1e-3.
    assert abs(lo - printed) < 1e-3
    assert int(lo * 1000) / 1000 == printed


def test_mo_sinopoli_bracket():
    # The Mo & Sinopoli (2008) critical value pc = 15/16 sits at the
    # rank-one end of the Schenato bracket for the same eigenvalues.
    lo, hi = critical_bounds([2.0, -2.0])
    assert lo == pytest.approx(0.75, abs=1e-12)
    assert hi == pytest.approx(15.0 / 16.0, abs=1e-12)
    assert lo < hi


def test_validation():
    with pytest.raises(ValueError):
        p_min([])
    with pytest.raises(ValueError):
        p_min([0.5])          # stable eigenvalue: not in scope
    with pytest.raises(ValueError):
        p_max([2.0, 1.0])     # |mu| = 1 is not unstable
