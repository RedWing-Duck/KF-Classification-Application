"""Tests for the Epstein et al. (2008) Example 14 audit.

Expected values are the paper's published numbers (Pbar = 1.519,
kmin = 2, kmax = 3, X* = 1.7174 at tolerance M = 6.25) and arithmetic
consequences of the paper's published parameters (A = 1.3, C = 1,
Q = 0.5, R = 1).  The paper prints 3-4 decimals, so Pbar and X* are
checked to 5e-4; the integers are checked exactly.
"""

import numpy as np
import pytest

from audits.epstein2008 import (
    PUBLISHED, dare_fixed_point, drop_run_start_range, drops_to_exceed,
    drops_to_exceed_brute, g, gamma_required, h, h_iter, h_iter_brute,
    kmin_kmax, kmax_of_M, x_star,
)

M = PUBLISHED["M"]  # 6.25


@pytest.fixture(scope="module")
def Pbar():
    return dare_fixed_point().value


def test_dare_fixed_point_matches_published(Pbar):
    fp = dare_fixed_point()
    assert fp.value == pytest.approx(PUBLISHED["Pbar"], abs=5e-4)
    assert fp.residual < 1e-10
    # g fixes the computed point, and maps the published rounding of it
    # back to the same 3 decimals the paper prints.
    assert g(Pbar) == pytest.approx(Pbar, abs=1e-12)
    assert round(g(1.519), 3) == 1.519


def test_h_maps():
    assert h(0.0) == pytest.approx(0.5)
    assert h(1.519) == pytest.approx(3.06711, abs=1e-9)
    # h_k at the published Pbar, against the 3-decimal reference values.
    assert h_iter(1.519, 1) == pytest.approx(3.067, abs=5e-4)
    assert h_iter(1.519, 2) == pytest.approx(5.683, abs=5e-4)
    assert h_iter(1.519, 3) == pytest.approx(10.105, abs=5e-4)


@pytest.mark.parametrize("x", [0.0, 0.5, 1.519, 3.0, 6.25])
@pytest.mark.parametrize("k", range(0, 7))
def test_h_iter_closed_form_vs_brute(x, k):
    assert h_iter(x, k) == pytest.approx(h_iter_brute(x, k), rel=1e-12, abs=1e-12)


def test_kmin_kmax_at_paper_tolerance(Pbar):
    assert kmin_kmax(M, Pbar) == (PUBLISHED["kmin"], PUBLISHED["kmax"]) == (2, 3)


def test_kmin_is_edge_at_largest_drop_run_start(Pbar):
    """kmin is NOT drops_to_exceed(M, M) (that is 1, trivially); it is
    the edge evaluated at g(M), the largest covariance a drop run can
    start from (a run starts just after a reception)."""
    lo, hi = drop_run_start_range(M, Pbar)
    assert lo == pytest.approx(Pbar)
    assert hi == pytest.approx(g(M)) == pytest.approx(1.9569, abs=1e-3)
    assert drops_to_exceed(M, M) == 1
    assert drops_to_exceed(hi, M) == 2
    # The edge is non-increasing over the drop-run start range.
    starts = np.linspace(lo, hi, 25)
    counts = [drops_to_exceed(float(x), M) for x in starts]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    assert counts[0] == 3 and counts[-1] == 2


def test_x_star(Pbar):
    Xs = x_star(M, 2)
    assert Xs == pytest.approx(PUBLISHED["X_star"], abs=5e-4)
    # By construction h_2(X*) = M exactly (to float precision).
    assert h_iter(Xs, 2) == pytest.approx(M, rel=1e-12)


def test_x_star_boundary_behaviour():
    """At X* exactly, h_2(X*) = M does not *exceed* M, so 3 drops are
    needed; just above X*, 2 drops suffice.  (Verified behaviour: with
    eps = 1e-6 the second drop overshoots M by ~2.9e-6, well clear of
    the module's 1e-9 relative equality tolerance.)"""
    Xs = x_star(M, 2)
    assert drops_to_exceed(Xs, M) == 3
    assert drops_to_exceed(Xs + 1e-6, M) == 2
    assert drops_to_exceed(Xs - 1e-6, M) == 3


def test_edge_function_values(Pbar):
    assert drops_to_exceed(Pbar, M) == 3
    assert drops_to_exceed(1.6, M) == 3
    assert drops_to_exceed(3.0, M) == 2
    assert drops_to_exceed(6.25, M) == 1


@pytest.mark.parametrize("x", [0.1, 1.0, 1.519, 2.0, 4.0, 6.25, 10.0])
@pytest.mark.parametrize("Mt", [1.0, 2.5, 6.25, 20.0])
def test_drops_closed_form_vs_brute(x, Mt):
    assert drops_to_exceed(x, Mt) == drops_to_exceed_brute(x, Mt)


def test_kmax_steps_at_critical_tolerances(Pbar):
    from audits.epstein2008 import critical_tolerances
    crit = dict(critical_tolerances(Pbar, kmax_max=3))
    # Just above h_2(Pbar) two drops are absorbed; just below, kmax = 2
    # means the second drop already exceeds -- check both sides.
    assert kmax_of_M(crit[2] * 1.001, Pbar) == 3
    assert kmax_of_M(crit[2] * 0.999, Pbar) == 2
    assert kmax_of_M(crit[1] * 1.001, Pbar) == 2
    assert kmax_of_M(crit[1] * 0.999, Pbar) == 1


def test_gamma_required():
    assert gamma_required(0.05, 2) == pytest.approx(0.7764, abs=1e-3)
    assert gamma_required(0.05, 3) == pytest.approx(0.6316, abs=1e-3)
    # Sanity: (1 - gamma)^k recovers eps.
    for k in (1, 2, 3, 5):
        assert (1.0 - gamma_required(0.05, k)) ** k == pytest.approx(0.05)
