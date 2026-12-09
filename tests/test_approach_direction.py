"""Approach-direction derivation (2026-12-09 follow-up to finding 1).

``analyse`` used to derive ``approach_minus`` / ``approach_plus`` from
the end pieces' ``dir`` alone, so a directionless (``dir == 0``) end
piece defaulted to ``"below"``.  On the Pi = 1e80 exp / tanh / hill
sweeps the curve in fact lies *above* ``L_minus`` on that piece (the
transition sits outside the scan grid and the derivative underflows);
DarkSnail's reference vectors (``bridges/kf_reference_vectors.json``)
encode ``"above"``.  The derivation now reads the sampled curve
values on the end piece and reports ``"undetermined"`` when they do
not decide the side.
"""

import numpy as np
import pytest

from kfclass.core import (_approach_side, analyse, exp_sweep, hill_sweep,
                          precision_sweep, prior_sweep, tanh_sweep)


@pytest.mark.parametrize("builder", [exp_sweep, tanh_sweep, hill_sweep],
                         ids=["exp", "tanh", "hill"])
def test_pi1e80_approach_minus_is_above(builder):
    A = analyse(*builder(1e80))
    assert A["approach_minus"] == "above"
    # The curve approaches L_plus = 0.01 from below on the same piece.
    assert A["approach_plus"] == "below"


@pytest.mark.parametrize("builder", [exp_sweep, tanh_sweep],
                         ids=["exp", "tanh"])
def test_pi1e80_piece_stays_flagged_unresolved(builder):
    A = analyse(*builder(1e80))
    assert A["pieces"][0]["dir"] == 0
    assert any(u["lo"] == A["pieces"][0]["lo"] and
               u["hi"] == A["pieces"][0]["hi"] for u in A["unresolved"])


def test_pi1e80_hill_piece_now_resolved():
    # Hill used to sit in the parametrised test above: its derivative
    # underflowed to exactly 0.0 because Pi**2 overflowed the
    # denominator.  Since the ratio-coordinate evaluation of
    # 2026-12-09 (thesis-alignment audit, section 2.3 item 2) the
    # derivative is tiny but nonzero and correctly signed, so the
    # piece direction IS determined (dir = +1: the curve rises from
    # sigma2(G=c) = 0.005 toward F = 0.01) and no unresolved flag is
    # raised.  The approach labels are unchanged.
    A = analyse(*hill_sweep(1e80))
    assert A["pieces"][0]["dir"] == 1
    assert A["unresolved"] == []
    assert A["approach_minus"] == "above"
    assert A["approach_plus"] == "below"


def test_approach_agrees_with_dir_on_ordinary_pieces():
    # Labels recorded from the pre-fix dir-based derivation; the
    # value-based derivation must reproduce them wherever dir != 0.
    A = analyse(*prior_sweep(60.0))
    assert (A["approach_minus"], A["approach_plus"]) == ("below", "below")
    A = analyse(*precision_sweep(1.0))
    assert (A["approach_minus"], A["approach_plus"]) == ("above", "above")
    A = analyse(*hill_sweep(1.0))
    assert (A["approach_minus"], A["approach_plus"]) == ("below", "below")


def test_constant_curve_approach_is_undetermined():
    f = lambda th: 0.0075 * np.ones_like(np.asarray(th, dtype=float))
    df = lambda th: 0.0  # scalar-returning df (broadcast path)
    A = analyse(f, df)
    assert A["approach_minus"] == "undetermined"
    assert A["approach_plus"] == "undetermined"


def _piece(lo=-10.0, hi=10.0):
    return {"lo": lo, "hi": hi, "a": 1.0, "b": 1.0, "dir": 0}


_XGRID = np.linspace(-60.0, 60.0, 4801)


def test_approach_side_unit_cases():
    L = 1.0
    above = lambda th: L + 0.01 * np.ones_like(np.asarray(th, dtype=float))
    below = lambda th: L - 0.01 * np.ones_like(np.asarray(th, dtype=float))
    flat = lambda th: L * np.ones_like(np.asarray(th, dtype=float))
    both = lambda th: L + 0.1 * np.sin(np.log10(th) * 3.0)
    assert _approach_side(above, _piece(), L, _XGRID) == "above"
    assert _approach_side(below, _piece(), L, _XGRID) == "below"
    assert _approach_side(flat, _piece(), L, _XGRID) == "undetermined"
    assert _approach_side(both, _piece(), L, _XGRID) == "undetermined"
    assert _approach_side(above, _piece(), np.inf, _XGRID) == "n/a (infinite)"
