"""Regression tests: classify() must not decide equality by tolerance
(directive fixes, 2026-12-11).

Before the fix, classify()'s piece tests used ``_eq`` with
``EQ_RTOL = 1e-12``: a tolerance ``R2`` within the band of a piece's
maximum was treated as *equal* to it, so the piece silently
contributed nothing.  A smooth bump whose peak is exactly 1.0,
classified at ``R2 = 1 - 5e-13`` (peak above the tolerance, a genuine
window), came back Empty with no unresolved flag.  Now the piece
decisions are strict float comparisons, and a decision that would
flip if the boundary value moved by ``EQ_RTOL * max(|value|, |R2|)``
is recorded in the result's ``borderline`` list instead -- the
tolerance triggers a flag (and, for turning points, a separation
attempt via a refined brentq re-solve), never a decision.
"""

import json

import numpy as np
import pytest

from kfclass.cli import main
from kfclass.core import analyse, classify, critical, name, precision_sweep


def _bump():
    """f(theta) = exp(-(theta-1)^2 / (2 * 0.5^2)): peak exactly 1.0
    at theta = 1 (exp(0) is exact in float64)."""
    def f(th):
        th = np.asarray(th, dtype=float)
        return np.exp(-((th - 1.0) ** 2) / (2 * 0.5 ** 2))

    def df(th):
        th = np.asarray(th, dtype=float)
        return f(th) * (-(th - 1.0) / 0.5 ** 2)

    return f, df


@pytest.fixture(scope="module")
def bump_analysis():
    A = analyse(*_bump())
    assert len(A["turns"]) == 1
    assert A["turns"][0]["value"] == 1.0  # peak found, exactly
    assert A["unresolved"] == []
    return A


def test_peak_within_tolerance_above_R2_is_window_and_flagged(bump_analysis):
    # The headline case: previously a silent Empty.
    res = classify(bump_analysis, 1 - 5e-13)
    assert name(res["class"]) == "window"
    assert res["borderline"], "decision within EQ_RTOL of the peak must be flagged"
    for e in res["borderline"]:
        assert e["boundary"] == "hi"
        assert e["value"] == 1.0
        assert e["gap"] == pytest.approx(5e-13, rel=1e-2)
        assert e["source"] == {"kind": "turn", "index": 0}
        # The refined re-solve was attempted automatically; the peak
        # (exactly 1.0) cannot be separated from R2 beyond the band,
        # so the flag stands.
        assert e["refined_value"] == pytest.approx(1.0, abs=1e-12)
        assert e["separated"] is False


def test_peak_within_tolerance_below_R2_is_empty_and_flagged(bump_analysis):
    # Mirror image: the computed peak (exactly 1.0) sits just below
    # R2, within the band.  The strict decision is Empty, and it must
    # carry the flag rather than being silently trusted.
    res = classify(bump_analysis, 1 + 5e-13)
    assert name(res["class"]) == "Empty"
    assert res["borderline"], "decision within EQ_RTOL of the peak must be flagged"
    for e in res["borderline"]:
        assert e["boundary"] == "hi"
        assert e["gap"] == pytest.approx(-5e-13, rel=1e-2)
        assert e["separated"] is False


def test_peak_clearly_above_R2_is_window_unflagged(bump_analysis):
    # 5e-10 is far outside the 1e-12 band: a clean window, no flag.
    res = classify(bump_analysis, 1 - 5e-10)
    assert name(res["class"]) == "window"
    assert res["borderline"] == []


def test_exact_critical_value_boundary_convention():
    # R2 exactly equal (the same float) to a computed turning value:
    # the boundary convention is preserved (the piece touching the
    # maximum contributes nothing), and nothing crashes -- including
    # the automatic separation attempt on the gap-0 borderline.
    A = analyse(*precision_sweep(1.0))
    vmax = max(t["value"] for t in A["turns"] if t["kind"] == "max")
    assert vmax in critical(A)
    res = classify(A, vmax)
    assert name(res["class"]) == "Empty"
    assert res["borderline"], "exact equality is within the band: flag it"
    assert all(e["gap"] == 0.0 for e in res["borderline"])


def test_cli_warns_on_borderline(capsys):
    # A built-in sweep at an R2 within the band of its computed peak.
    A = analyse(*precision_sweep(1.0))
    vmax = max(t["value"] for t in A["turns"] if t["kind"] == "max")
    R2 = vmax * (1 - 5e-13)
    assert main(["classify", "--sweep", "precision", "--Pi0", "1",
                 "--R2", repr(R2)]) == 0
    captured = capsys.readouterr()
    assert "borderline" in captured.err
    assert "unresolved" in captured.err


def test_cli_json_carries_borderline(capsys):
    A = analyse(*precision_sweep(1.0))
    vmax = max(t["value"] for t in A["turns"] if t["kind"] == "max")
    R2 = vmax * (1 - 5e-13)
    assert main(["classify", "--sweep", "precision", "--Pi0", "1",
                 "--R2", repr(R2), "--json"]) == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["class"] == "window"
    assert out["borderline"], "JSON output must expose the borderline list"
    assert all(e["boundary"] == "hi" for e in out["borderline"])
