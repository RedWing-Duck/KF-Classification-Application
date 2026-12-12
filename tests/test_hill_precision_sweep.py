"""Tests for ``core.hill_precision_sweep``: the Hill gain swept in
precision, promoted into the public API (thesis-alignment audit
2026-12-09, section 2.3 item 5).

The family — theta = Pi, G = c / (1 + (Pi0/Pi)**n) — is the thesis's
mixed-class family (Theorem 5.12 / Proposition 5.13).  Before the
promotion it existed only in ``kfclass.interval``'s certified
registry and in ``showcase/make_figures.py``; the fixed-Pi
``hill_sweep`` can never window or mix (Theorem 4.1).

Witnesses are Proposition 5.13's recorded values (thesis section
5.4, p. 29; audit section 1.2): at n = 2, Pi0 = 20 the signature is
L_minus = F = 0.01 (approached from below), L_plus = H = 0.005
(approached from above), min m = 0.00976153 and max M = 0.01086521,
and the classes at the nine band edges/interiors are

    All, All, lower ray, (1,0,1), (1,0,1), window, window, Empty, Empty

for R2 ordered as [< H, = H, (H, m), = m, (m, F), = F, (F, M),
= M, > M].  At Pi0 = 28 (inside the pair-birth band [25, 31.475))
both turning values lie below F (m = 0.00952108, M = 0.00965364)
and the class on [m, M) is (1, 0, 1) with no window above F.
"""

import importlib.util
import json
import os

import numpy as np
import pytest

from kfclass import core
from kfclass.cli import main
from kfclass.core import analyse, classify, name
from kfclass.interval import analyse_certified, certified_sweep

SHOWCASE_FIGURES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "showcase",
    "make_figures.py")


@pytest.fixture(scope="module")
def figures_curve():
    """``showcase/make_figures.py``'s independent chain-rule curve."""
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("make_figures",
                                                  SHOWCASE_FIGURES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.hill_precision_curve


# ------------------------------------------------------- cross-checks
@pytest.mark.parametrize("Pi0", [20.0, 28.0])
def test_pointwise_agreement_with_both_existing_implementations(
        Pi0, figures_curve):
    """core's factored implementation vs the interval registry's
    float pair and make_figures' chain-rule pair, on the full scan
    range plus a dense grid around the turning region."""
    f_core, df_core = core.hill_precision_sweep(Pi0)
    f_iv, df_iv, _ = certified_sweep("hill_precision", Pi0=Pi0)
    f_fig, df_fig = figures_curve(Pi0, c=1.0, n=2)
    th = np.concatenate([np.logspace(-60, 60, 961),
                         np.logspace(-2, 3, 501)])
    with np.errstate(all="ignore"):
        v_core, v_iv, v_fig = f_core(th), f_iv(th), f_fig(th)
        d_core, d_iv, d_fig = df_core(th), df_iv(th), df_fig(th)
    for other in (v_iv, v_fig):
        rel = np.abs(v_core - other) / np.abs(v_core)
        assert np.max(rel) <= 1e-12, np.max(rel)
    for other in (d_iv, d_fig):
        scale = np.maximum(np.abs(d_core), np.abs(other))
        bulk = scale > 1e-6 * np.max(scale)
        rel = np.abs(d_core - other)[bulk] / scale[bulk]
        assert np.max(rel) <= 1e-9, np.max(rel)
        assert not np.any(np.sign(d_core[bulk]) != np.sign(other[bulk]))


def test_default_exponent_is_two():
    f1, df1 = core.hill_precision_sweep(20.0)
    f2, df2 = core.hill_precision_sweep(20.0, 2)
    th = np.logspace(-3, 4, 57)
    assert np.array_equal(f1(th), f2(th))
    assert np.array_equal(df1(th), df2(th))


def test_other_exponents_run_and_differ():
    f2, _ = core.hill_precision_sweep(20.0, 2)
    f3, df3 = core.hill_precision_sweep(20.0, 3)
    th = np.logspace(-2, 3, 101)
    assert not np.allclose(f2(th), f3(th))
    A = analyse(f3, df3)
    assert A["L_minus"] == pytest.approx(core.SIG / core.LAM)
    assert A["L_plus"] == pytest.approx(
        core.SIG / (core.LAM + core.C))


# ------------------------------------------------- Prop 5.13, Pi0 = 20
@pytest.fixture(scope="module")
def analysis20():
    return analyse(*core.hill_precision_sweep(20.0))


def _band(analysis):
    """(H, m, F, M) of an analysis, from its own signature."""
    vals = sorted(t["value"] for t in analysis["turns"])
    return analysis["L_plus"], vals[0], analysis["L_minus"], vals[-1]


def test_signature_pi0_20(analysis20):
    A = analysis20
    assert A["L_minus"] == pytest.approx(0.01, abs=1e-15)   # F
    assert A["L_plus"] == pytest.approx(0.005, abs=1e-15)   # H
    assert A["approach_minus"] == "below"
    assert A["approach_plus"] == "above"
    assert A["unresolved"] == []
    assert [t["kind"] for t in A["turns"]] == ["min", "max"]
    _, m, _, M = _band(A)
    # Thesis printed values (Proposition 5.13, audit section 1.2).
    assert m == pytest.approx(0.00976153, abs=1e-8)
    assert M == pytest.approx(0.01086521, abs=1e-8)
    assert m < 0.01 < M


NINE_TOLERANCES = ["below H", "H", "(H, m)", "m", "(m, F)", "F",
                   "(F, M)", "M", "above M"]
NINE_CLASSES = ["All", "All", "lower ray", "mixed (1, 0, 1)",
                "mixed (1, 0, 1)", "window", "window", "Empty", "Empty"]


def _nine_tolerances(analysis):
    H, m, F, M = _band(analysis)
    return [H / 2, H, 0.5 * (H + m), m, 0.5 * (m + F), F,
            0.5 * (F + M), M, 2 * M]


def test_nine_bands_pi0_20(analysis20):
    for R2, expected in zip(_nine_tolerances(analysis20), NINE_CLASSES):
        got = name(classify(analysis20, R2)["class"])
        assert got == expected, f"R2={R2!r}: {got} != {expected}"
    H, m, F, M = _band(analysis20)
    for R2 in (m, 0.5 * (m + F)):
        assert classify(analysis20, R2)["class"] == (1, 0, 1)


# ------------------------------------------------- Prop 5.13, Pi0 = 28
@pytest.fixture(scope="module")
def analysis28():
    return analyse(*core.hill_precision_sweep(28.0))


def test_signature_and_band_pi0_28(analysis28):
    A = analysis28
    assert [t["kind"] for t in A["turns"]] == ["min", "max"]
    _, m, F, M = _band(A)
    assert m == pytest.approx(0.00952108, abs=1e-8)
    assert M == pytest.approx(0.00965364, abs=1e-8)
    assert m < M < F  # the mixed band sits entirely below F
    for R2 in (m, 0.5 * (m + M)):
        assert classify(A, R2)["class"] == (1, 0, 1), R2
        assert name(classify(A, R2)["class"]) == "mixed (1, 0, 1)"


# ------------------------------------------- float vs certified agreement
@pytest.mark.parametrize("Pi0", [20.0, 28.0])
def test_certified_agrees_with_float(Pi0, analysis20, analysis28):
    A_float = analysis20 if Pi0 == 20.0 else analysis28
    R = analyse_certified("hill_precision", Pi0=Pi0)
    A = R["analysis"]
    assert R["fully_certified"] and A["fully_certified"]
    ct, ft = A["turns"], A_float["turns"]
    assert len(ct) == len(ft)
    for c_turn, f_turn in zip(ct, ft):
        assert c_turn["kind"] == f_turn["kind"]
        assert c_turn["x_lo"] - 1e-6 <= f_turn["x"] <= c_turn["x_hi"] + 1e-6
        assert c_turn["verified"]
    if Pi0 == 20.0:
        r2_values = _nine_tolerances(A_float)
    else:
        _, m, _, M = _band(A_float)
        r2_values = [m, 0.5 * (m + M)]
    for R2 in r2_values:
        got_r = classify(A, R2)
        want_r = classify(A_float, R2)
        got, want = name(got_r["class"]), name(want_r["class"])
        if got != want:
            # Tolerated ONLY where both classifiers themselves declare
            # the decision borderline (within the equality tolerance of
            # a critical value): the 2026-12-11 directive fix makes
            # classify() decide by strict comparison and flag the band,
            # and at R2 exactly equal to one side's computed maximum a
            # one-ulp difference in that maximum (here 1.7e-18) may
            # legitimately split the strict decisions.  A disagreement
            # anywhere else is a real failure.
            assert got_r["borderline"] and want_r["borderline"], (
                f"R2={R2}: certified {got} != float {want} without a "
                f"borderline flag on both sides")


# ------------------------------------------------------- showcase case
def test_showcase_mixed_case_components(analysis20, figures_curve):
    out = classify(analysis20, 0.0099)
    assert out["class"] == (1, 0, 1)
    A_fig = analyse(*figures_curve(20.0, c=1.0, n=2))
    out_fig = classify(A_fig, 0.0099)
    assert out_fig["class"] == (1, 0, 1)
    assert len(out["components"]) == len(out_fig["components"]) == 2
    for (lo, hi), (lo_f, hi_f) in zip(out["components"],
                                      out_fig["components"]):
        assert lo == pytest.approx(lo_f, abs=1e-6)
        assert hi == pytest.approx(hi_f, abs=1e-6)
    # The showcase page's rounded component edges in theta.
    (lo1, hi1), (lo2, hi2) = out["components"]
    assert lo1 == core.LIM_LO  # lower ray touches the left end
    assert 10 ** hi1 == pytest.approx(2.42, rel=1e-2)
    assert 10 ** lo2 == pytest.approx(8.92, rel=1e-2)
    assert 10 ** hi2 == pytest.approx(41.5, rel=1e-2)


# ------------------------------------------------------------------ CLI
def test_cli_classify_hill_precision(capsys):
    assert main(["classify", "--sweep", "hill_precision",
                 "--Pi0", "20", "--R2", "0.0099"]) == 0
    out = capsys.readouterr().out
    assert "sweep: hill_precision" in out
    assert "class: mixed (1, 0, 1)" in out


def test_cli_signature_hill_precision(capsys):
    assert main(["signature", "--sweep", "hill_precision",
                 "--Pi0", "20"]) == 0
    out = capsys.readouterr().out
    assert "turning points:" in out
    assert "0.009761533763" in out  # the min m, at print precision


def test_cli_classify_hill_precision_json(capsys):
    assert main(["classify", "--sweep", "hill_precision",
                 "--Pi0", "20", "--R2", "0.0099", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sweep"] == "hill_precision"
    assert out["class"] == "mixed (1, 0, 1)"
    assert len(out["components_theta"]) == 2
