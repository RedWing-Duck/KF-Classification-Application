"""Regression tests for the external review findings of 2026-12-09.

See audits/REVIEW-FIXES-2026-12-09.md for the full record.  These tests
were written *before* the fixes and run against the unmodified code;
the pre-fix failure list is recorded in that note.

Finding 1 (CRITICAL): at Pi = 1e80 the exp/tanh/hill sweeps classified
    as Empty at R2 = 0.006 / 0.008 although L_plus = 0.01 > R2 (the
    transition lies outside the scan grid, df underflows to 0 on every
    grid point, the single piece gets dir == 0 and classify() treated
    it as decreasing).
Finding 2 (HIGH): the fixed PPD = 40 grid steps over narrow windows.
Finding 3 (HIGH): _lim() mapped NaN to +inf; a scalar-returning df
    crashed analyse() with IndexError.
Finding 4 (HIGH, confirmed part only): p_matched_power overflowed
    float64 at tau = 1e160 (RuntimeWarning, value collapse).
Finding 5 (MEDIUM): the CLI --json output contained raw Infinity,
    which is not valid RFC 8259 JSON.
"""

import json
import warnings

import numpy as np
import pytest

from kfclass import core
from kfclass.core import analyse, classify, name
from kfclass.cli import main
from applications.correlated_noise import p_matched_power


# ---------------------------------------------------------------- finding 1
@pytest.mark.parametrize("builder", [core.exp_sweep, core.tanh_sweep,
                                     core.hill_sweep],
                         ids=["exp", "tanh", "hill"])
@pytest.mark.parametrize("R2", [0.006, 0.008])
def test_finding1_extreme_pi_is_upper_ray_not_empty(builder, R2):
    f, df = builder(1e80)
    A = analyse(f, df)
    assert A["L_plus"] == pytest.approx(0.01)
    res = classify(A, R2)
    assert name(res["class"]) == "upper ray"
    assert res["components"], "upper ray must have a component"
    lo, hi = res["components"][-1]
    assert hi == core.LIM_HI  # component touches the right end


def test_finding1_unresolved_pieces_are_exposed():
    f, df = core.exp_sweep(1e80)
    A = analyse(f, df)
    assert A["unresolved"], "the dir == 0 piece must be flagged unresolved"
    assert A["df_underflow_count"] > 0


def test_finding1_cli_warns_about_unresolved(capsys):
    assert main(["classify", "--sweep", "exp", "--Pi", "1e80",
                 "--R2", "0.006"]) == 0
    captured = capsys.readouterr()
    combined = (captured.out + captured.err).lower()
    assert "warning" in combined
    assert "unresolved" in combined


# ---------------------------------------------------------------- finding 2
def _narrow_peak(sigma=0.0004, centre=0.0125):
    """Baseline + slight (bounded) slope + a Gaussian peak ~0.001 dex wide.

    The peak is centred mid-cell of the PPD = 40 grid (cell width
    0.025 dex, cells at multiples of 0.025), so the base scan's
    derivative samples never see it.  The background slope is kept
    bounded (a tanh ramp) so the endpoint limits stay below the test
    tolerance and the peak is the only failure.
    """
    def f(th):
        th = np.asarray(th, dtype=float)
        x = np.log10(th)
        return (0.005 + 0.0005 * np.tanh(x)
                + 0.02 * np.exp(-((x - centre) / sigma) ** 2))

    def df(th):
        th = np.asarray(th, dtype=float)
        x = np.log10(th)
        bump = (0.02 * np.exp(-((x - centre) / sigma) ** 2)
                * (-2.0 * (x - centre) / sigma ** 2))
        slope = 0.0005 * (1.0 - np.tanh(x) ** 2)
        return (slope + bump) / (th * np.log(10.0))

    return f, df


def test_finding2_narrow_peak_found_as_window():
    f, df = _narrow_peak()
    A = analyse(f, df, grid_lo=-1.0, grid_hi=1.0)
    assert any(t["kind"] == "max" and abs(t["x"] - 0.0125) < 0.005
               for t in A["turns"]), A["turns"]
    res = classify(A, 0.01)
    assert name(res["class"]) == "window"
    lo, hi = res["components"][0]
    assert lo < 0.0125 < hi


def test_finding2_narrow_peak_never_silent_on_default_grid():
    f, df = _narrow_peak()
    A = analyse(f, df)  # default grid [-60, 60]
    found = any(abs(t["x"] - 0.0125) < 0.01 for t in A["turns"])
    flagged = any(u["lo"] < 0.0125 < u["hi"] for u in A["unresolved"])
    assert found or flagged


def _swamped_peak():
    """Gidget's construction: a narrow peak (sigma 0.001 dex) whose
    slope at every base-grid point is swamped by a falling background,
    so the sampled derivative never changes sign near the peak."""
    def f(th):
        th = np.asarray(th, dtype=float)
        x = np.log10(th)
        return 0.02 - 0.001 * x + 0.02 * np.exp(-((x - 0.011) / 0.001) ** 2)

    def df(th):
        th = np.asarray(th, dtype=float)
        x = np.log10(th)
        bump = (0.02 * np.exp(-((x - 0.011) / 0.001) ** 2)
                * (-2.0 * (x - 0.011) / 0.001 ** 2))
        return (-0.001 + bump) / (th * np.log(10.0))

    return f, df


def test_finding2_swamped_peak_not_silent():
    f, df = _swamped_peak()
    A = analyse(f, df, grid_lo=-1.0, grid_hi=1.0)
    found = any(abs(t["x"] - 0.011) < 0.01 for t in A["turns"])
    flagged = any(u["lo"] < 0.011 < u["hi"] for u in A["unresolved"])
    assert found or flagged


# ---------------------------------------------------------------- finding 3
def test_finding3_nan_limit_raises_valueerror():
    f = lambda th: np.nan + np.zeros(np.shape(th))
    df = lambda th: np.zeros(np.shape(th))
    with pytest.raises(ValueError, match="L_minus"):
        analyse(f, df)


def test_finding3_genuine_infinite_limit_still_works():
    f = lambda th: 1.0 / np.asarray(th, dtype=float)
    df = lambda th: -1.0 / np.asarray(th, dtype=float) ** 2
    A = analyse(f, df)
    assert A["L_minus"] == np.inf
    assert A["L_plus"] == pytest.approx(0.0, abs=1e-200)


def test_finding3_scalar_df_does_not_crash():
    f = lambda th: 0.01 + np.zeros(np.shape(th))
    A = analyse(f, lambda th: 1.0)
    assert A["turns"] == []
    assert A["df_underflow_count"] == 0


def test_finding3_scalar_zero_df_counts_underflow_and_flags():
    f = lambda th: 0.01 + np.zeros(np.shape(th))
    A = analyse(f, lambda th: 0.0)
    assert A["df_underflow_count"] > 0
    assert A["unresolved"]


# ---------------------------------------------------------------- finding 4
def test_finding4_no_overflow_at_extreme_tau():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any RuntimeWarning fails here
        v150 = float(p_matched_power(1e150))
        v160 = float(p_matched_power(1e160))
        arr = p_matched_power(np.array([1.0, 1e160]))
    # The tau -> inf limit is 0; at tau = 1e160 the true value (checked
    # against a longdouble evaluation of the textbook formula) is
    # ~1.23e-161 -- not literally 0.0, and not a collapsed overflow.
    assert v160 == pytest.approx(1.22828568570857e-161, rel=1e-9)
    assert v150 == pytest.approx(1.2282856857085699e-151, rel=1e-9)
    assert float(arr[1]) == pytest.approx(1.22828568570857e-161, rel=1e-9)


def test_finding4_midrange_values_unchanged():
    # Pre-fix values (also the thesis worked values 0.0098039 / 0.0067813).
    assert float(p_matched_power(1.0)) == pytest.approx(
        0.00980392156862745, rel=1e-12)
    assert float(p_matched_power(10.0)) == pytest.approx(
        0.006781303314241854, rel=1e-12)


# ---------------------------------------------------------------- finding 5
def _strict_loads(text):
    def _reject(const):
        raise ValueError(f"non-RFC-8259 constant in JSON output: {const}")
    return json.loads(text, parse_constant=_reject)


def test_finding5_classify_json_is_strict_rfc8259(capsys):
    assert main(["classify", "--sweep", "coupling", "--Pi", "1",
                 "--Pi0", "1", "--R2", "0.015", "--json"]) == 0
    data = _strict_loads(capsys.readouterr().out)
    assert data["class"] == "upper ray"
    lo, hi = data["components_theta"][0]
    assert lo == pytest.approx(0.2322374841615669, rel=1e-9)
    assert hi == pytest.approx(1e250, rel=1e-9)
    # L_plus is genuinely infinite for this sweep; it must be null now,
    # not the raw token Infinity.
    assert data["signature"]["L_plus"] is None


def test_finding5_signature_json_is_strict_rfc8259(capsys):
    assert main(["signature", "--sweep", "coupling", "--Pi", "1",
                 "--Pi0", "1", "--json"]) == 0
    data = _strict_loads(capsys.readouterr().out)
    assert data["L_plus"] is None


def test_finding5_json_sanitiser_recursion():
    from kfclass.cli import _clean_json
    dirty = {"a": float("inf"), "b": [1.0, float("nan")],
             "c": (float("-inf"),), "d": "text", "e": 3}
    assert _clean_json(dirty) == {"a": None, "b": [1.0, None],
                                  "c": [None], "d": "text", "e": 3}
