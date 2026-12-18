"""Standards benchmark for the failure-set classification.

The brief for this module -- definitions, exact sweeps, tolerances,
and what would make each claim false -- was written before any of
this code ran and lives in ``BENCHMARK.md`` at the repository root.
Nothing here redesigns a sweep after seeing results; the scored
sweep is the one the brief fixes.  The numbers every test computes
are recorded into ``benchmark_results.json`` (repository root) by
the last test in this file.

Three checks:

1. Envelope and floor identities (kfclass's own formulas against
   the Riccati solution and the floor F = sig/lam).
2. Consistency cross-check: NEES/NIS (reported-covariance family)
   against the classification's verdicts (actual-error family) at
   shared operating points.  The two families are recorded in
   separate fields throughout and never blended.
3. Literature constant: the Dec 4 Sinopoli et al. (2004) audit
   formalised -- the classification edge on the paper's MARE curve
   limits to the published critical value lambda_c = 0.36.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from kfclass.core import (
    LAM, SIG, analyse, classify, g_star, hill_precision_sweep,
    precision_sweep, prior_sweep, sigma2,
)
from audits.sinopoli2004 import (
    critical_value, edge_lambda, mare_fixed_point,
)

F = SIG / LAM  # the floor: zero-gain / no-observation reference line

RESULTS_PATH = Path(__file__).resolve().parents[1] / "benchmark_results.json"
RECORDED = {"check1": {}, "check2": {}, "check3": {}}


def _riccati_P(Pi, lam=LAM, sig=SIG):
    """Positive root of Pi P^2 + 2 lam P - 2 sig = 0, in the
    algebraically identical cancellation-free form."""
    return 2.0 * sig / (lam + math.sqrt(lam * lam + 2.0 * sig * Pi))


# ---------------------------------------------------------------- check 1

def test_check1a_envelope_identity():
    """sigma2(g_star(Pi), Pi) == P(Pi): an identity check on the
    implementation (the two sides are the same quantity computed
    two ways).  Grid and tolerance from the brief: Pi = 10^k,
    k = 0..10, relative difference <= 1e-12, at the defaults and
    at two other (lam, sig) pairs."""
    worst = 0.0
    default_rows = []
    for lam, sig in [(LAM, SIG), (2.0, 0.05), (0.5, 0.002)]:
        for k in range(0, 11):
            Pi = 10.0 ** k
            lhs = sigma2(g_star(Pi, lam, sig), Pi, lam, sig)
            rhs = _riccati_P(Pi, lam, sig)
            rel = abs(lhs - rhs) / rhs
            worst = max(worst, rel)
            if (lam, sig) == (LAM, SIG):
                default_rows.append(
                    {"Pi": Pi, "sigma2_at_g_star": lhs,
                     "riccati_P": rhs, "rel_diff": rel})
            assert rel <= 1e-12, (
                f"envelope identity breached at Pi={Pi:g}, "
                f"lam={lam}, sig={sig}: rel diff {rel:.3e}")
    RECORDED["check1"]["envelope"] = {
        "grid": "Pi = 10^k, k = 0..10; (lam, sig) in "
                "{(1, 0.01), (2, 0.05), (0.5, 0.002)}",
        "tolerance_rel": 1e-12,
        "worst_rel_diff": worst,
        "defaults_rows": default_rows,
    }


def test_check1b_floor_exact():
    """F = sigma2(0, Pi) exactly (bitwise: the same floating-point
    operations), on Pi = 10^k, k = -6..10.  F is the zero-gain /
    no-observation reference line, never the Riccati value."""
    for k in range(-6, 11):
        Pi = 10.0 ** k
        assert sigma2(0.0, Pi) == F, f"floor identity failed at Pi={Pi:g}"
    RECORDED["check1"]["floor_exact"] = {
        "grid": "Pi = 10^k, k = -6..10", "F": F, "exact": True}


def test_check1b_floor_limit():
    """F = lim_{Pi -> 0} P(Pi), via the stable root formula.
    Criteria from the brief: gap positive and strictly decreasing
    down to Pi = 1e-10; relative gap <= 1e-9 at Pi = 1e-8 and
    <= 1e-11 at Pi = 1e-12 (predicted ~0.005 * Pi)."""
    rows = []
    for k in (2, 4, 6, 8, 10, 12):
        Pi = 10.0 ** (-k)
        gap = (F - _riccati_P(Pi)) / F
        rows.append({"Pi": Pi, "rel_gap": gap})
        assert gap > 0.0, f"P(Pi) not below F at Pi={Pi:g}"
    gaps = [r["rel_gap"] for r in rows]
    assert all(a > b for a, b in zip(gaps[:4], gaps[1:5])), (
        f"floor-limit gap not strictly decreasing to Pi=1e-10: {gaps}")
    assert gaps[3] <= 1e-9, f"rel gap at Pi=1e-8 is {gaps[3]:.3e}"
    assert gaps[5] <= 1e-11, f"rel gap at Pi=1e-12 is {gaps[5]:.3e}"
    RECORDED["check1"]["floor_limit"] = {"rows": rows}


def test_check1b_ratio_table():
    """P/F across the grid; the three expected values (0.995 at
    Pi = 1, 0.732 at Pi = 100, 0.132 at Pi = 10000) are verified
    against the computation to three decimal places, not copied."""
    expected = {1.0: 0.995, 100.0: 0.732, 10000.0: 0.132}
    table = []
    for Pi in (1.0, 10.0, 100.0, 1000.0, 10000.0, 1e5, 1e6):
        ratio = _riccati_P(Pi) / F
        table.append({"Pi": Pi, "P_over_F": ratio})
        if Pi in expected:
            assert abs(ratio - expected[Pi]) <= 5e-4, (
                f"P/F at Pi={Pi:g}: computed {ratio:.6f}, "
                f"expected {expected[Pi]} to 3 dp")
    RECORDED["check1"]["ratio_table"] = table


# ---------------------------------------------------------------- check 2
#
# Reported-covariance family (NEES/NIS) and actual-error family
# (the classification) are computed and recorded separately.

DT = 0.01
N_RUNS = 500
BURN = 500
SAMPLE_EVERY = 100
N_SAMPLES = 20
SEED_BASE = 20261216
BAND_LO, BAND_HI = (float(v) for v in chi2.ppf([0.025, 0.975], N_RUNS) / N_RUNS)


def _simulate(Pi, G, seed, matched_belief=False):
    """One operating point of the brief's simulated filter.

    Returns the reported-covariance family's statistics (NEES, NIS
    against the filter's reported Riccati quantities), the
    classification family's sigma2 at the same point, and the
    simulated actual error variance as a separate harness
    diagnostic (never blended into either scored family).

    ``matched_belief`` is an exploratory-only addition (follow-up
    draft, 2026-12-17): when True the filter reports its true
    steady-state covariance for the gain it applies,
    ``P_rep = sigma2(G, Pi)``, instead of the optimal filter's
    ``P(Pi)``.  The default False is exactly the scored harness;
    the flag changes only the reported quantities used to
    normalise NEES/NIS, never the simulated dynamics."""
    rng = np.random.default_rng(seed)
    a = math.exp(-LAM * DT)
    Q_d = (SIG / LAM) * (1.0 - a * a)
    R_dt = 1.0 / (Pi * DT)
    K = G * DT
    if matched_belief:
        P_rep = sigma2(G, Pi)               # reported covariance
    else:
        P_rep = sigma2(g_star(Pi), Pi)      # reported covariance
    S_rep = a * a * P_rep + Q_d + R_dt      # reported innovation cov
    s_R, s_Q = math.sqrt(R_dt), math.sqrt(Q_d)
    x = rng.normal(0.0, math.sqrt(SIG / LAM), N_RUNS)
    xh = np.zeros(N_RUNS)
    nees = nis = e2 = 0.0
    n_samp = 0
    total = BURN + SAMPLE_EVERY * (N_SAMPLES - 1) + 1
    for k in range(total):
        xh_pred = a * xh
        z = x + s_R * rng.standard_normal(N_RUNS)
        nu = z - xh_pred
        xh = xh_pred + K * nu
        if k >= BURN and (k - BURN) % SAMPLE_EVERY == 0:
            e = x - xh
            nees += float(np.mean(e * e)) / P_rep
            nis += float(np.mean(nu * nu)) / S_rep
            e2 += float(np.mean(e * e))
            n_samp += 1
        x = a * x + s_Q * rng.standard_normal(N_RUNS)
    nees /= n_samp
    nis /= n_samp
    return {
        "Pi": Pi, "G": G,
        "classification": {"sigma2": sigma2(G, Pi)},
        "consistency": {
            "NEES": nees, "NIS": nis,
            "band": [BAND_LO, BAND_HI],
            "NEES_exit": bool(nees < BAND_LO or nees > BAND_HI),
            "NIS_exit": bool(nis < BAND_LO or nis > BAND_HI),
        },
        "diagnostic_simulated_variance": e2 / n_samp,
    }


def _window_case(label, sweep, gain_of_Pi):
    """A window case of the scored sweep: analyse, set
    R2 = (F + M)/2 by the brief's rule, classify, and pick the
    interior points (fractions 0.25/0.5/0.75 of the window in
    log10 Pi) plus the two decade-out exterior controls."""
    f, df = sweep
    A = analyse(f, df)
    maxima = [t["value"] for t in A["turns"] if t["kind"] == "max"]
    assert maxima, f"{label}: no maximum turning point; design broken"
    M = max(maxima)
    R2 = (F + M) / 2.0
    res = classify(A, R2)
    case = {"label": label, "M": M, "R2": R2,
            "class": res["class"], "class_name": None,
            "components_log10": res["components"], "points": []}
    from kfclass.core import name as _name
    case["class_name"] = _name(res["class"])
    if res["class"] == (0, 0, 1) and len(res["components"]) == 1:
        lo, hi = res["components"][0]
        specs = [("interior", 10.0 ** (lo + frac * (hi - lo)))
                 for frac in (0.25, 0.5, 0.75)]
        specs += [("control_below", 10.0 ** (lo - 1.0)),
                  ("control_above", 10.0 ** (hi + 1.0))]
        for role, Pi in specs:
            case["points"].append((role, Pi, gain_of_Pi(Pi)))
    return case


@pytest.fixture(scope="module")
def check2():
    """Run the brief's scored sweep once, in the brief's point
    order (seed = 20261216 + point index), and record everything."""
    out = {"band": [BAND_LO, BAND_HI], "N_runs": N_RUNS, "dt": DT,
           "windows": [], "threshold_cases": [], "harness": []}
    counter = [0]

    def run(Pi, G):
        seed = SEED_BASE + counter[0]
        counter[0] += 1
        r = _simulate(Pi, G, seed)
        r["seed"] = seed
        return r

    # Windows W1-W3 (claim (a)).
    window_specs = [
        ("W1", precision_sweep(20.0, c=3.0),
         lambda Pi: 3.0 * Pi / (Pi + 20.0)),
        ("W2", precision_sweep(20.0, c=1.0),
         lambda Pi: 1.0 * Pi / (Pi + 20.0)),
        ("W3", hill_precision_sweep(20.0, n=2, c=1.0),
         lambda Pi: 1.0 / (1.0 + (20.0 / Pi) ** 2)),
    ]
    for label, sweep, gain_of_Pi in window_specs:
        case = _window_case(label, sweep, gain_of_Pi)
        for role, Pi, G in case.pop("points"):
            r = run(Pi, G)
            r["role"] = role
            case.setdefault("points", []).append(r)
        out["windows"].append(case)

    # B1 (claim (b)): precision c = 3 sweep at R2 = 0.008 < F.
    f, df = precision_sweep(20.0, c=3.0)
    A = analyse(f, df)
    res = classify(A, 0.008)
    from kfclass.core import name as _name
    b1 = {"label": "B1", "R2": 0.008, "class": res["class"],
          "class_name": _name(res["class"]), "points": []}
    for Pi in (5.0, 10.0, 20.0):
        G = 3.0 * Pi / (Pi + 20.0)
        r = run(Pi, G)
        r["role"] = "failure_set"
        r["classification"]["in_failure_set"] = bool(
            r["classification"]["sigma2"] > 0.008)
        b1["points"].append(r)
    out["threshold_cases"].append(b1)

    # B2 (claim (b)): prior sweep at Pi = 1000, R2 = 0.006.
    f, df = prior_sweep(1000.0, c=1.0)
    A = analyse(f, df)
    res = classify(A, 0.006)
    b2 = {"label": "B2", "R2": 0.006, "class": res["class"],
          "class_name": _name(res["class"]), "points": []}
    for theta in (3000.0, 10000.0):
        G = 1000.0 / (1000.0 + theta)
        r = run(1000.0, G)
        r["role"] = "failure_set"
        r["theta_Pi0"] = theta
        r["classification"]["in_failure_set"] = bool(
            r["classification"]["sigma2"] > 0.006)
        b2["points"].append(r)
    out["threshold_cases"].append(b2)

    # Harness validation: applied gain exactly optimal.
    for Pi in (20.0, 100.0):
        r = run(Pi, g_star(Pi))
        r["role"] = "harness_matched"
        out["harness"].append(r)

    RECORDED["check2"] = out
    return out


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def test_check2_harness_matched_points_inside_band(check2):
    """Harness validation (brief): at G = g_star(Pi) both NEES and
    NIS must lie inside the band; an exit invalidates the harness,
    and check 2 is then reported as failed/invalid rather than
    reinterpreted."""
    for r in check2["harness"]:
        c = r["consistency"]
        assert not c["NEES_exit"], (
            f"harness invalid: NEES exit at matched point "
            f"Pi={r['Pi']:g}: NEES={c['NEES']:.4f}, band={c['band']}")
        assert not c["NIS_exit"], (
            f"harness invalid: NIS exit at matched point "
            f"Pi={r['Pi']:g}: NIS={c['NIS']:.4f}, band={c['band']}")


def test_check2_claim_a_windows(check2):
    """Claim (a): for each window W1-W3, NEES or NIS exits the band
    at at least one of the three interior operating points.
    Falsifier: a window whose interior points all keep both
    statistics inside the band.  A case that does not classify as
    a window breaks the design assumption and fails plainly."""
    for case in check2["windows"]:
        assert case["class"] == (0, 0, 1), (
            f"{case['label']}: design assumption broken -- classify "
            f"returned {case['class_name']} {case['class']}, "
            f"not a window")
        interior = [p for p in case["points"] if p["role"] == "interior"]
        assert len(interior) == 3
        exits = [p for p in interior
                 if p["consistency"]["NEES_exit"]
                 or p["consistency"]["NIS_exit"]]
        case["claim_a_holds"] = bool(exits)
        assert exits, (
            f"claim (a) fails for {case['label']}: no NEES/NIS exit "
            f"at any interior point "
            f"{[(p['Pi'], p['consistency']['NEES'], p['consistency']['NIS']) for p in interior]}")


def test_check2_claim_b_threshold_cases(check2):
    """Claim (b): threshold-type cases (rays, no window) exist
    where NEES/NIS fail.  Design assumptions, checked plainly:
    B1 classifies as a lower ray, B2 as an upper ray, and every
    listed point lies inside its failure set.  The claim itself:
    at least one of the two cases shows a NEES or NIS exit."""
    b1, b2 = check2["threshold_cases"]
    assert b1["class"] == (1, 0, 0), (
        f"B1: design assumption broken -- classify returned "
        f"{b1['class_name']} {b1['class']}, not a lower ray")
    assert b2["class"] == (0, 1, 0), (
        f"B2: design assumption broken -- classify returned "
        f"{b2['class_name']} {b2['class']}, not an upper ray")
    any_exit = False
    for case in (b1, b2):
        case["claim_b_exit"] = False
        for p in case["points"]:
            assert p["classification"]["in_failure_set"], (
                f"{case['label']}: point Pi={p['Pi']:g} not inside "
                f"the failure set (sigma2="
                f"{p['classification']['sigma2']:.6f} <= "
                f"R2={case['R2']})")
            if p["consistency"]["NEES_exit"] or p["consistency"]["NIS_exit"]:
                case["claim_b_exit"] = True
                any_exit = True
    assert any_exit, (
        "claim (b) fails: no NEES/NIS exit in either threshold-type "
        "case B1 or B2")


# ---------------------------------------------------------------- check 3

def test_check3_sinopoli_edge_limit():
    """The Dec 4 audit formalised: the classification edge on
    Sinopoli et al.'s MARE curve limits to the published
    lambda_c = 0.36.  Matching criteria are the brief's 1-5.
    (Analogue application, per the audit: the edges are MARE-curve
    edges, an upper-bound surrogate for E[P]; the kfclass
    classifier itself does not apply to the paper's model.)"""
    # 1. The anchor.
    lam_c = critical_value()
    assert abs(lam_c - 0.36) <= 1e-12
    assert abs(lam_c - 0.36) <= 1e-12

    R2s = [10.0, 50.0, 200.0, 1000.0, 1e4, 1e5, 1e6]
    edges = [edge_lambda(r) for r in R2s]

    # 2. Every edge strictly above lambda_c, strictly decreasing.
    assert all(e > lam_c for e in edges)
    assert all(a > b for a, b in zip(edges, edges[1:]))

    # 3. The limit at its exact closed-form rate, and the 1e6 edge.
    for r, e in zip(R2s, edges):
        gap = e - lam_c
        assert abs(gap - (1.54 / r + 1.6 / r ** 2)) <= 1e-12, (
            f"edge gap off its closed form at R2={r:g}: {gap:.6e}")
    assert abs(edges[-1] - lam_c) <= 2e-6

    # 5. The audit's tabulated edges, reproduced.
    tabulated = {10.0: 0.530000, 50.0: 0.391440,
                 200.0: 0.367740, 1000.0: 0.361542}
    for r, exp in tabulated.items():
        assert abs(edge_lambda(r) - exp) <= 1e-6

    # 4. Inversion: the MARE solve at edge_lambda(R2) recovers R2.
    inversions = []
    for r in (50.0, 200.0, 1000.0):
        res = mare_fixed_point(edge_lambda(r))
        assert res.converged
        assert abs(res.value - r) <= 0.005 * r, (
            f"MARE inversion at R2={r:g}: recovered {res.value:.4f}")
        inversions.append({"R2": r, "lam_star": edge_lambda(r),
                           "recovered": res.value})

    RECORDED["check3"] = {
        "lam_c": lam_c,
        "edges": [{"R2": r, "lam_star": e, "gap": e - lam_c}
                  for r, e in zip(R2s, edges)],
        "inversions": inversions,
    }


# ---------------------------------------------------------------- results

def test_zzz_write_benchmark_results():
    """Write the recorded numbers to benchmark_results.json.
    Defined last so it runs after the checks above in this module."""
    RESULTS_PATH.write_text(json.dumps(_jsonable(RECORDED), indent=2))
    assert RESULTS_PATH.exists()
