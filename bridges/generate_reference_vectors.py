"""Generate machine-readable contract test vectors for kfclass at commit 216ff2a.

Cleanly attributed DarkSnail <-> RedWing-Duck bridge utility (MIT / CC0-1.0
compatible). Reads ``kfclass.core`` as-is without modifying any core file, and
records:

ACCEPTANCE ANNOTATION (added 2026-12-09 by RedWing-Duck on acceptance
into KF-Classification-Application; DarkSnail's text above and below
is unchanged): the exact license statement is: bridge code and
reference vectors by DarkSnail, CC0-1.0; this repository is AGPL-3.0.
The 216ff2a pinning in this file and in
``bridges/kf_reference_vectors.json`` is the historical record of
the commit the vectors were generated against. Phase 1 (174 tests)
and Phase 2 (197 tests) have since landed: current Python now
matches the vectors' ``expected_mathematical`` fields on all 13
regression classifications (classes and components), so the
216ff2a regression split is closed and now historical; with the
2026-12-09 approach-direction fix in ``kfclass.core.analyse``,
current Python also derives the ``approach_minus`` signature the
truth records encode for the Pi = 1e80 sweeps. Suite total after
acceptance: 235 tests, all passing. The ``kf_wasm_bridge.wasm``
binary (``showcase/assets/kf_wasm_bridge.wasm`` in DarkSnail's full
patch) is NOT in this repository: the showcase panel, demo page,
and .wasm were not accepted, pending John Holder's separate go.

1. Exact primitive evaluations (``sigma2``, ``dsigma2_dG``, ``g_star``).
2. All 27 Proposition 4.3 / 4.5 rows from ``examples/prop42_reproduction.py``
   (``t8_3.json``).
3. Representative sweeps across all 6 built-in gain families (``prior``,
   ``coupling``, ``tanh``, ``exp``, ``hill``, ``precision``), including
   non-default ``(lam, sig)``.
4. Regression cases (``Pi = 1e80`` for ``hill``, ``tanh``, ``exp`` sweeps and
   the ``PPD = 40`` narrow-window witness) with BOTH ``observed_at_216ff2a``
   (verbatim output of commit 216ff2a) AND ``expected_mathematical`` (exact
   analytical truth), so any Rust / WASM32 port is verified honestly against
   both the baseline commit and mathematical ground truth.
5. Deterministic MARE and Monte Carlo reference anchors for
   ``audits/mo_sinopoli2008.py`` and ``audits/censi2009.py``.

Usage (from repository root):

    python bridges/generate_reference_vectors.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys

import numpy as np
import scipy
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kfclass import core  # noqa: E402
from examples.prop42_reproduction import CASES as PROP42_CASES  # noqa: E402
from audits import mo_sinopoli2008 as mo  # noqa: E402
from audits import censi2009 as ce  # noqa: E402


def _sanitize_json(obj):
    """Recursively convert non-finite floats into strict RFC-8259 JSON values."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        return v
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _git_head():
    try:
        out = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        short = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"full": out, "short": short}
    except Exception:
        return {"full": "unknown", "short": "unknown"}


def _build_sweep(sweep_name, params):
    lam = params.get("lam", core.LAM)
    sig = params.get("sig", core.SIG)
    if sweep_name == "prior":
        return core.prior_sweep(params["Pi"], c=params.get("c", core.C), lam=lam, sig=sig)
    if sweep_name == "coupling":
        return core.coupling_sweep(params["Pi"], params["Pi0"], lam=lam, sig=sig)
    if sweep_name == "tanh":
        return core.tanh_sweep(params["Pi"], c=params.get("c", core.C), lam=lam, sig=sig)
    if sweep_name == "exp":
        return core.exp_sweep(params["Pi"], c=params.get("c", core.C), lam=lam, sig=sig)
    if sweep_name == "hill":
        return core.hill_sweep(params["Pi"], c=params.get("c", core.C), lam=lam, sig=sig)
    if sweep_name == "precision":
        return core.precision_sweep(params["Pi0"], c=params.get("c", core.C), lam=lam, sig=sig)
    raise ValueError(f"Unknown sweep: {sweep_name}")


def _extract_signature(A):
    return {
        "L_minus": A["L_minus"],
        "L_plus": A["L_plus"],
        "approach_minus": A["approach_minus"],
        "approach_plus": A["approach_plus"],
        "limit_check": [bool(x) for x in A["limit_check"]],
        "turns": [
            {
                "x": float(t["x"]),
                "theta": float(t["theta"]),
                "value": float(t["value"]),
                "kind": str(t["kind"]),
            }
            for t in A["turns"]
        ],
        "critical_values": [float(v) for v in core.critical(A)],
    }


def _extract_classification(res):
    cls = res["class"]
    return {
        "class_name": core.name(cls),
        "class_raw": "All" if cls == "All" else list(cls),
        "components_log10": [[float(lo), float(hi)] for lo, hi in res["components"]],
    }


def _build_primitives():
    vectors = []
    cases = [
        (0.5, 1.0, 1.0, 0.01),
        (1.0, 60.0, 1.0, 0.01),
        (0.25, 500.0, 1.0, 0.01),
        (10.0, 1.0, 1.0, 0.01),
        (0.0, 1.0, 1.0, 0.01),
        (1.0, 1e6, 1.0, 0.01),
        (0.5, 1e80, 1.0, 0.01),
        (0.75, 12.0, 2.5, 0.05),
    ]
    for G, Pi, lam, sig in cases:
        gs = float(core.g_star(Pi, lam=lam, sig=sig))
        vectors.append({
            "G": G,
            "Pi": Pi,
            "lam": lam,
            "sig": sig,
            "sigma2": float(core.sigma2(G, Pi, lam=lam, sig=sig)),
            "dsigma2_dG": float(core.dsigma2_dG(G, Pi, lam=lam, sig=sig)),
            "g_star": gs,
            "sigma2_at_g_star": float(core.sigma2(gs, Pi, lam=lam, sig=sig)),
            "g_star_over_Pi": float(gs / Pi),
        })
    return vectors


def _build_prop42_rows():
    # Match exact ordering of examples/prop42_reproduction.py (27 rows)
    case_specs = [
        ("prior", {"Pi": 500.0, "c": 1.0, "lam": 1.0, "sig": 0.01}),
        ("prior", {"Pi": 60.0, "c": 1.0, "lam": 1.0, "sig": 0.01}),
        ("prior", {"Pi": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01}),
        ("coupling", {"Pi": 1.0, "Pi0": 1.0, "lam": 1.0, "sig": 0.01}),
    ]
    rows_out = []
    idx = 0
    for (label, A, rows), (sweep_name, params) in zip(PROP42_CASES, case_specs):
        sig_dict = _extract_signature(A)
        for desc, r2, expected in rows:
            idx += 1
            res = core.classify(A, r2)
            obs = _extract_classification(res)
            assert obs["class_name"] == expected, (label, desc, obs, expected)
            rows_out.append({
                "id": f"prop42_{idx:02d}",
                "case_label": label,
                "description": desc,
                "sweep": sweep_name,
                "params": params,
                "R2": float(r2),
                "t8_3_expected_class": expected,
                "observed_at_216ff2a": obs,
                "expected_mathematical": obs,
                "signature_at_216ff2a": sig_dict,
            })
    assert len(rows_out) == 27
    return rows_out


def _build_all_six_sweeps():
    specs = [
        ("prior_Pi60_c1", "prior", {"Pi": 60.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.004, 0.008053994956985545, 0.008610330811826106, 0.009583333333333333, 0.015]),
        ("prior_Pi1_c1", "prior", {"Pi": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.009975, 0.1325, 0.3825]),
        ("coupling_Pi1_Pi0_1", "coupling", {"Pi": 1.0, "Pi0": 1.0, "lam": 1.0, "sig": 0.01},
         [0.004975246918103915, 0.009975246918103916, 0.01, 0.015]),
        ("coupling_Pi60_Pi0_10", "coupling", {"Pi": 60.0, "Pi0": 10.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.0085, 0.01, 0.02]),
        ("tanh_Pi1_c1", "tanh", {"Pi": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.00997, 0.05, 0.30]),
        ("tanh_Pi60_c1", "tanh", {"Pi": 60.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.004, 0.0085, 0.0095, 0.015]),
        ("exp_Pi1_c1", "exp", {"Pi": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.00997, 0.05, 0.30]),
        ("exp_Pi60_c1", "exp", {"Pi": 60.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.004, 0.0085, 0.0095, 0.015]),
        ("hill_Pi1_c1", "hill", {"Pi": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.00997, 0.05, 0.30]),
        ("hill_Pi60_c1", "hill", {"Pi": 60.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.004, 0.0085, 0.0095, 0.015]),
        ("precision_Pi0_1_c1", "precision", {"Pi0": 1.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.01, 0.03, 0.15]),
        ("precision_Pi0_10_c1", "precision", {"Pi0": 10.0, "c": 1.0, "lam": 1.0, "sig": 0.01},
         [0.005, 0.01, 0.015, 0.05]),
        ("prior_nondefault_lam2_sig0p04", "prior", {"Pi": 25.0, "c": 1.5, "lam": 2.0, "sig": 0.04},
         [0.01, 0.018, 0.022, 0.05]),
    ]
    sample_thetas = [1e-3, 0.1, 1.0, 10.0, 1e3]
    out = []
    for vec_id, sweep_name, params, r2_list in specs:
        f, df = _build_sweep(sweep_name, params)
        A = core.analyse(f, df)
        samples = []
        for th in sample_thetas:
            samples.append({
                "theta": th,
                "f": float(f(th)),
                "df": float(df(th)),
            })
        classifications = []
        for r2 in r2_list:
            res = core.classify(A, r2)
            obs = _extract_classification(res)
            classifications.append({
                "R2": float(r2),
                "observed_at_216ff2a": obs,
                "expected_mathematical": obs,
            })
        out.append({
            "id": vec_id,
            "sweep": sweep_name,
            "params": params,
            "samples": samples,
            "signature": _extract_signature(A),
            "classifications": classifications,
        })
    return out


def _build_regression_cases():
    """Record both observed_at_216ff2a AND exact mathematical truth."""
    cases = []

    # 1. Pi = 1e80 sweeps: hill, tanh, exp (dir == 0 false-safe Empty bug at 216ff2a)
    # At Pi = 1e80, c = 1, lam = 1, sig = 0.01:
    # G^2 / (2 Pi) <= 5e-81 << 0.01, so sigma2(G) = 0.01 / (1 + G) to full float64 precision.
    # For G in (0, 1), sigma2 increases strictly from L_- = 0.005 (as theta -> 0, G -> 1)
    # to L_+ = 0.010 (as theta -> inf, G -> 0).
    # Exact crossing G_c = 0.01 / R2 - 1:
    #   hill: G = 1 / (1 + (th/Pi)^2)  => th/Pi = sqrt((1 - G_c) / G_c)
    #   tanh: G = tanh(Pi / th)        => th/Pi = 1 / atanh(G_c)
    #   exp : G = 1 - exp(-Pi / th)    => th/Pi = -1 / ln(1 - G_c)
    pi_big = 1e80
    log10_pi = 80.0
    r2_values = [0.004, 0.006, 0.008, 0.012]

    def _exact_x_crossing(sweep_name, r2):
        gc = 0.01 / r2 - 1.0
        if sweep_name == "hill":
            ratio = math.sqrt((1.0 - gc) / gc)
        elif sweep_name == "tanh":
            ratio = 1.0 / math.atanh(gc)
        elif sweep_name == "exp":
            ratio = -1.0 / math.log(1.0 - gc)
        else:
            raise ValueError(sweep_name)
        return log10_pi + math.log10(ratio)

    for sweep_name in ("hill", "tanh", "exp"):
        params = {"Pi": pi_big, "c": 1.0, "lam": 1.0, "sig": 0.01}
        f, df = _build_sweep(sweep_name, params)
        A = core.analyse(f, df)
        r2_entries = []
        for r2 in r2_values:
            obs = _extract_classification(core.classify(A, r2))
            if r2 < 0.005:
                exp_cls = {
                    "class_name": "All",
                    "class_raw": "All",
                    "components_log10": [[-250.0, 250.0]],
                }
            elif r2 >= 0.010:
                exp_cls = {
                    "class_name": "Empty",
                    "class_raw": [0, 0, 0],
                    "components_log10": [],
                }
            else:
                xc = _exact_x_crossing(sweep_name, r2)
                exp_cls = {
                    "class_name": "upper ray",
                    "class_raw": [0, 1, 0],
                    "components_log10": [[xc, 250.0]],
                }
            r2_entries.append({
                "R2": r2,
                "observed_at_216ff2a": obs,
                "expected_mathematical": exp_cls,
                "diverges_at_216ff2a": obs["class_name"] != exp_cls["class_name"],
            })
        cases.append({
            "id": f"reg_pi1e80_{sweep_name}",
            "category": "pi_1e80_dir_zero_bug",
            "curve_type": "builtin_sweep",
            "sweep": sweep_name,
            "params": params,
            "notes": (
                "At Pi=1e80 the transition sits near log10(theta)=80, outside "
                "the default [-60, 60] scan grid. At commit 216ff2a, dir==0 "
                "swaps (lo_v, hi_v) in classify() and falsely reports Empty "
                "for R2 in (0.005, 0.010); the true class is upper ray."
            ),
            "observed_signature_at_216ff2a": _extract_signature(A),
            "expected_mathematical_signature": {
                "L_minus": 0.005,
                "L_plus": 0.010,
                "approach_minus": "above",
                "approach_plus": "below",
                "turns": [],
                "critical_values": [0.005, 0.010],
            },
            "classifications": r2_entries,
        })

    # 2. Narrow-window witness (PPD=40 blind spot at commit 216ff2a)
    # f(10^x) = 0.005 + 0.005 / (1 + exp(-0.5*x)) + 0.02 * exp(-((x - 0.0125) / 0.003)^2)
    def f_wit(th):
        x = np.log10(th)
        with np.errstate(over="ignore", under="ignore"):
            sigm = 0.005 / (1.0 + np.exp(-0.5 * x))
            bump = 0.02 * np.exp(-((x - 0.0125) / 0.003) ** 2)
        return 0.005 + sigm + bump

    def df_wit(th):
        x = np.log10(th)
        with np.errstate(over="ignore", under="ignore"):
            ex = np.exp(-0.5 * x)
            s = 1.0 / (1.0 + ex)
            dsigm_dx = 0.005 * 0.5 * s * (1.0 - s)
            u = (x - 0.0125) / 0.003
            dbump_dx = 0.02 * (-2.0 * u / 0.003) * np.exp(-u * u)
            df_dx = dsigm_dx + dbump_dx
        return df_dx / (th * math.log(10.0))

    A_wit_216 = core.analyse(f_wit, df_wit)
    obs_wit_015 = _extract_classification(core.classify(A_wit_216, 0.015))
    # Compute exact mathematical turning points & crossings via high-resolution bracketing
    x_max = float(brentq(lambda x: float(df_wit(10.0 ** x)), 0.010, 0.015, xtol=1e-15))
    y_max = float(f_wit(10.0 ** x_max))
    x_min = float(brentq(lambda x: float(df_wit(10.0 ** x)), 0.016, 0.025, xtol=1e-15))
    y_min = float(f_wit(10.0 ** x_min))
    xc_lo = float(brentq(lambda x: float(f_wit(10.0 ** x)) - 0.015, 0.0, x_max, xtol=1e-15))
    xc_hi = float(brentq(lambda x: float(f_wit(10.0 ** x)) - 0.015, x_max, x_min, xtol=1e-15))

    cases.append({
        "id": "reg_narrow_window_witness",
        "category": "ppd40_narrow_window_blind_spot",
        "curve_type": "custom_witness",
        "formula_x": "0.005 + 0.005/(1 + exp(-0.5*x)) + 0.02*exp(-((x - 0.0125)/0.003)^2), x = log10(theta)",
        "params": {
            "base": 0.005,
            "sigmoid_amp": 0.005,
            "sigmoid_rate": 0.5,
            "bump_amp": 0.02,
            "bump_center_x": 0.0125,
            "bump_width_x": 0.003,
        },
        "notes": (
            "Bump peak (~0.02751 at x=0.0125, width 0.003 dex) sits midway "
            "between PPD=40 grid nodes x=0.000 and x=0.025 where df > 0 at "
            "both nodes. Commit 216ff2a finds turns=[] and falsely classifies "
            "R2=0.015 as Empty; the true class is window."
        ),
        "observed_signature_at_216ff2a": _extract_signature(A_wit_216),
        "expected_mathematical_signature": {
            "L_minus": 0.005,
            "L_plus": 0.010,
            "approach_minus": "above",
            "approach_plus": "below",
            "turns": [
                {"x": x_max, "theta": float(10.0 ** x_max), "value": y_max, "kind": "max"},
                {"x": x_min, "theta": float(10.0 ** x_min), "value": y_min, "kind": "min"},
            ],
            "critical_values": [0.005, 0.010, y_max, y_min],
        },
        "classifications": [
            {
                "R2": 0.015,
                "observed_at_216ff2a": obs_wit_015,
                "expected_mathematical": {
                    "class_name": "window",
                    "class_raw": [0, 0, 1],
                    "components_log10": [[xc_lo, xc_hi]],
                },
                "diverges_at_216ff2a": obs_wit_015["class_name"] != "window",
            }
        ],
    })

    return cases


def _build_mc_reference_anchors():
    """Deterministic MARE bounds and statistical bands for MC replacement checks."""
    mo_mare = {}
    for label, Cmat in (("counterexample", mo.C_COUNTEREXAMPLE), ("control", mo.C_CONTROL)):
        mo_mare[label] = {}
        for p in (0.70, 0.75, 0.80, 0.85, 0.90, 0.9375, 0.96, 0.99):
            r = mo.mare_fixed_point_mat(Cmat, p)
            mo_mare[label][str(p)] = {
                "converged": bool(r.converged),
                "exceeded_cap": bool(r.exceeded_cap),
                "trace": float(r.trace) if r.converged else None,
                "iterations": int(r.iterations),
            }

    ce_mare = {}
    for gbar in (0.6, 0.75, 0.8, 0.9):
        r = ce.mare_fixed_point(gbar, max_iter=50000)
        ce_mare[str(gbar)] = {
            "converged": bool(r.converged),
            "exceeded_cap": bool(r.exceeded_cap),
            "value": float(r.value) if r.converged else None,
            "iterations": int(r.iterations),
        }

    return {
        "mo_sinopoli2008": {
            "A": [[2.0, 0.0], [0.0, -2.0]],
            "C_counterexample": [[1.0, 1.0], [1.0, 1.0]],
            "C_control": [[1.0, 0.0], [0.0, 1.0]],
            "Q": [[1.0, 0.0], [0.0, 1.0]],
            "R": [[1.0, 0.0], [0.0, 1.0]],
            "SIGMA0": [[1.0, 0.0], [0.0, 1.0]],
            "published": mo.PUBLISHED,
            "default_probe": {"T": mo.PROBE_T, "ntraj": mo.PROBE_NTRAJ, "seed": mo.PROBE_SEED, "cap": mo.TRACE_CAP},
            "mare_exact": mo_mare,
            "statistical_contracts": {
                "contrast_p0p85_ratio_min": 10.0,
                "settled_p0p99_counterexample_mare_upper_bound": mo_mare["counterexample"]["0.99"]["trace"],
                "settled_p0p99_control_mare_upper_bound": mo_mare["control"]["0.99"]["trace"],
            },
        },
        "censi2009": {
            "a": ce.A,
            "q": ce.Q,
            "r": ce.R,
            "published": ce.PUBLISHED,
            "default_mc": {"T": ce.MC_T, "ntraj": ce.MC_NTRAJ, "seed": ce.MC_SEED},
            "mare_exact": ce_mare,
            "statistical_contracts": {
                "gamma_0p6_mean_abs_late_band": [1.8, 3.5],
                "gamma_0p6_vs_0p9_sq_ratio_min": 50.0,
                "gamma_0p6_vs_0p9_P_end_ratio_min": 20.0,
            },
        },
    }


def generate():
    payload = {
        "schema_version": "1.0",
        "source_repo": "RedWing-Duck/KF-Classification-Application",
        "source_commit": _git_head(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "defaults": {
            "LAM": core.LAM,
            "C": core.C,
            "SIG": core.SIG,
            "GRID_LO": core.GRID_LO,
            "GRID_HI": core.GRID_HI,
            "PPD": core.PPD,
            "LIM_LO": core.LIM_LO,
            "LIM_HI": core.LIM_HI,
            "EQ_RTOL": core.EQ_RTOL,
            "XTOL": core.XTOL,
        },
        "primitives": _build_primitives(),
        "prop42_and_prop52_rows": _build_prop42_rows(),
        "all_six_sweeps": _build_all_six_sweeps(),
        "regression_cases": _build_regression_cases(),
        "mc_reference_anchors": _build_mc_reference_anchors(),
    }
    clean = _sanitize_json(payload)
    out_path = os.path.join(ROOT, "bridges", "kf_reference_vectors.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    # Verify strict RFC-8259 round-trip
    def _reject(tok):
        raise ValueError(f"Non-RFC-8259 JSON token emitted: {tok!r}")
    json.loads(text, parse_constant=_reject)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"Wrote {out_path} ({len(text):,} bytes)")
    print(f"  commit: {clean['source_commit']['short']} ({clean['source_commit']['full']})")
    print(f"  primitives: {len(clean['primitives'])}")
    print(f"  prop42/52 rows: {len(clean['prop42_and_prop52_rows'])}")
    print(f"  all_six_sweeps: {len(clean['all_six_sweeps'])}")
    print(f"  regression_cases: {len(clean['regression_cases'])}")
    for rc in clean["regression_cases"]:
        divs = sum(1 for c in rc["classifications"] if c["diverges_at_216ff2a"])
        print(f"    {rc['id']}: {divs}/{len(rc['classifications'])} rows diverge at 216ff2a vs mathematical truth")


if __name__ == "__main__":
    generate()
