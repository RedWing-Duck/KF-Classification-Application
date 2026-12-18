"""Exploratory edge-straddling sweep (follow-up draft, 2026-12-17).

EXPLORATORY -- not part of the scored benchmark.  This sweep was
designed and written in full after the scored results in
``benchmark_results.json`` were seen; it carries no verdict on
claims (a) or (b) of BENCHMARK.md's Check 2.  The design text is
reproduced in BENCHMARK.md's section "Exploratory:
edge-straddling sweep".

Question: at the edges of each scored window (W1, W2, W3), does
NEES change state where the classification does?

Part A reuses the scored Check 2 harness exactly (the filter
reports the optimal covariance ``P(Pi)`` while applying the
sweep's gain), at 24 points straddling the two window edges of
each window: offsets -0.2, -0.05, +0.05, +0.2 decades in
``log10(Pi)`` from each edge, two inside and two outside per
edge.  Seeds ``default_rng(20261217 + point_index)``.

Part B is the same 24 points with matched belief: the filter
reports its true steady-state covariance for the gain it applies,
``P_rep = sigma2(G, Pi)`` (the ``matched_belief`` flag on the
scored harness's simulator; the simulated dynamics are
unchanged).  Seeds ``default_rng(20261218 + point_index)``.

Harness checks run first, under each part's seed base: the two
matched points from Check 2 (``G = g_star(Pi)``, ``Pi = 20, 100``)
must keep NEES and NIS inside the band.  They use seeds
``base + 24`` and ``base + 25`` so no harness seed collides with
a sweep point's.

Point order (defines point_index): windows W1, W2, W3; within a
window, the lower edge then the upper edge; within an edge, the
offsets in the order -0.2, -0.05, +0.05, +0.2.

Results are written to ``benchmark_exploratory_results.json``.
The reported-covariance family (NEES/NIS) and the actual-error
family (the classification) are recorded in separate fields
throughout, as in the scored results, and never blended.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "test_benchmark", ROOT / "tests" / "test_benchmark.py")
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)

from kfclass.core import (  # noqa: E402
    g_star, hill_precision_sweep, precision_sweep, sigma2,
)

RESULTS_PATH = ROOT / "benchmark_exploratory_results.json"
SEED_BASE_A = 20261217
SEED_BASE_B = 20261218
OFFSETS = (-0.2, -0.05, 0.05, 0.2)

WINDOW_SPECS = [
    ("W1", precision_sweep(20.0, c=3.0),
     lambda Pi: 3.0 * Pi / (Pi + 20.0)),
    ("W2", precision_sweep(20.0, c=1.0),
     lambda Pi: 1.0 * Pi / (Pi + 20.0)),
    ("W3", hill_precision_sweep(20.0, n=2, c=1.0),
     lambda Pi: 1.0 / (1.0 + (20.0 / Pi) ** 2)),
]


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _point_record(window, edge_name, edge_log10, offset, Pi, G, R2,
                  sim, seed):
    """Assemble one exploratory point: the two families in
    separate fields, plus the harness diagnostic."""
    s2 = sim["classification"]["sigma2"]
    cons = sim["consistency"]
    # Geometric position: the window is the failure-set component
    # between the edges, so at the lo edge positive offsets are
    # inside it and at the hi edge negative offsets are.
    inside = (offset > 0) if edge_name == "lo" else (offset < 0)
    return {
        "window": window,
        "edge": edge_name,
        "edge_log10_Pi": edge_log10,
        "offset_decades": offset,
        "inside_window": bool(inside),
        "Pi": Pi,
        "G": G,
        "seed": seed,
        "classification": {
            "sigma2": s2,
            "R2": R2,
            "fail": bool(s2 > R2),
            "sigma2_over_P": s2 / tb._riccati_P(Pi),
        },
        "consistency": {
            "NEES": cons["NEES"],
            "NIS": cons["NIS"],
            "band": cons["band"],
            "NEES_exit": cons["NEES_exit"],
            "NIS_exit": cons["NIS_exit"],
            "exit": bool(cons["NEES_exit"] or cons["NIS_exit"]),
        },
        "diagnostic_simulated_variance": sim[
            "diagnostic_simulated_variance"],
        "diagnostic_rel_dev": (
            sim["diagnostic_simulated_variance"] / s2 - 1.0),
    }


def _harness_checks(seed_base, matched_belief):
    """The two matched points from Check 2, rerun under the given
    seed base (seeds base+24, base+25).  Both NEES and NIS must
    stay inside the band."""
    out = []
    for j, Pi in enumerate((20.0, 100.0)):
        seed = seed_base + 24 + j
        r = tb._simulate(Pi, g_star(Pi), seed,
                         matched_belief=matched_belief)
        c = r["consistency"]
        out.append({
            "Pi": Pi, "G": g_star(Pi), "seed": seed,
            "matched_belief": matched_belief,
            "NEES": c["NEES"], "NIS": c["NIS"], "band": c["band"],
            "NEES_exit": c["NEES_exit"], "NIS_exit": c["NIS_exit"],
            "inside_band": bool(not c["NEES_exit"]
                                and not c["NIS_exit"]),
            "diagnostic_simulated_variance":
                r["diagnostic_simulated_variance"],
            "diagnostic_rel_dev": (
                r["diagnostic_simulated_variance"]
                / r["classification"]["sigma2"] - 1.0),
        })
    return out


def main():
    scored = json.loads((ROOT / "benchmark_results.json")
                        .read_text())
    scored_windows = {w["label"]: w
                      for w in scored["check2"]["windows"]}

    # Build the 24 straddle points from the scored construction
    # (same sweeps, same R2 rule, edges from classify), and check
    # the construction reproduces the scored windows exactly.
    specs = []  # (window, edge_name, edge_log10, offset, Pi, G, R2)
    for label, sweep, gain_of_Pi in WINDOW_SPECS:
        case = tb._window_case(label, sweep, gain_of_Pi)
        R2 = case["R2"]
        components = case["components_log10"]
        assert case["class"] == (0, 0, 1) and len(components) == 1, (
            f"{label}: not a single window; design broken")
        lo, hi = components[0]
        ref = scored_windows[label]
        assert abs(R2 - ref["R2"]) <= 1e-12 * ref["R2"], (
            f"{label}: R2 drifted from the scored sweep")
        assert abs(lo - ref["components_log10"][0][0]) < 1e-9
        assert abs(hi - ref["components_log10"][0][1]) < 1e-9
        for edge_name, edge in (("lo", lo), ("hi", hi)):
            for offset in OFFSETS:
                Pi = 10.0 ** (edge + offset)
                specs.append((label, edge_name, edge, offset, Pi,
                              gain_of_Pi(Pi), R2))
    assert len(specs) == 24

    results = {
        "status": "exploratory -- no verdict on claims (a) or (b)",
        "design": {
            "points": "offsets -0.2, -0.05, +0.05, +0.2 decades at "
                      "both edges of W1, W2, W3 (same sweeps and "
                      "R2 rule as scored Check 2); point_index in "
                      "window, edge (lo, hi), offset order",
            "N_runs": tb.N_RUNS, "dt": tb.DT,
            "band": [tb.BAND_LO, tb.BAND_HI],
            "seed_base_part_a": SEED_BASE_A,
            "seed_base_part_b": SEED_BASE_B,
            "harness_seeds": "base + 24 (Pi = 20), base + 25 "
                             "(Pi = 100)",
        },
        "harness_checks": {},
        "part_a": [],
        "part_b": [],
    }

    for part, base, matched in (("part_a", SEED_BASE_A, False),
                                ("part_b", SEED_BASE_B, True)):
        checks = _harness_checks(base, matched)
        results["harness_checks"][part] = checks
        for c in checks:
            print(f"[{part}] harness Pi={c['Pi']:g}: "
                  f"NEES={c['NEES']:.4f} NIS={c['NIS']:.4f} "
                  f"inside_band={c['inside_band']}")
        for idx, (label, edge_name, edge, offset, Pi, G, R2) \
                in enumerate(specs):
            seed = base + idx
            sim = tb._simulate(Pi, G, seed, matched_belief=matched)
            rec = _point_record(label, edge_name, edge, offset,
                                Pi, G, R2, sim, seed)
            rec["point_index"] = idx
            results[part].append(rec)
            cl = rec["classification"]
            co = rec["consistency"]
            print(f"[{part}] {idx:2d} {label} {edge_name} "
                  f"{offset:+.2f} Pi={Pi:9.4f} "
                  f"fail={cl['fail']!s:5s} "
                  f"s2/P={cl['sigma2_over_P']:.4f} "
                  f"NEES={co['NEES']:.4f} NIS={co['NIS']:.4f} "
                  f"exit={co['exit']!s:5s} "
                  f"diag={rec['diagnostic_rel_dev']:+.3f}")

    RESULTS_PATH.write_text(json.dumps(_jsonable(results),
                                       indent=2))
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
