"""Sampling applications runner: thesis sections 6.3-6.5.

Classifies the sampled-data families D1-D3 (and the fixed-gain and
optimal-gain benchmarks) along the sampling interval dt, using
kfclass.core.analyse/classify on the sweeps from
applications/sampling_d1_d3.py, and runs a small turning-point
census in the spirit of Numerical result 6.21.

Conjecture 6.22 (at most two turning points along dt for D1-D3 in
every metric) is OPEN.  The census below is numerical evidence
only; it is not a proof and does not claim to be one.

Run from the repo root:

    python applications/run_sampling.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from applications.sampling_d1_d3 import (  # noqa: E402
    METRICS,
    d1_sweep,
    d2_sweep,
    d3_excess_condition,
    d3_sweep,
    optimal_sweep,
)
from kfclass.core import analyse, classify, name  # noqa: E402

F = 0.01  # Sig / lam at the defaults lam = 1, Sig = 0.01, Pi = 1


def show(label, sweep, R2, **grid):
    A = analyse(*sweep, **grid)
    out = classify(A, R2)
    turns = ", ".join(
        f"{t['kind']} {t['value']:.6g} at dt={t['theta']:.6g}"
        for t in A["turns"]
    ) or "no turns"
    print(f"  {label}: {turns}")
    print(f"    R2={R2:g}: {name(out['class'])} {out['components']}")
    return A, out


def main():
    print("Thesis section 6.5 worked example: D1, G = 0.5 "
          "(lam = 1, Sig = 0.01, Pi = 1, F = 0.01)")
    print(" thesis: posterior rises from 0.09 to a single maximum "
          "0.20457 at dt = 2.4645,")
    print(" then falls to 0; averaged crosses F at dtE = 100, dips "
          "to 0.0099875 at dt = 200.")
    A, _ = show("D1 posterior", d1_sweep(0.5, "posterior"), 0.15)
    turn = A["turns"][0]
    assert turn["kind"] == "max"
    assert abs(turn["theta"] - 2.4645) < 1e-3
    assert abs(turn["value"] - 0.20457) < 1e-5
    _, out = show("D1 posterior", d1_sweep(0.5, "posterior"), F)
    assert name(out["class"]) == "lower ray"
    assert abs(out["components"][0][1] - 2.0) < 1e-9  # dtE = 100
    A, out = show("D1 averaged ", d1_sweep(0.5, "averaged"), 0.00999,
                  grid_lo=-8)
    turn = A["turns"][0]
    assert turn["kind"] == "min"
    assert abs(turn["value"] - 0.0099875) < 5e-8
    assert name(out["class"]) == "two rays"

    print("\nD1 below threshold: G = 0.019 < 2 F Pi = 0.02 "
          "(thesis section 6.5)")
    print(" thesis: averaged error has a maximum, then a minimum "
          "below the starting value;")
    print(" excess set Empty (Proposition 6.15).")
    A, out = show("D1 averaged ", d1_sweep(0.019, "averaged"), F,
                  grid_lo=-8)
    assert [t["kind"] for t in A["turns"]] == ["max", "min"]
    assert name(out["class"]) == "Empty"

    print("\nD2, c = Pi = Pi0 = 1: Proposition 6.16 edge "
          "dtE = (c - 2 F Pi0) / ((2 - c) F Pi) = 98")
    _, out = show("D2 posterior", d2_sweep(1.0, 1.0, "posterior"), F)
    assert name(out["class"]) == "lower ray"
    assert abs(out["components"][0][1] - np.log10(98.0)) < 1e-9

    print("\nD3 onset (Proposition 6.17, nu = 0.02): excess near "
          "dt = 0 iff rho > 2 + nu = 2.02")
    dt = np.logspace(-6, -2, 400)
    for rho, want in ((2.01, False), (2.02, False), (3.0, True)):
        got = bool(d3_excess_condition(dt, rho).any())
        print(f"  rho={rho}: excess near 0 = {got} (thesis: {want})")
        assert got == want
    print(" D3 posterior excess set at R2 = F (thesis census: lower "
          "ray or Empty in 1,000 of 1,000 sets):")
    for rho, want in ((1.5, "Empty"), (3.0, "lower ray"),
                      (10.0, "lower ray")):
        out = classify(analyse(*d3_sweep(rho, "posterior")), F)
        print(f"  rho={rho}: {name(out['class'])} (expected {want})")
        assert name(out["class"]) == want

    print("\nTheorem 6.19: the optimal gain along dt")
    A = analyse(*optimal_sweep("posterior"))
    assert len(A["turns"]) == 0
    print(f"  posterior: no turns, limits "
          f"({A['L_minus']:.7f}, {A['L_plus']:.7f}); "
          f"R2=0.005 -> {name(classify(A, 0.005)['class'])}, "
          f"R2=0.00999 -> {name(classify(A, 0.00999)['class'])}")
    for metric in ("prior", "averaged"):
        A = analyse(*optimal_sweep(metric), grid_lo=-8, grid_hi=8)
        assert len(A["turns"]) == 0
        print(f"  {metric}: no turns, limits "
              f"({A['L_minus']:.7f}, {A['L_plus']:.7f}); "
              f"R2=0.0099 -> {name(classify(A, 0.0099)['class'])}, "
              f"R2=0.00997 -> {name(classify(A, 0.00997)['class'])}, "
              f"R2=0.02 -> {name(classify(A, 0.02)['class'])}")

    print("\nConjecture 6.22 census -- NUMERICAL EVIDENCE ONLY, "
          "not a proof.")
    print(" Conjecture: D1-D3 have at most two turning points along "
          "dt in every metric.")
    sets = []
    for G, Pi in ((0.019, 1.0), (0.1, 1.0), (0.5, 1.0), (2.0, 1.0),
                  (3.0, 100.0), (0.5, 100.0)):
        sets += [("D1", f"G={G}, Pi={Pi}", d1_sweep(G, m, Pi=Pi))
                 for m in METRICS]
    for c, Pi0 in ((0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (1.0, 5.0),
                   (1.9, 2.0)):
        sets += [("D2", f"c={c}, Pi0={Pi0}", d2_sweep(c, Pi0, m))
                 for m in METRICS]
    for rho in (1.5, 3.0, 10.0):
        sets += [("D3", f"rho={rho}", d3_sweep(rho, m))
                 for m in METRICS]
    worst = 0
    for fam, label, sweep in sets:
        A = analyse(*sweep, grid_lo=-6, grid_hi=6)
        n = len(A["turns"])
        worst = max(worst, n)
        assert not A["unresolved"], (fam, label)
        print(f"  {fam} {label:16s} turns: "
              f"{[ (t['kind'], round(t['theta'], 3)) for t in A['turns'] ]}")
    print(f" census: {len(sets)} (family, metric) curves, max turning "
          f"points found = {worst} (conjecture's bound: 2)")
    assert worst <= 2

    print("\nAll sampling runner checks passed.")


if __name__ == "__main__":
    main()
