"""Runnable summary for the joint-map exploration (EXPLORATION).

Prints compact text summaries of the two-parameter class maps built
by ``applications/joint_map.py`` -- the precision map over
``(Pi0, c)``, the Hill-precision maps over ``(Pi0, c)`` for
``n = 1, 2, 3``, the relay surface ``sigma2(G, Pi)`` with its
optimal envelope -- plus the section 7.1-7.2 ordering-probe outcome,
and asserts the internal slice consistency of every map (each cell
recomputed independently from the 1D constructor) and of the relay
surface (column boundaries recomputed through ``analyse`` /
``classify`` on the 1D gain sweep).

Everything here is grid-resolution numerics on the existing scalar
families.  It is not thesis content and proves nothing; see
``applications/JOINT-MAP-EXPLORATION.md``.

Run: python applications/run_joint_map.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from applications.joint_map import (
    CODE_WINDOW,
    hill_precision_map,
    hill_precision_maps,
    optimal_envelope,
    ordering_probe,
    precision_map,
    relay_column_edges,
    relay_surface,
)
from kfclass.core import analyse, classify, gain_sweep, name, precision_sweep, hill_precision_sweep

GLYPH = {0: ".", 1: "L", 2: "U", 3: "T", 4: "W", 5: "A", 6: "X"}
LEGEND = (". Empty   L lower ray   U upper ray   T two rays   "
          "W window   A All   X mixed/multi-window")


def show_map(title, m, u_label, v_label):
    print(f"\n{title}  (R2 = {m['R2']:g}; rows: {v_label}, cols: {u_label})")
    print("        " + "".join(f"{np.log10(u):5.0f}" for u in m["u"])
          + "   <- log10 " + u_label)
    for j, vv in enumerate(m["v"]):
        row = "".join(f"{GLYPH[c]:>5}" for c in m["code"][j])
        print(f"{vv:8.3g} {row}")
    counts = {GLYPH[c]: int((m["code"] == c).sum())
              for c in sorted(set(m["code"].ravel().tolist()))}
    print("  counts:", counts)


def check_map_slices(title, m, build):
    """Recompute every cell from the 1D constructor; count mismatches."""
    bad = 0
    for j, vv in enumerate(m["v"]):
        for i, uu in enumerate(m["u"]):
            f, df = build(float(uu), float(vv))
            cls = classify(analyse(f, df), m["R2"])["class"]
            if name(cls) != m["names"][j, i]:
                bad += 1
    print(f"  slice consistency ({title}): {bad} mismatches "
          f"over {m['code'].size} cells")
    return bad


def main():
    bad = 0

    # ---- precision map over (Pi0, c)
    m = precision_map()
    show_map("precision_sweep over (Pi0, c)", m, "Pi0", "c")
    print("  " + LEGEND)
    F = 0.01
    wins = [(m["u"][i], m["v"][j]) for j, i in zip(*np.nonzero(m["code"] == CODE_WINDOW))]
    kap = [c / (F * p0) for p0, c in wins]
    print(f"  window cells: {len(wins)}; kappa = c/(F*Pi0) ranges "
          f"{min(kap):.3g}..{max(kap):.3g} over them (Prop 5.8 needs "
          f"kappa > 2 for a peak above F; at R2 = 1.05 F the window "
          f"also needs the peak M > R2)")
    bad += check_map_slices("precision", m,
                            lambda Pi0, c: precision_sweep(Pi0, c))

    # ---- Hill-precision maps over (Pi0, c), one per n
    maps = hill_precision_maps()
    for n, hm in maps.items():
        show_map(f"hill_precision_sweep n = {n} over (Pi0, c)", hm, "Pi0", "c")
        bad += check_map_slices(
            f"hill n={n}", hm,
            lambda Pi0, c, n=n: hill_precision_sweep(Pi0, n, c))
    j = list(maps[2]["v"]).index(1.0)
    i = list(maps[2]["u"]).index(20.0)
    print(f"  thesis witness inside the n = 2 map: cell (Pi0 = 20, "
          f"c = 1) is {maps[2]['names'][j, i]} (Proposition 5.13)")

    # ---- relay surface sigma2(G, Pi) and the optimal envelope
    R2 = 0.0075
    s = relay_surface(R2)
    print(f"\nrelay surface sigma2(G, Pi) at R2 = {R2:g}: "
          f"{s['fail'].mean():.1%} of the grid fails")
    for Pi in (1.0, 100.0, 1000.0):
        edges = relay_column_edges(Pi, R2)
        f, df = gain_sweep(lambda th: th, lambda th: 1.0 + 0.0 * th, Pi)
        C = classify(analyse(f, df), R2)
        inner = sorted({round(x, 6) for comp in C["components"]
                        for x in comp if abs(x) < 200})
        print(f"  Pi = {Pi:6.0f}: surface edges "
              f"{[round(e, 6) for e in edges]}  vs  1D gain-sweep "
              f"class {name(C['class'])}, interior edges {inner}")
        assert len(edges) == len(inner)
        for e, c in zip(edges, inner):
            assert abs(e - c) < 1e-4
    env = optimal_envelope([0.01, 1.0, 100.0, 1e4])
    print("  optimal envelope (data, for overlay):")
    for Pi, Gs, ss in zip(env["Pi"], env["G_star"], env["sigma_star2"]):
        print(f"    Pi = {Pi:8.2f}   G* = {Gs:10.6f}   sigma_*^2 = {ss:.8f}")

    # ---- ordering probe (thesis 7.1-7.2 consistency check)
    print("\nordering probe (thesis Prop 7.7 via Thm 7.2; consistency "
          "check only, not a test of Thm 7.6):")
    probe = ordering_probe()
    for fam, r in probe.items():
        line = (f"  {fam:17s} [{r['thesis_reference']}] ordered: "
                f"{r['ordered_per_thesis']!s:5s}  monotone: "
                f"{r['monotone_nonincreasing']!s:5s}  consistent: "
                f"{r['consistent']}")
        print(line)
        assert r["consistent"]

    assert bad == 0
    print("\nAll joint-map checks passed.")


if __name__ == "__main__":
    main()
