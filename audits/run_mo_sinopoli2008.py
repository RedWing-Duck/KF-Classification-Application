"""Run the Mo & Sinopoli (2008) Section V counterexample harness.

For the counterexample system (A = diag(2, -2), C = [[1,1],[1,1]])
and the control (same A, C = I), on the probe grid
p in {0.70, 0.75, 0.80, 0.85, 0.90, 0.9375, 0.96, 0.99}:

- the matrix MARE iteration (deterministic): converged / diverged /
  still creeping at the iteration budget;
- the Monte Carlo probe (seed 7, 2000 trajectories, T = 1200):
  mean trace at checkpoints, late-window mean trace, fraction of
  trajectories above trace 1e6.

The published claim under test: the counterexample's critical value
is pc = 15/16 = 0.9375, not the naive 3/4; the control's is 3/4.
The harness verdict printed at the end is "established" if both
lines of evidence show the contrast (counterexample divergent at
p = 0.85 and 0.90 where the control is bounded; both bounded at
0.96 and 0.99), and the script exits nonzero if the encoded checks
fail.  See audits/MO-SINOPOLI-2008-SETUP.md for the full note.

Run from the repository root (takes about a minute):

    python audits/run_mo_sinopoli2008.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.mo_sinopoli2008 import (
    C_CONTROL, C_COUNTEREXAMPLE, PROBE_GRID, PUBLISHED, mare_fixed_point_mat,
    mc_probe,
)

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def mare_state(r):
    if r.converged:
        return f"converged, trace {r.trace:10.5f} ({r.iterations} iters)"
    if r.exceeded_cap:
        return f"DIVERGED past cap at iteration {r.iterations}"
    return f"no convergence in {r.iterations} iterations " \
           f"(still creeping, trace {r.trace:.6g})"


def main():
    print("Mo & Sinopoli (2008), Section V -- counterexample harness")
    print("A = diag(2, -2), Q = R = Sigma_0 = I")
    print(f"Published: pc(counterexample) = {PUBLISHED['pc_counterexample']}, "
          f"naive formula = {PUBLISHED['pc_naive']}, "
          f"pc(control, C = I) = {PUBLISHED['pc_control']}")
    print()

    systems = [("counterexample C=[[1,1],[1,1]]", C_COUNTEREXAMPLE),
               ("control      C=I", C_CONTROL)]
    mare = {}
    probe = {}
    for name, C in systems:
        print(f"--- {name}")
        print("  Matrix MARE iteration (from Sigma_0 = I; cap on trace "
              "1e13; max 20000 iterations):")
        mare[name] = {}
        for p in PROBE_GRID:
            r = mare_fixed_point_mat(C, p)
            mare[name][p] = r
            print(f"    p = {p:<7} {mare_state(r)}")
        print("  Monte Carlo probe (seed 7, 2000 trajectories, T = 1200):")
        probe[name] = {}
        for p in PROBE_GRID:
            r = mc_probe(C, p)
            probe[name][p] = r
            cps = r["checkpoints"]
            row = "  ".join(f"t={t}: {cps[t]:.5g}" for t in sorted(cps))
            print(f"    p = {p:<7} mean trace  {row}")
            print(f"    {'':<10} late-window mean trace "
                  f"{r['late_window_mean_trace']:.6g},  frac(trace > 1e6) "
                  f"at T: {r['frac_above_cap_final']:.3f}")
        print()

    cex, ctl = systems[0][0], systems[1][0]
    print("Checks (the contrast that decides the claim):")
    for p in (0.80, 0.85, 0.90):
        check(f"MARE: counterexample diverges at p = {p}",
              not mare[cex][p].converged)
        check(f"MARE: control converges at p = {p}",
              mare[ctl][p].converged,
              f"trace {mare[ctl][p].trace:.4f}")
    for p in (0.96, 0.99):
        check(f"MARE: both converge at p = {p}",
              mare[cex][p].converged and mare[ctl][p].converged,
              f"traces {mare[cex][p].trace:.4f} / {mare[ctl][p].trace:.4f}")
    check("MARE: counterexample has no fixed point at pc = 0.9375",
          not mare[cex][0.9375].converged)
    check("MARE: control has no fixed point at its pc = 0.75",
          not mare[ctl][0.75].converged)
    for p in (0.85, 0.90):
        ratio = probe[cex][p]["late_window_mean_trace"] / \
            probe[ctl][p]["late_window_mean_trace"]
        check(f"MC: late-window mean trace ratio cex/control > 20 "
              f"at p = {p}", ratio > 20.0, f"ratio {ratio:.4g}")
    for p in (0.96, 0.99):
        lc = probe[cex][p]["late_window_mean_trace"]
        lt = probe[ctl][p]["late_window_mean_trace"]
        last = probe[cex][p]["checkpoints"][1200]
        check(f"MC: counterexample settled at p = {p} "
              f"(late window within 2x of final mean, below MARE bound)",
              lc <= 2.0 * last and lc <= mare[cex][p].trace * 1.05,
              f"late {lc:.4f}, final {last:.4f}, MARE {mare[cex][p].trace:.4f}")
    print()

    if failures:
        print(f"HARNESS RESULT: {len(failures)} check(s) failed: "
              f"{failures} -- the published contrast was NOT reproduced; "
              f"see the setup note.")
        return 1
    print("HARNESS RESULT: the published contrast is reproduced by both "
          "lines of evidence.")
    print("Verdict: ESTABLISHED (within this harness's resolution) -- "
          "the counterexample diverges at p = 0.85 and 0.90, where the "
          "naive 3/4 formula says it is safe and where the control is "
          "bounded; both systems are bounded at 0.96 and 0.99; neither "
          "has a MARE fixed point at its published critical value.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
