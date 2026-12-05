"""Run the Censi (2009) Proposition 1 audit.

Instance: a = 2, C = 1, Q = R = 1 (the paper prints the formulas
only; a = 2 is arithmetic on them, giving gamma_c = 0.75 for
E[e^2] and gamma_c' = 0.50 for E|e|).  Prints the two critical
values, the deterministic MARE pattern on the MSE side (diverges
at gamma = 0.6, no fixed point at gamma = 0.75, converges at
gamma = 0.8), and the Monte Carlo of the actual error at
gamma = 0.6 -- between the two critical values -- where E|e|
settles and the E[e^2] sample average does not.  Exits nonzero if
any check fails.

Run from the repository root:

    python audits/run_censi2009.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.censi2009 import (
    MC_NTRAJ, MC_T, PUBLISHED, gamma_c_abs, gamma_c_mse, mare_fixed_point,
    mc_error_run,
)

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def main():
    print("Censi (2009), Proposition 1 -- audit")
    print("Instance a = 2, C = 1, Q = R = 1 (a = 2 is arithmetic on "
          "the printed formulas;")
    print("Proposition 1 itself prints no numeric instance).")
    print()
    print("The two critical values:")
    gc = gamma_c_mse(2.0)
    ga = gamma_c_abs(2.0)
    check("gamma_c  (E[e^2]) = 1 - 1/a^2 = 0.75",
          abs(gc - PUBLISHED["gamma_c_at_2"]) <= 1e-12, f"{gc:.12f}")
    check("gamma_c' (E|e|)   = 1 - 1/|a| = 0.50",
          abs(ga - PUBLISHED["gamma_c_abs_at_2"]) <= 1e-12, f"{ga:.12f}")
    check("gamma_c' < gamma_c: the interval (0.50, 0.75] is nonempty",
          ga < gc)
    print()

    print("MSE side -- MARE fixed point (a = 2, Q = R = 1; iterated "
          "from 0, cap 1e12):")
    mare = {}
    for gamma in (0.6, 0.75, 0.8):
        r = mare_fixed_point(gamma)
        mare[gamma] = r
        if r.converged:
            state = f"P_mare = {r.value:.6f} ({r.iterations} iters, " \
                    f"residual {r.residual:.2g})"
        elif r.exceeded_cap:
            state = f"diverged: exceeded cap at iteration {r.iterations}"
        else:
            state = f"no convergence in {r.iterations} iterations " \
                    f"(iterate still growing, at {r.value:.6g})"
        print(f"  gamma = {gamma:<5} {state}")
    check("MARE diverges at gamma = 0.6 (< gamma_c)",
          mare[0.6].exceeded_cap)
    check("MARE has no fixed point at gamma = gamma_c = 0.75",
          not mare[0.75].converged)
    check("MARE converges at gamma = 0.8 (> gamma_c)",
          mare[0.8].converged)
    print()

    print(f"Error Monte Carlo at gamma = 0.6, between the critical "
          f"values (ntraj = {MC_NTRAJ},")
    print("  error recursion simulated directly; the plant state is "
          "never formed):")
    runs = {}
    for seed in (20241205, 7):
        runs[seed] = mc_error_run(0.6, seed=seed)
        r = runs[seed]
        print(f"  seed {seed}: E|e| late {r['mean_abs_late']:.3f}, "
              f"last quarter {r['mean_abs_last_quarter']:.3f}; "
              f"E[e^2] late {r['mean_sq_late']:.6g}, "
              f"last quarter {r['mean_sq_last_quarter']:.6g}")
    a1 = runs[20241205]["mean_abs_late"]
    a2 = runs[7]["mean_abs_late"]
    check("E|e| at gamma = 0.6 settles: seeds agree within 20%",
          abs(a1 - a2) <= 0.20 * max(a1, a2), f"{a1:.3f} vs {a2:.3f}")
    s1 = runs[20241205]["mean_sq_late"]
    s2 = runs[7]["mean_sq_late"]
    check("E[e^2] at gamma = 0.6 does not settle: seeds differ by "
          "> 3x", max(s1, s2) > 3.0 * min(s1, s2),
          f"{s1:.6g} vs {s2:.6g} (the instability is the signature "
          f"of an infinite second moment)")
    ctrl = mc_error_run(0.9, seed=20241205)
    print(f"  control gamma = 0.9 (above both critical values): "
          f"E|e| late {ctrl['mean_abs_late']:.3f}, "
          f"E[e^2] late {ctrl['mean_sq_late']:.3f}")
    check("control: E[e^2] at gamma = 0.9 is > 50x below the "
          "gamma = 0.6 sample values",
          ctrl["mean_sq_late"] * 50.0 < min(s1, s2),
          f"{ctrl['mean_sq_late']:.3f} vs {min(s1, s2):.6g}")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
