"""Run the Saho (2016) alpha-beta audit.

Prints published-vs-computed checks: the Benedict-Bordner and
Kalata gain relations (including the printed-precision values at
alpha = 0.5), the stability region of Eq. (7), the derived
predicted-error variance index sigma_p^2 / B (checked against an
independent discrete-Lyapunov solution of the paper's error
system), and the design example -- minimising J at a_d = 0.3
reproduces the paper's printed beta = 0.417 and lands on the
paper's minimum-variance curve.  Exits nonzero if any check fails.

Run from the repository root:

    python audits/run_saho2016.py
"""

import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.saho2016 import (
    PUBLISHED, benedict_bordner_beta, in_stability_region, kalata_beta,
    mv_alpha, optimal_gains, performance_index, sigma_p2_over_B,
)

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def sigma_p2_lyapunov(alpha, beta):
    """Independent ground truth: steady-state predicted-position
    error variance from the error system of Saho's Eqs. (1)-(3),
    via the discrete Lyapunov equation (B = 1, T = 1)."""
    a, b = alpha, beta
    M = np.array([[(1 - a), (1 - a)], [-b, 1 - b]])
    gvec = np.array([a, b])
    Sigma = solve_discrete_lyapunov(M, np.outer(gvec, gvec))
    c = np.array([1.0, 1.0])
    return float(c @ Sigma @ c)


def main():
    print("Saho (2016), alpha-beta filter design -- audit")
    print("Gain relations, stability region (Eq. (7)), variance "
          "index (Eq. (5)),")
    print("design objective J (Eq. (6)) and the printed design "
          "value beta = 0.417 at a_d = 0.3.")
    print()

    print("Gain relations at alpha = 0.5:")
    bb = benedict_bordner_beta(0.5)
    ka = kalata_beta(0.5)
    check("Benedict-Bordner beta(0.5) = 1/6 = 0.166667",
          abs(bb - 1.0 / 6.0) <= 1e-9, f"{bb:.6f}")
    check("Kalata beta(0.5) = 0.171573",
          abs(ka - 0.171573) <= 1e-5, f"{ka:.6f}")
    print()

    print("Stability region: both printed relations stay inside "
          "0 < beta < 4 - 2 alpha")
    worst = []
    for alpha in np.linspace(0.02, 0.98, 49):
        for beta in (benedict_bordner_beta(alpha), kalata_beta(alpha)):
            if not in_stability_region(alpha, beta):
                worst.append((alpha, beta))
    check("BBR and Kalata inside the region for alpha in (0, 1)",
          not worst, "49-point grid" if not worst else str(worst[:3]))
    print()

    print("Variance index sigma_p^2 / B (closed form vs Lyapunov "
          "solution of Eqs. (1)-(3)):")
    ok = True
    for alpha, beta in [(0.5, float(ka)), (0.4371, 0.4164),
                        (0.3, 0.2), (0.8, 0.5), (0.2, 0.05)]:
        cf = sigma_p2_over_B(alpha, beta)
        ly = sigma_p2_lyapunov(alpha, beta)
        ok = ok and abs(cf - ly) <= 1e-9 * max(1.0, abs(ly))
        print(f"  alpha = {alpha:<7} beta = {beta:<9} closed form "
              f"{cf:.9f}, Lyapunov {ly:.9f}")
    check("closed form matches the Lyapunov solution", ok)
    print()

    print("Design example (paper's simulation section: B = 1, "
          "T = 1, a_c = 0.3 m/s^2):")
    a_d = PUBLISHED["a_d"]
    alpha, beta, J = optimal_gains(a_d)
    printed = PUBLISHED["beta_design_printed"]
    check("minimising J at a_d = 0.3 reproduces the printed "
          "beta = 0.417", abs(beta - printed) <= 2e-3,
          f"beta* = {beta:.4f} (printed {printed}, diff "
          f"{abs(beta - printed):.1e})")
    check("the minimiser lies on the paper's MV curve "
          "alpha = sqrt(beta) - beta/2",
          abs(alpha - float(mv_alpha(beta))) <= 1e-3,
          f"alpha* = {alpha:.4f}, MV curve gives "
          f"{float(mv_alpha(beta)):.4f}")
    print(f"  (J* = {J:.4f}; for scale, J at the Kalata gains for "
          f"alpha = 0.5 is "
          f"{performance_index(0.5, float(ka), a_d):.4f})")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
