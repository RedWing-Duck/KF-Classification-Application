"""Run the ControlSystems.jl alpha-beta(-gamma) audit.

Compares the page's printed worked examples against the page's
own documented formulas: the Kalata default beta (imported from
the Saho audit, not duplicated), the default
gamma = beta^2 / (2 alpha), and the critically damped designs.
Exits nonzero if any check fails.

Run from the repository root:

    python audits/run_controlsystems.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.controlsystems_jl import (
    PUBLISHED, critically_damped_ab, critically_damped_abg, gamma_default,
    kalata_beta,
)

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def main():
    print("ControlSystems.jl alpha_beta / alpha_beta_gamma "
          "documentation -- audit")
    print("Formulas as documented on the synthesis page; printed "
          "examples compared")
    print("at the page's own displayed precision (4 decimals).")
    print()

    print("Default gains at alpha = 0.5 (page: beta ~ 0.1716, "
          "gamma ~ 0.0294):")
    beta = float(kalata_beta(0.5))
    gamma = gamma_default(0.5)
    check("Kalata beta(0.5) = 0.1716",
          abs(beta - PUBLISHED["beta_at_half"]) <= 5e-5,
          f"computed {beta:.6f}")
    check("gamma = beta^2/(2 alpha) = 0.0294",
          abs(gamma - PUBLISHED["gamma_at_half"]) <= 5e-5,
          f"computed {gamma:.6f}")
    print()

    print("Critically damped alpha-beta-gamma at s = 0.9 (page: "
          "0.271, 0.0285, 0.001):")
    a, b, g = critically_damped_abg(0.9)
    check("alpha = 1 - s^3 = 0.271",
          abs(a - PUBLISHED["cd_alpha"]) <= 5e-5, f"computed {a:.6f}")
    check("beta = (3/2)(1-s)^2(1+s) = 0.0285",
          abs(b - PUBLISHED["cd_beta"]) <= 5e-5, f"computed {b:.6f}")
    check("gamma = (1-s)^3 = 0.001",
          abs(g - PUBLISHED["cd_gamma"]) <= 5e-5, f"computed {g:.6f}")
    print()

    print("Kalata defaults at alpha = 0.271 (page: beta = 0.0427, "
          "gamma = 0.0034):")
    beta = float(kalata_beta(PUBLISHED["cd_alpha"]))
    gamma = gamma_default(PUBLISHED["cd_alpha"])
    check("beta = 0.0427",
          abs(beta - PUBLISHED["beta_default_at_cd_alpha"]) <= 5e-5,
          f"computed {beta:.6f}")
    check("gamma = 0.0034",
          abs(gamma - PUBLISHED["gamma_default_at_cd_alpha"]) <= 5e-5,
          f"computed {gamma:.6f}")
    print()

    print("Cross-checks:")
    a2, b2 = critically_damped_ab(0.9)
    check("critically damped alpha-beta at s = 0.9: alpha = 0.19, "
          "beta = 0.01", abs(a2 - 0.19) <= 1e-12
          and abs(b2 - 0.01) <= 1e-12, f"({a2:.4f}, {b2:.4f})")
    check("Kalata beta respects the page's condition "
          "0 < beta <= 2 - alpha for alpha <= 0.92",
          all(0.0 < float(kalata_beta(x)) <= 2.0 - x
              for x in [i / 100 for i in range(1, 93)]))
    b95 = float(kalata_beta(0.95))
    check("documented discrepancy: at alpha = 0.95 the Kalata "
          "default exceeds the", abs(b95 - 1.205573) <= 1e-6
          and b95 > 2.0 - 0.95,
          f"page's own stated bound (beta = {b95:.4f} > 2 - alpha "
          f"= 1.05); the crossover is at alpha = 4 sqrt(3) - 6 "
          f"= 0.9282 -- the page's default and its stated condition "
          f"disagree above it")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
