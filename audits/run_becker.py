"""Run the kalmanfilter.net Example 6 (Becker) audit.

Re-runs the page's scalar Kalman filter (constant dynamics,
q = 0.0001, r = 0.01, p(0,0) = 10000, the page's printed
measurement sequence) and compares the five headline values the
page prints -- K_1, K_2, K_10, p(10,10), x_hat(10,10) -- at
tolerances reflecting the page's own display rounding, which the
checks state explicitly.  Exits nonzero if any check fails.

Run from the repository root:

    python audits/run_becker.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.becker_example6 import MEASUREMENTS, PUBLISHED, run_filter

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def main():
    print("kalmanfilter.net Example 6 (Becker, constant temperature) "
          "-- audit")
    print("Scalar KF, q = 0.0001, r = 0.01, x_hat(0,0) = 60, "
          "p(0,0) = 10000; measurements")
    print(f"as printed on the page: {MEASUREMENTS}")
    print()
    rows = run_filter()
    print("  step-by-step (exact recursion):")
    for row in rows:
        print(f"  k = {row['k']:>2}: K = {row['K']:.6f}, "
              f"x_hat = {row['x']:.4f}, p = {row['p']:.6f}")
    print()
    print("Headline values, published (page) vs computed (exact "
          "recursion):")
    r1, r2, r10 = rows[0], rows[1], rows[9]
    check("K_1 = 0.999999",
          abs(r1["K"] - PUBLISHED["K1"]) < 1e-6,
          f"computed {r1['K']:.8f}")
    check("K_2 = 0.5 at the page's displayed precision (2 decimals)",
          round(r2["K"], 2) == PUBLISHED["K2"]
          and abs(r2["K"] - PUBLISHED["K2"]) < 3e-3,
          f"computed {r2['K']:.6f} -- the page displays 0.5; the "
          f"exact value is 0.5025")
    check("K_10 = 0.1265",
          abs(r10["K"] - PUBLISHED["K10"]) < 1e-4,
          f"computed {r10['K']:.6f}")
    check("p(10,10) = 0.0013 (exact value rounds to it)",
          abs(r10["p"] - PUBLISHED["p10"]) < 1e-4,
          f"computed {r10['p']:.6f}")
    check("x_hat(10,10) = 49.999 within 1e-3",
          abs(r10["x"] - PUBLISHED["x10"]) < 1e-3,
          f"computed {r10['x']:.4f} (diff "
          f"{abs(r10['x'] - PUBLISHED['x10']):.1e}); the page's own "
          f"rounded intermediate chain gives 49.9987 -> 49.999")
    check("gains and uncertainties decrease monotonically (constant "
          "dynamics)", all(rows[i]["K"] > rows[i + 1]["K"]
                            and rows[i]["p"] > rows[i + 1]["p"]
                            for i in range(9)))
    check("estimate converges to the measured constant (50 deg C)",
          abs(r10["x"] - 50.0) < 0.01, f"x_hat_10 = {r10['x']:.4f}")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match at the stated tolerances.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
