"""Run the Schenato et al. (2007) critical-bounds audit.

Prints published-vs-computed checks: the Theorem 5.3 / Lemma 5.4
bounds ``p_min`` and ``p_max``, the Section VI scalar example
(``|A| = 1.1``, printed critical probability 0.173), and the bracket
for the Mo & Sinopoli (2008) system (unstable eigenvalues 2, -2),
whose upper end is the critical value established in that audit.
Exits nonzero if any check fails.

Run from the repository root:

    python audits/run_schenato2007.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.mo_sinopoli2008 import PUBLISHED as MO_PUBLISHED
from audits.schenato2007 import PUBLISHED, critical_bounds, p_max, p_min

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def main():
    print("Schenato et al. (2007), Theorem 5.3 / Lemma 5.4 bounds -- audit")
    print("p_min = 1 - 1/max|mu_i|^2,  p_max = 1 - 1/prod|mu_i|^2 "
          "over unstable eigenvalues")
    print()

    print("Section VI scalar example (|A| = 1.1):")
    lo, hi = critical_bounds([1.1])
    printed = PUBLISHED["scalar_nu_c_printed"]
    check("scalar case: p_min == p_max (single unstable eigenvalue)",
          lo == hi, f"both {lo:.12f}")
    check("formula value 1 - 1/1.21",
          abs(lo - (1.0 - 1.0 / 1.21)) <= 1e-12, f"{lo:.12f}")
    check("printed 0.173 is the formula value truncated to 3 decimals",
          int(lo * 1000) / 1000 == printed and abs(lo - printed) < 1e-3,
          f"computed {lo:.6f}, printed {printed} "
          f"(diff {abs(lo - printed):.2e}; ordinary rounding would "
          f"give 0.174)")
    print()

    print("Mo & Sinopoli (2008) system (unstable eigenvalues 2, -2):")
    lo, hi = critical_bounds([2.0, -2.0])
    pc = MO_PUBLISHED["pc_counterexample"]
    check("p_min = 0.75 (the naive scalar bound)",
          abs(lo - 0.75) <= 1e-12, f"{lo:.12f}")
    check("p_max = 0.9375 = 15/16",
          abs(hi - 15.0 / 16.0) <= 1e-12, f"{hi:.12f}")
    check("p_max equals the Mo & Sinopoli published pc",
          abs(hi - pc) <= 1e-12,
          f"p_max {hi}, published pc {pc} (established in the "
          f"MO-SINOPOLI-2008 audit)")
    check("bracket is nontrivial: p_min < p_max", lo < hi)
    print()

    print("Sanity: one unstable eigenvalue among stable ones is the "
          "caller's filter;")
    print("the formulas themselves only see what they are given.")
    lo, hi = critical_bounds([1.25])
    check("Sinopoli et al. (2004) scalar A = -1.25: bounds collapse "
          "to 0.36", abs(lo - 0.36) <= 1e-12 and abs(hi - 0.36) <= 1e-12,
          f"[{lo:.6f}, {hi:.6f}]")
    lo, hi = critical_bounds([2.0])
    check("single eigenvalue |mu| = 2: bounds collapse to 0.75",
          abs(lo - 0.75) <= 1e-12 and abs(hi - 0.75) <= 1e-12)
    print()

    print("Published only (not reproduced, by design): the Section "
          "VII zero-input")
    print(f"  LQG control gain magnitude |Lz| = "
          f"{PUBLISHED['Lz_magnitude_published_only']} at A = 1.2, "
          f"control arrival 0.5 -- an LQG")
    print("  control gain from the paper's Eq. (37); this harness is "
          "estimation-only.")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
