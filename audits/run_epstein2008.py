"""Run the Epstein et al. (2008) Example 14 audit.

Prints published-vs-computed checks and the audit tables, and exits
nonzero if any check fails.  Tolerances: Pbar and X* are checked to
5e-4 (the paper prints 3-4 decimals); the h_k reference values
(3.067, 5.683, 10.105) are the values of h_k at the *published*
Pbar = 1.519, rounded to 3 decimals, and are also checked to 5e-4;
kmin/kmax are integers and are checked exactly.

Run from the repository root:

    python audits/run_epstein2008.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.epstein2008 import (
    PUBLISHED, critical_tolerances, dare_fixed_point, drops_to_exceed, g,
    gamma_required, h_iter, kmin_kmax, kmax_of_M, x_star,
)

TOL = 5e-4
M_PAPER = PUBLISHED["M"]

failures = []


def check(name, published, computed, tol=None):
    if tol is None:  # exact (integers)
        ok = published == computed
        shown_tol = "exact"
    else:
        ok = abs(published - computed) <= tol
        shown_tol = f"{tol:g}"
    print(f"  {name:<28} published/reference {published!r:<12} "
          f"computed {computed!r:<22} tol {shown_tol:<6} "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(name)


def main():
    fp = dare_fixed_point()
    Pbar = fp.value
    Pbar_pub = PUBLISHED["Pbar"]
    Xs = x_star(M_PAPER, 2)
    kmin, kmax = kmin_kmax(M_PAPER, Pbar)

    print("Epstein et al. (2008), Example 14 -- scalar audit")
    print("A = 1.3, C = 1, Q = 0.5, R = 1;  h(x) = 1.69 x + 0.5")
    print()
    print("Published vs computed:")
    check("Pbar (DARE fixed point)", Pbar_pub, Pbar, TOL)
    print(f"    (g iterated from x0 = {fp.start}: {fp.iterations} iterations, "
          f"residual |g(Pbar) - Pbar| = {fp.residual:.3g})")
    check("g(1.519) [3-decimal check]", 1.519, round(g(1.519), 3), TOL)
    # Reference h_k values are h_k at the published Pbar = 1.519.
    check("h(Pbar)   [ref, from 1.519]", 3.067, h_iter(Pbar_pub, 1), TOL)
    check("h_2(Pbar) [ref, from 1.519]", 5.683, h_iter(Pbar_pub, 2), TOL)
    check("h_3(Pbar) [ref, from 1.519]", 10.105, h_iter(Pbar_pub, 3), TOL)
    check("kmin at M = 6.25", PUBLISHED["kmin"], kmin)
    check("kmax at M = 6.25", PUBLISHED["kmax"], kmax)
    check("X* = x_star(6.25, 2)", PUBLISHED["X_star"], Xs, TOL)
    print(f"    (published-only, not recomputed: M_obs = {PUBLISHED['M_obs']} "
          f"for S = 1, p = 0)")
    print()

    print(f"Edge function drops_to_exceed(X, {M_PAPER}) "
          f"(consecutive drops to exceed the tolerance):")
    for label, X in [("Pbar (computed)", Pbar), ("1.6", 1.6),
                     ("X* (computed)", Xs), ("3.0", 3.0), ("6.25 = M", 6.25)]:
        print(f"  X = {label:<18} X = {X:<12.6f} drops = {drops_to_exceed(X, M_PAPER)}")
    print("  (At X = M the count is 1 -- which is why kmin is the edge at the")
    print("   largest drop-run start g(M), not at M; see the audit note.)")
    print()

    print("Tolerance sweep: kmax(M) = drops_to_exceed(Pbar, M)")
    print("Critical tolerances h_k(Pbar), where kmax steps: it is k + 1 "
          "just above h_k(Pbar) and k just below it:")
    for k, crit in critical_tolerances(Pbar, kmax_max=4):
        print(f"  k = {k}:  h_k(Pbar) = {crit:.6f}")
    for M in (2.0, 3.0, 4.0, 6.25, 8.0, 10.0, 12.0, 20.0):
        print(f"  M = {M:<6} kmax = {kmax_of_M(M, Pbar)}")
    print()

    print("Corollary 18 (i.i.d.): gamma_required(eps, k) = 1 - eps**(1/k), "
          "eps = 0.05")
    for k in (2, 3):
        print(f"  k = {k}:  gamma_required = {gamma_required(0.05, k):.4f}")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all published-vs-computed checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
