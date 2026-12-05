"""Run the Sinopoli et al. (2004) scalar-case audit.

Prints published-vs-computed checks (the critical value lam_c = 0.36),
the MARE fixed-point table, Monte Carlo of the true random recursion,
and the classification edges lam*(R2) computed from the MARE curve.
Exits nonzero if any check fails.

Checks encoded here: lam_c exact (to 1e-12); MARE diverges at
lam = 0.30 (exceeds cap) and does not converge at lam = lam_c = 0.36;
MARE fixed points at lam = 0.37, 0.40, 0.50, 0.70, 0.90, 0.99 are
finite and strictly decreasing in lam; the closed-form edge
lam*(R2) reproduces R2 when fed back into the MARE solve (for
R2 = 50, 200, 1000); Monte Carlo at lam = 0.70 is stable across two
seeds (within 2%) and below the MARE bound (within 5% slack).

Run from the repository root:

    python audits/run_sinopoli2004.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.sinopoli2004 import (
    MC_NTRAJ, MC_T, PUBLISHED, critical_value, edge_lambda, mare_fixed_point,
    mc_run,
)

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    if not ok:
        failures.append(name)


def main():
    lam_c_pub = PUBLISHED["lam_c"]
    lam_c = critical_value()

    print("Sinopoli et al. (2004), Section IV scalar case -- audit")
    print("A = -1.25, C = 1, Q = 1, R = 2.5;  h(x) = 1.5625 x + 1")
    print("(lam_arr below is the arrival probability; not the OU lam "
          "of kfclass.)")
    print()
    print("Published vs computed:")
    check("lam_c = 1 - 1/1.25^2 (Thm 3 bound, exact in scalar case)",
          abs(lam_c - lam_c_pub) <= 1e-12,
          f"published {lam_c_pub}, computed {lam_c:.12f}")
    print()

    print("MARE fixed point P_mare(lam) -- the paper's deterministic "
          "upper bound on lim E[P]")
    print("  (iterated from x0 = 0; cap 1e12; max 200000 iterations)")
    mare = {}
    for lam in (0.30, 0.36, 0.37, 0.40, 0.50, 0.70, 0.90, 0.99):
        r = mare_fixed_point(lam)
        mare[lam] = r
        if r.converged:
            state = f"P_mare = {r.value:12.6f}  ({r.iterations} iters, " \
                    f"residual {r.residual:.2g})"
        elif r.exceeded_cap:
            state = f"diverged: exceeded cap {r.cap:g} at iteration " \
                    f"{r.iterations}"
        else:
            state = f"no convergence in {r.iterations} iterations " \
                    f"(iterate still growing, at {r.value:.6g})"
        print(f"  lam = {lam:<5} {state}")
    check("MARE diverges at lam = 0.30 (< lam_c)", mare[0.30].exceeded_cap)
    check("MARE has no fixed point at lam = lam_c = 0.36",
          not mare[0.36].converged)
    finite_lams = [0.37, 0.40, 0.50, 0.70, 0.90, 0.99]
    check("MARE fixed points finite for lam in {0.37,...,0.99}",
          all(mare[l].converged for l in finite_lams))
    vals = [mare[l].value for l in finite_lams]
    check("P_mare strictly decreasing in lam",
          all(a > b for a, b in zip(vals, vals[1:])),
          " > ".join(f"{v:.4g}" for v in vals))
    check("P_mare(0.37) is large (> 100)", mare[0.37].value > 100.0,
          f"{mare[0.37].value:.4f}")
    print()

    print(f"Monte Carlo of the random recursion (ntraj = {MC_NTRAJ}, "
          f"T = {MC_T}, P_0 = 1, seed 20241204)")
    print("  At/below lam_c the true mean is infinite: the sample mean "
          "is dominated by rare long")
    print("  drop runs and fluctuates between checkpoints -- that "
          "instability is the expected signature.")
    mc = {}
    for lam in (0.30, 0.36, 0.40, 0.50, 0.70):
        mc[lam] = mc_run(lam)
        cps = mc[lam]["checkpoints"]
        row = "  ".join(
            f"t={t}: mean {cps[t]['mean']:.6g}, max {cps[t]['max']:.4g}"
            for t in sorted(cps))
        print(f"  lam = {lam:<5} {row}")
        print(f"  {'':<10} late-window mean {mc[lam]['late_window_mean']:.6g}")
    mc70_b = mc_run(0.70, seed=999)
    m70a = mc[0.70]["checkpoints"][MC_T]["mean"]
    m70b = mc70_b["checkpoints"][MC_T]["mean"]
    check("MC mean at lam = 0.70 stable across seeds (within 2%)",
          abs(m70a - m70b) <= 0.02 * max(m70a, m70b),
          f"seed 20241204: {m70a:.4f}, seed 999: {m70b:.4f}")
    check("MC mean at lam = 0.70 below MARE bound (5% slack)",
          m70a <= mare[0.70].value * 1.05,
          f"MC {m70a:.4f} vs P_mare {mare[0.70].value:.4f}")
    check("MC mean at lam = 0.50 below MARE bound (5% slack)",
          mc[0.50]["checkpoints"][MC_T]["mean"] <= mare[0.50].value * 1.05,
          f"MC {mc[0.50]['checkpoints'][MC_T]['mean']:.4f} vs "
          f"P_mare {mare[0.50].value:.4f}")
    check("MC mean at lam = 0.30 dwarfs lam = 0.70 (> 10x)",
          mc[0.30]["checkpoints"][MC_T]["mean"] > 10.0 * m70a,
          f"{mc[0.30]['checkpoints'][MC_T]['mean']:.4g} vs {m70a:.4f}")
    print()

    print("Classification edges lam*(R2) from the MARE curve "
          "(failure set {lam : P_mare(lam) > R2} is the lower ray "
          "lam < lam*)")
    for R2 in (10.0, 50.0, 200.0, 1000.0):
        lam_star = edge_lambda(R2)
        back = mare_fixed_point(lam_star)
        back_val = back.value if back.converged else float("nan")
        print(f"  R2 = {R2:<7} lam* = {lam_star:.6f}   "
              f"P_mare(lam*) = {back_val:.4f} (check vs R2)")
        check(f"edge check: P_mare(lam*({R2:g})) = {R2:g}",
              back.converged and abs(back_val - R2) <= 0.005 * R2,
              f"lam* = {lam_star:.6f}")
    check("edges decrease to lam_c as R2 grows",
          edge_lambda(50.0) > edge_lambda(200.0) > edge_lambda(1000.0)
          > lam_c,
          f"{edge_lambda(50.0):.6f} > {edge_lambda(200.0):.6f} > "
          f"{edge_lambda(1000.0):.6f} > {lam_c}")
    print()

    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
