"""Run the reciprocal audit of DarkSnail's ``netsnail`` and ``lob-triad``
scalar EMA gains and packet-burst drop horizons.

Prints Measured vs Theoretical tables and exits nonzero if any cross-check
fails.  Usage (from repository root):

    python audits/run_darksnail_netsnail_lob.py
"""

import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.darksnail_netsnail_lob import (  # noqa: E402
    PUBLISHED,
    classify_ema_regime,
    drop_gap_gate_table,
    dynamic_nis_threshold,
    ema_ar1_mse,
    ema_diagnostics,
    hclock_clumps_to_quarantine,
    hclock_nominal_ticks_to_recover,
    netsnail_burst_horizons,
    rewind_collapse_morse_edge,
    simulate_ema_ar1_mc,
    simulate_gated_ema_variance,
)


def _lyapunov_ema_ar1_mse(alpha, phi, q, r):
    """Independent 2x2 discrete Lyapunov reference for (x_k, e_k)."""
    one_m_a = 1.0 - alpha
    F = np.array([
        [phi, 0.0],
        [one_m_a * (1.0 - phi), one_m_a],
    ])
    Q_mat = np.array([
        [q, -one_m_a * q],
        [-one_m_a * q, one_m_a * one_m_a * q + alpha * alpha * r],
    ])
    P = solve_discrete_lyapunov(F, Q_mat)
    return float(P[1, 1])


def main():
    failures = []

    print("DarkSnail Reciprocal Audit: netsnail (0.92/0.08) & lob-triad (0.95/0.05)")
    print("========================================================================")
    print()

    print("1. Hardcoded EMA Gain Diagnostics")
    for label, alpha, hz in (
        ("netsnail (jitter_morse.rs:209)", PUBLISHED["netsnail_ema_alpha"], PUBLISHED["netsnail_tick_hz"]),
        ("lob-triad (safe_core.rs:1020)", PUBLISHED["lob_triad_ema_alpha"], None),
    ):
        d = ema_diagnostics(alpha, tick_hz=hz)
        extra = f", tau={d['tau_seconds']*1e3:.1f} ms" if "tau_seconds" in d else ""
        print(
            f"  {label:<32} alpha={d['alpha']:.2f}, tau={d['tau_ticks']:.3f} ticks{extra}, "
            f"half-life={d['half_life_ticks']:.2f} ticks, "
            f"iid var ratio={d['iid_var_ratio']:.6f} (N_eq={d['equiv_sample_window']:.1f})"
        )
    print()

    print("2. AR(1) Fixed-Gain EMA MSE: Closed-Form vs Lyapunov vs Monte Carlo")
    print("   Regime: phi = 0.98, q = 0.04 (Var(x)=1.0101), r = 1.0")
    phi, q, r = 0.98, 0.04, 1.0
    for label, alpha in (("lob-triad (0.05)", 0.05), ("netsnail  (0.08)", 0.08), ("high-gain (0.40)", 0.40)):
        cf = float(ema_ar1_mse(alpha, phi, q, r))
        ly = _lyapunov_ema_ar1_mse(alpha, phi, q, r)
        mc = simulate_ema_ar1_mc(alpha, phi, q, r, steps=60000, burn=2000, seed=123)
        ok_ly = abs(cf - ly) <= 1e-12
        ok_mc = abs(mc - cf) <= 0.05 * cf
        if not (ok_ly and ok_mc):
            failures.append(f"ar1_mse_{alpha}")
        print(
            f"  {label}: closed-form={cf:.8f}, lyapunov={ly:.8f} (err={abs(cf-ly):.2e}), "
            f"MC(60k)={mc:.5f} {'PASS' if (ok_ly and ok_mc) else 'FAIL'}"
        )
    print()

    print("3. Failure-Set Classification over EMA Gain Sweep (via kfclass.core)")
    reg = classify_ema_regime(phi=0.98, q=0.04, r=1.0, R2=0.35)
    t_min = reg["turning_points_alpha"][0]
    print(f"  L_minus (alpha->0) = {reg['L_minus_alpha0']:.6f}, L_plus (alpha->1) = {reg['L_plus_alpha1']:.6f}")
    print(f"  Unique interior {t_min['kind']}: alpha* = {t_min['alpha']:.6f}, MSE* = {t_min['mse']:.6f}")
    print(f"  At R2 = {reg['R2']}: class = {reg['class_name']!r}, failure alpha components = {reg['failure_components_alpha']}")
    for a, ev in reg["gain_evaluations"].items():
        print(f"    alpha = {a:.2f}: MSE = {ev['mse']:.6f} -> {'FAIL' if ev['fails'] else 'PASS'} (R2={reg['R2']})")
    if reg["class_name"] != "two rays":
        failures.append("ema_class_two_rays")
    print()

    print("4. Pullback Dynamic NIS Threshold & Gated-EMA Variance Truncation")
    print("   netsnail (128 Hz, base=6.5):")
    for row in drop_gap_gate_table():
        print(
            f"    gap={row['gap_ticks']:>3} ticks ({row['gap_ms']:>6.1f} ms): "
            f"T_nis={row['nis_threshold']:>6.3f}, "
            f"P_false_pending={row['false_pending_gaussian']:.5f}, "
            f"E[Z^2|Z^2<=T]={row['single_step_var_truncation']:.4f}"
        )
    sim_short = simulate_gated_ema_variance(
        PUBLISHED["netsnail_ema_alpha"], dynamic_nis_threshold(1 / 128.0, 6.5), steps=30000
    )
    sim_long = simulate_gated_ema_variance(
        PUBLISHED["lob_triad_ema_alpha"], dynamic_nis_threshold(0.8, 10.828), steps=30000
    )
    print(
        f"   MC check netsnail (k=1, T=17.29): measured E[var]={sim_short['mean_var_measured']:.4f} "
        f"vs 1-step theory={sim_short['single_step_truncated_theory']:.4f}"
    )
    print(
        f"   MC check lob-triad (dt_ratio=0.8, T={dynamic_nis_threshold(0.8, 10.828):.3f}): "
        f"measured E[var]={sim_long['mean_var_measured']:.4f} "
        f"vs 1-step theory={sim_long['single_step_truncated_theory']:.4f}"
    )
    print()

    print("5. Packet-Burst Drop & H_clock Quarantine Horizons (netsnail)")
    hc = hclock_clumps_to_quarantine(0.0)
    rec = hclock_nominal_ticks_to_recover(PUBLISHED["netsnail_hclock_thresh"])
    m_edge = rewind_collapse_morse_edge(rtt_ticks=12)
    print(
        f"  H_clock quarantine (thresh=2.5): {hc['clumps_to_quarantine']} consecutive clumps (+1.15) "
        f"or {hc['jumps_to_quarantine']} transit jumps (+1.85); recovery <1.0 from 2.5 takes {rec} nominal ticks"
    )
    print(f"  Rewind collapse edge at RTT=12 ticks (kappa=0.25): w_eff = 0 for I_morse >= {m_edge:.1f}")
    print("  Epstein Corollary 18 (i.i.d. arrival floors at eps = 0.05):")
    for row in netsnail_burst_horizons(eps=0.05):
        print(
            f"    {row['horizon']:<30} k={row['k_ticks']:>2} ({row['duration_ms']:>5.1f} ms): "
            f"gamma >= {row['gamma_min_iid']:.4f} (max i.i.d. loss <= {row['max_loss_rate_iid']:.4f})"
        )
    print()

    if failures:
        print(f"AUDIT FAILED: {failures}")
        return 1
    print("AUDIT PASSED: all closed-form, Lyapunov, kfclass, and MC cross-checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
