"""Run the Crouse (2023) process-noise scale-factor audit.

Computes both cost functions of ``audits/crouse2023.py`` (the
asymptotic constant-acceleration MSE and the trajectory-peak MSE
on the Section VII-A sinusoid), classifies the failure set of
each at tolerances 300 / 350 / 400 / 800, and runs the brief's
verification checks: two-route agreement for the asymptotic cost,
the Riccati fixed point behind the gain, the q -> 0 and
q -> infinity limits, the qualitative Fig. 2b ordering (the four
Crouse gain variants against the connecting-the-dots line and
against Sudano's gain), and a Monte Carlo spot check of the
trajectory cost.  Writes every computed number to
``audits/crouse2023_results.json``.  Exits nonzero if any check
fails.

Run from the repository root:

    python audits/run_crouse2023.py
"""

import json
import os
import sys

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audits.crouse2023 import (
    F_MAT, H_MAT, PUBLISHED, R_MEAS, asymptotic_mse,
    asymptotic_mse_iterated, closed_loop, curve_minimum, failure_set,
    noise_covariance, posterior_covariance, steady_state_gain,
    sudano_candidate_roots, sudano_gain, trajectory_inputs,
    trajectory_mse_curve, trajectory_peak_cost,
)

RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "crouse2023_results.json")
TOLERANCES = PUBLISHED["tolerances"]

failures = []
checks = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<58} {detail}")
    checks.append({"name": name, "pass": bool(ok), "detail": detail})
    if not ok:
        failures.append(name)


_cache = {}


def cached(fn):
    def wrapped(q):
        key = (fn.__name__, float(q))
        if key not in _cache:
            _cache[key] = fn(float(q))
        return _cache[key]
    return wrapped


asym = cached(asymptotic_mse)
traj = cached(trajectory_peak_cost)


def classify(cost, label):
    out = {}
    for tol in TOLERANCES:
        fs = failure_set(cost, tol)
        out[str(int(tol))] = fs
        edges = ", ".join(f"{e:.4f}" for e in fs["edges"]) or "none"
        print(f"  tol {int(tol):>4}: {fs['shape']:<14} edges: {edges}")
    return out


def mc_peak_check(q, trials=20000, seed=20261222):
    """Monte Carlo estimate of the trajectory MSE curve at the
    analytic peak step, for the gain W(q).  The initial error is
    drawn from the no-maneuver steady covariance, matching the
    analytic initialisation."""
    rng = np.random.default_rng(seed)
    W = steady_state_gain(q)
    A, B = closed_loop(W)
    M0 = noise_covariance(W)
    L = np.linalg.cholesky(M0 + 1e-12 * np.eye(2))
    errs = (L @ rng.standard_normal((2, trials))).T
    curve = trajectory_mse_curve(W)
    k_peak = int(np.argmax(curve))
    inputs = trajectory_inputs()
    sums = float(np.sum(errs[:, 0] ** 2))
    sqs = float(np.sum(errs[:, 0] ** 4))
    for k in range(k_peak):
        w = rng.standard_normal(trials) * np.sqrt(R_MEAS)
        errs = errs @ A.T - (B @ inputs[k]) + np.outer(w, W)
        e2 = errs[:, 0] ** 2
        sums, sqs = float(np.sum(e2)), float(np.sum(e2 ** 2))
    mean = sums / trials
    se = float(np.sqrt(max(sqs / trials - mean ** 2, 0.0) / trials))
    return {"q": float(q), "peak_step": k_peak,
            "analytic": float(curve[k_peak]), "mc": float(mean),
            "mc_se": se,
            "rel_diff": float(abs(mean - curve[k_peak]) / curve[k_peak]),
            "z": float(abs(mean - curve[k_peak]) / se) if se > 0 else 0.0}


def main():
    results = {"parameters": PUBLISHED}
    print("Crouse (2023), mismatched-filter MSE and process-noise "
          "scale factor q -- audit")
    print("DCWNA, T = 1, R = 400, worst-case constant acceleration "
          "9.8; sinusoid rho = 9.8, omega = 1, 200 steps")
    print()

    print("Verification: gain machinery")
    worst_resid = 0.0
    worst_gdiff = 0.0
    for q in [0.1, 10.0, 346.2, 1e5]:
        P = posterior_covariance(q)
        Q = q * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]])
        G = F_MAT @ P @ F_MAT.T @ H_MAT.T + Q @ H_MAT.T
        S = float((H_MAT @ F_MAT @ P @ F_MAT.T @ H_MAT.T
                   + H_MAT @ Q @ H_MAT.T)[0, 0]) + R_MEAS
        rhs = F_MAT @ P @ F_MAT.T + Q - G @ G.T / S
        worst_resid = max(worst_resid,
                          float(np.max(np.abs(rhs - P))) / max(1.0, float(np.max(np.abs(P)))))
        # Eq. (31) gain vs the prior-form gain.
        W31 = (P @ H_MAT.T).flatten() / R_MEAS
        worst_gdiff = max(worst_gdiff,
                          float(np.max(np.abs(W31 - steady_state_gain(q)))))
    check("posterior Riccati (Eq. 30) fixed point, relative residual",
          worst_resid < 1e-9, f"max {worst_resid:.2e}")
    check("Eq. (31) gain agrees with the prior-form gain",
          worst_gdiff < 1e-9, f"max abs diff {worst_gdiff:.2e}")
    print()

    print("Verification: two-route agreement, asymptotic cost")
    q_star_a, min_a = curve_minimum(asym)
    worst = 0.0
    for q in [10.0, 100.0, q_star_a, 1000.0]:
        v1, v2 = asymptotic_mse(q), asymptotic_mse_iterated(q)
        worst = max(worst, abs(v1 - v2) / v1)
    check("Sylvester (Eq. 28) vs iterated recursions (20)+(26)",
          worst < 1e-9, f"max rel diff {worst:.2e} at q in "
          f"{{10, 100, {q_star_a:.1f}, 1000}}")
    print()

    print("Verification: limits of the asymptotic cost")
    m_small = asymptotic_mse(1e-9)
    m_6 = asymptotic_mse(1e6)
    m_9 = asymptotic_mse(1e9)
    check("q -> 0: bias-dominated blow-up", m_small > 1e6,
          f"MSE(1e-9) = {m_small:.3e}")
    check("q -> infinity: MSE approaches R = 400 from below",
          0.0 < R_MEAS - m_9 < 0.01 and m_9 > m_6,
          f"MSE(1e6) = {m_6:.4f}, MSE(1e9) = {m_9:.4f}")
    results["asymptotic"] = {
        "minimum": min_a, "argmin_q": q_star_a,
        "limits": {"mse_q_1e-9": m_small, "mse_q_1e6": m_6,
                   "mse_q_1e9": m_9},
    }
    print()

    print(f"Asymptotic cost: minimum {min_a:.4f} at q = {q_star_a:.4f}")
    results["asymptotic"]["failure_sets"] = classify(asym, "asym")
    print()

    q_star_t, min_t = curve_minimum(traj)
    print(f"Trajectory-peak cost: minimum {min_t:.4f} at q = "
          f"{q_star_t:.4f}")
    results["trajectory"] = {"minimum": min_t, "argmin_q": q_star_t,
                             "cost_q_1e6": traj(1e6)}
    results["trajectory"]["failure_sets"] = classify(traj, "traj")
    curve_star = trajectory_mse_curve(steady_state_gain(q_star_t))
    results["trajectory"]["peak_step_at_argmin"] = int(np.argmax(curve_star))
    print()

    print("Verification: Fig. 2b qualitative ordering")
    # The four Crouse gain variants, evaluated on the trajectory.
    fs400 = results["asymptotic"]["failure_sets"]["400"]
    q_eq_asym = fs400["edges"][0]
    fs400t = results["trajectory"]["failure_sets"]["400"]
    q_eq_traj = fs400t["edges"][0]
    variants = {
        "trajectory min-peak gain": steady_state_gain(q_star_t),
        "trajectory peak=R gain": steady_state_gain(q_eq_traj),
        "max-accel min-MSE gain": steady_state_gain(q_star_a),
        "max-accel MSE=R gain": steady_state_gain(q_eq_asym),
    }
    stats = {}
    for name, W in variants.items():
        rmse = np.sqrt(trajectory_mse_curve(W))
        stats[name] = {"gain": [float(W[0]), float(W[1])],
                       "peak_rmse": float(rmse.max()),
                       "mean_rmse": float(rmse.mean()),
                       "frac_steps_above_dots": float(np.mean(rmse > 20.0))}
        s = stats[name]
        print(f"  {name:<26} peak RMSE {s['peak_rmse']:7.3f}, "
              f"mean RMSE {s['mean_rmse']:7.3f}")
    check("all four Crouse variants at or below the dots line "
          "(peak RMSE <= 20)",
          all(s["peak_rmse"] <= 20.0 + 1e-6 for s in stats.values()))
    check("all four Crouse variants beat the dots line on average "
          "(mean RMSE < 20)",
          all(s["mean_rmse"] < 20.0 for s in stats.values()))
    near = abs(stats["max-accel min-MSE gain"]["peak_rmse"]
               - stats["trajectory min-peak gain"]["peak_rmse"]) \
        / stats["trajectory min-peak gain"]["peak_rmse"]
    check("max-accel min-MSE peak RMSE within 10% of the "
          "trajectory-optimal one ('nearly identical')",
          near < 0.10, f"relative gap {near:.3f}")
    cand = []
    for a_c, b_c in sudano_candidate_roots():
        r_c = np.sqrt(trajectory_mse_curve(np.array([a_c, b_c / 1.0])))
        cand.append({"alpha": float(a_c), "beta": float(b_c),
                     "peak_rmse": float(r_c.max()),
                     "mean_rmse": float(r_c.mean())})
        print(f"  Sudano candidate root alpha {a_c:.4f}, beta "
              f"{b_c:.4f}: peak RMSE {r_c.max():.3f}, mean RMSE "
              f"{r_c.mean():.3f}")
    check("exactly one Sudano candidate root matches the paper's "
          "Fig. 2b description (peak RMSE in (20, 50))",
          sum(20.0 < c["peak_rmse"] < 50.0 for c in cand) == 1,
          f"{len(cand)} candidate roots")
    alpha, beta, W_sud = sudano_gain()
    rmse_sud = np.sqrt(trajectory_mse_curve(W_sud))
    sud = {"alpha": float(alpha), "beta": float(beta),
           "gain": [float(W_sud[0]), float(W_sud[1])],
           "peak_rmse": float(rmse_sud.max()),
           "mean_rmse": float(rmse_sud.mean()),
           "frac_steps_above_dots": float(np.mean(rmse_sud > 20.0)),
           "candidate_roots": cand}
    print(f"  Sudano gain used (alpha {alpha:.4f}, beta {beta:.4f}): "
          f"peak RMSE {sud['peak_rmse']:.3f}, mean RMSE "
          f"{sud['mean_rmse']:.3f}, above dots "
          f"{sud['frac_steps_above_dots']:.1%} of steps")
    check("Sudano's gain is generally worse than connecting the "
          "dots (mean and peak RMSE > 20)",
          sud["mean_rmse"] > 20.0 and sud["peak_rmse"] > 20.0)
    results["fig2b"] = {"variants": stats, "sudano": sud,
                        "q_mse_eq_r_asymptotic": q_eq_asym,
                        "q_peak_eq_r_trajectory": q_eq_traj}
    print()

    print("Verification: Monte Carlo spot check, trajectory cost")
    mc = [mc_peak_check(q) for q in [3.0, q_eq_traj, q_star_t]]
    for m in mc:
        print(f"  q = {m['q']:9.3f}: analytic {m['analytic']:9.3f} "
              f"at step {m['peak_step']}, MC {m['mc']:9.3f} "
              f"+- {m['mc_se']:.3f} (rel diff {m['rel_diff']:.4f}, "
              f"z = {m['z']:.2f})")
    check("MC agrees with the analytic trajectory MSE at the "
          "peak step (z < 3 and rel diff < 2%)",
          all(m["z"] < 3.0 and m["rel_diff"] < 0.02 for m in mc))
    results["monte_carlo"] = mc
    print()

    results["checks"] = checks
    with open(RESULTS_PATH, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_PATH}")
    print()
    if failures:
        print(f"AUDIT FAILED: {len(failures)} check(s) failed: {failures}")
        return 1
    print("AUDIT PASSED: all checks match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
