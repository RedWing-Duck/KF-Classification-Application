"""Reciprocal audit of DarkSnail's ``netsnail`` and ``lob-triad`` scalar EMA
gains and packet-burst drop horizons.

Source files audited (read directly from the sibling DarkSnail workspace;
no Rust code is vendored here):

1. ``netsnail/rust/netsnail_rs/src/jitter_morse.rs``:
   - Hardcoded EMA variance update (L208-209):
     ``jitter_var_ema = 0.92 * jitter_var_ema + 0.08 * clamp(diff^2, 0.05, 16.0)``
     (gain ``alpha = 0.08``, decay ``1 - alpha = 0.92``, tick rate 128 Hz,
     ``tau_ref = 128`` ticks = 1.0 s).
   - Acklam pullback dynamic NIS threshold (L141-144, L194):
     ``dt_ratio = clamp(max(dt_srv, 1) / 128, 0.001, 0.999)``,
     ``phi_inv = max(Phi^{-1}(1 - 0.5 * dt_ratio), 0.5)``,
     ``T_nis = 6.5 * phi_inv``.
   - ``H_clock`` burst-clumping quarantine (L152-160, L224-231):
     clump ``+1.15``, transit jump ``+1.85`` (excess >= 10 ticks), nominal
     decay ``* 0.88``, quarantine trigger ``>= 2.5`` -> 64 ticks (500 ms),
     rewind clamp ``w_eff = min(w_max, max(0, min(rtt + 4, w_max) - 0.25 * max(0, i_morse)))``
     with ``w_max = 32`` and 64-tick ``ack_mask_u64``.

2. ``lob-triad/rust/lob_triad_rs/src/safe_core.rs`` (``step_morse_gate``,
   L947-1023) and ``src/lib.rs`` (``MorseGateState::default``, L214-229):
   - Hardcoded EMA variance update (L1019-1020):
     ``variance = 0.95 * var_clamped + 0.05 * max(diff^2, 1e-12 * var_clamped)``
     (gain ``alpha = 0.05``, decay ``1 - alpha = 0.95``).
   - Acklam pullback dynamic NIS threshold (L1003-1006):
     ``chi2_threshold = 10.828`` (1-DOF chi^2 at p = 0.999),
     ``tau_ref_ns = 1_000_000_000`` (1.0 s),
     ``T_nis = chi2_threshold * max(Phi^{-1}(1 - 0.5 * dt_ratio), 0.5)``.

What this audit computes (Measured vs Theoretical, zero hype):

(a) Exact EMA time constants, half-lives, and variance smoothing ratios
    ``alpha / (2 - alpha)`` for ``alpha = 0.08`` (netsnail) and
    ``alpha = 0.05`` (lob-triad).
(b) Exact steady-state tracking MSE ``P_ee(alpha)`` of a fixed-gain scalar
    EMA ``x_hat_k = (1 - alpha) x_hat_{k-1} + alpha (x_k + v_k)`` on a
    stationary discrete AR(1) / sampled OU signal ``x_k = phi x_{k-1} + w_k``,
    derived in closed form and cross-checked against an independent discrete
    Lyapunov solver and Monte Carlo simulation; then reparameterised as
    ``alpha(theta) = theta / (1 + theta)`` on ``theta in (0, inf)`` and fed
    into ``kfclass.core.analyse`` / ``kfclass.core.classify`` to certify
    the failure-set topology across all tolerances ``R2`` (proving no
    bounded interior window exists in the gain sweep).
(c) Exact gated-EMA variance underestimation factor
    ``E[Z^2 | Z^2 <= c]`` under Gaussian increments when updates are skipped
    whenever ``nis > T_nis(dt_ratio)``, showing how pullback tightening
    biases the nominal EMA variance downward during persistent gaps.
(d) Exact packet-burst drop / clump horizons: Epstein Corollary 18 i.i.d.
    arrival-rate floors for ``netsnail``'s 10-tick jump, 32-tick rewind, and
    64-tick ``ack_mask_u64`` windows, plus exact clump/jump counts to cross
    the ``H_clock`` quarantine threshold (2.5) and nominal ticks to recover
    below the RTT-adaptation gate (1.0).

Scope honesty: ``kfclass`` is proved for continuous-time scalar OU filters;
applying ``kfclass.analyse`` to the reparameterised discrete AR(1) EMA curve
``P_ee(alpha(theta))`` uses the classifier's general 1D smooth-curve
signature machinery. The nonlinear 3-point Morse deferral state machine and
``f32`` clamping (``[0.05, 16.0]`` in ``netsnail``) are outside the linear
OU theorem and are audited separately via direct recurrence and Monte Carlo.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from audits.epstein2008 import gamma_required as _epstein_gamma_required
from kfclass import core

_STD_NORM = NormalDist(0.0, 1.0)

# --- Audited source-code constants (read directly from Rust crates) ----------
PUBLISHED = {
    # netsnail/rust/netsnail_rs/src/jitter_morse.rs
    "netsnail_ema_alpha": 0.08,
    "netsnail_ema_decay": 0.92,
    "netsnail_tick_hz": 128.0,
    "netsnail_tau_ref_ticks": 128,
    "netsnail_nis_base": 6.5,
    "netsnail_phi_inv_floor": 0.5,
    "netsnail_var_floor": 0.25,
    "netsnail_d2_clamp_lo": 0.05,
    "netsnail_d2_clamp_hi": 16.0,
    "netsnail_kappa": 0.25,
    "netsnail_w_max": 32,
    "netsnail_ack_mask_bits": 64,
    "netsnail_quarantine_ticks": 64,
    "netsnail_quarantine_w_eff": 2,
    "netsnail_hclock_thresh": 2.5,
    "netsnail_hclock_clump_add": 1.15,
    "netsnail_hclock_jump_add": 1.85,
    "netsnail_hclock_decay": 0.88,
    "netsnail_hclock_rtt_gate": 1.0,
    "netsnail_jump_excess_ticks": 10,
    # lob-triad/rust/lob_triad_rs/src/safe_core.rs & src/lib.rs
    "lob_triad_ema_alpha": 0.05,
    "lob_triad_ema_decay": 0.95,
    "lob_triad_chi2_threshold": 10.828,
    "lob_triad_tau_ref_ns": 1_000_000_000,
    "lob_triad_phi_inv_floor": 0.5,
    "lob_triad_var_floor": 1e-12,
}


# --- Part 1: Elementary EMA filter diagnostics --------------------------------

def ema_diagnostics(alpha, tick_hz=None):
    """Exact time-constant, half-life, and i.i.d. variance smoothing ratio
    for ``v_k = (1 - alpha) v_{k-1} + alpha u_k`` with ``0 < alpha <= 1``."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if alpha == 1.0:
        tau_ticks = 0.0
        half_life_ticks = 0.0
    else:
        decay = 1.0 - alpha
        tau_ticks = -1.0 / math.log(decay)
        half_life_ticks = math.log(2.0) / (-math.log(decay))
    var_ratio = alpha / (2.0 - alpha)
    n_eq = (2.0 - alpha) / alpha
    out = {
        "alpha": float(alpha),
        "decay": float(1.0 - alpha),
        "tau_ticks": float(tau_ticks),
        "half_life_ticks": float(half_life_ticks),
        "iid_var_ratio": float(var_ratio),
        "equiv_sample_window": float(n_eq),
    }
    if tick_hz is not None and tick_hz > 0:
        out["tau_seconds"] = float(tau_ticks / tick_hz)
        out["half_life_seconds"] = float(half_life_ticks / tick_hz)
    return out


# --- Part 2: Exact discrete AR(1) / OU fixed-gain EMA tracking MSE -----------

def ema_ar1_mse(alpha, phi, q, r):
    """Exact steady-state MSE ``E[(x_hat_k - x_k)^2]`` of the scalar EMA
    ``x_hat_k = (1 - alpha) x_hat_{k-1} + alpha (x_k + v_k)`` tracking the
    stationary AR(1) process ``x_k = phi x_{k-1} + w_k`` (``|phi| < 1``,
    ``Var(w_k) = q >= 0``, ``Var(v_k) = r >= 0``).

    Derived from the 2x2 discrete Lyapunov system for ``(x_k, e_k)``:

        P_ee(alpha) = 2 (1 - alpha)^2 q / [(2 - alpha)(1 + phi)(1 - phi(1 - alpha))]
                      + alpha r / (2 - alpha).

    Boundary limits:
      - ``alpha -> 0+``: ``P_ee -> q / (1 - phi^2) = Var(x_k)`` (prior floor).
      - ``alpha -> 1-``: ``P_ee -> r`` (raw measurement noise variance).
    """
    a = np.asarray(alpha, dtype=float)
    one_m_a = 1.0 - a
    signal_term = (
        2.0 * one_m_a * one_m_a * q
        / ((2.0 - a) * (1.0 + phi) * (1.0 - phi * one_m_a))
    )
    noise_term = a * r / (2.0 - a)
    return signal_term + noise_term


def dema_ar1_mse_dalpha(alpha, phi, q, r):
    """Exact derivative ``d P_ee / d alpha`` of :func:`ema_ar1_mse`."""
    a = np.asarray(alpha, dtype=float)
    one_m_a = 1.0 - a
    denom_a = 2.0 - a
    denom_p = 1.0 - phi * one_m_a
    # Differentiate N / D where N = 2 (1-a)^2 q / (1+phi), D = (2-a)(1 - phi(1-a))
    N = 2.0 * one_m_a * one_m_a * q / (1.0 + phi)
    dN = -4.0 * one_m_a * q / (1.0 + phi)
    D = denom_a * denom_p
    dD = -denom_p + denom_a * phi
    dsig = (dN * D - N * dD) / (D * D)
    dnoise = 2.0 * r / (denom_a * denom_a)
    return dsig + dnoise


def ema_gain_sweep_kfclass(phi, q, r):
    """Return ``(f, df)`` on ``theta in (0, inf)`` for ``kfclass.core.analyse``.

    Maps ``theta in (0, inf)`` bijectively onto EMA gain ``alpha in (0, 1)``
    via ``alpha(theta) = theta / (1 + theta)`` (with ``dalpha/dtheta = 1 / (1 + theta)^2``).
    Thus ``theta -> 0`` corresponds to ``alpha -> 0`` (variance ``q / (1 - phi^2)``)
    and ``theta -> inf`` corresponds to ``alpha -> 1`` (variance ``r``).
    """
    if not (-1.0 < phi < 1.0):
        raise ValueError("AR(1) stationarity requires |phi| < 1")
    if q < 0.0 or r < 0.0:
        raise ValueError("q and r must be non-negative")

    def f(th):
        th = np.asarray(th, dtype=float)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            a = np.where(th > 1.0, 1.0 / (1.0 + 1.0 / th), th / (1.0 + th))
            return ema_ar1_mse(a, phi, q, r)

    def df(th):
        th = np.asarray(th, dtype=float)
        with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
            a = np.where(th > 1.0, 1.0 / (1.0 + 1.0 / th), th / (1.0 + th))
            # da/dth = 1 / (1 + th)^2 computed overflow-safely for large th
            da_dth = np.where(
                th > 1.0,
                (1.0 / th) ** 2 / (1.0 + 1.0 / th) ** 2,
                1.0 / (1.0 + th) ** 2,
            )
            return dema_ar1_mse_dalpha(a, phi, q, r) * da_dth

    return f, df


def classify_ema_regime(phi, q, r, R2, alpha_points=(0.05, 0.08)):
    """Analyse the EMA gain sweep with ``kfclass.core`` and evaluate specific
    fixed gains (default: ``lob-triad`` 0.05 and ``netsnail`` 0.08)."""
    f, df = ema_gain_sweep_kfclass(phi, q, r)
    A = core.analyse(f, df)
    cls_res = core.classify(A, R2)
    alpha_turns = [
        {
            "kind": t["kind"],
            "alpha": float(t["theta"] / (1.0 + t["theta"])),
            "mse": float(t["value"]),
        }
        for t in A["turns"]
    ]
    alpha_comps = []
    for lo_x, hi_x in cls_res["components"]:
        lo_a = 0.0 if lo_x <= core.LIM_LO + 1e-6 else float((10.0 ** lo_x) / (1.0 + 10.0 ** lo_x))
        hi_a = 1.0 if hi_x >= core.LIM_HI - 1e-6 else float((10.0 ** hi_x) / (1.0 + 10.0 ** hi_x))
        alpha_comps.append((lo_a, hi_a))

    evals = {}
    for a in alpha_points:
        mse = float(ema_ar1_mse(a, phi, q, r))
        evals[a] = {"mse": mse, "fails": bool(mse > R2)}

    return {
        "phi": float(phi),
        "q": float(q),
        "r": float(r),
        "R2": float(R2),
        "L_minus_alpha0": float(A["L_minus"]),
        "L_plus_alpha1": float(A["L_plus"]),
        "class_name": core.name(cls_res["class"]),
        "class_raw": cls_res["class"],
        "turning_points_alpha": alpha_turns,
        "failure_components_alpha": alpha_comps,
        "gain_evaluations": evals,
    }


def simulate_ema_ar1_mc(alpha, phi, q, r, steps=50000, burn=2000, seed=42):
    """Direct time-series Monte Carlo cross-check of :func:`ema_ar1_mse`."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, math.sqrt(q), size=steps + burn)
    v = rng.normal(0.0, math.sqrt(r), size=steps + burn)
    x = 0.0
    xhat = 0.0
    sq_err = 0.0
    one_m_a = 1.0 - alpha
    for k in range(steps + burn):
        x = phi * x + w[k]
        z = x + v[k]
        xhat = one_m_a * xhat + alpha * z
        if k >= burn:
            e = xhat - x
            sq_err += e * e
    return float(sq_err / steps)


# --- Part 3: Dynamic Acklam pullback threshold & gated-EMA variance bias -----

def dynamic_nis_threshold(dt_ratio, base_thresh):
    """Exact theoretical pullback threshold shared by ``netsnail`` (base=6.5)
    and ``lob-triad`` (base=10.828):

        p = 1 - 0.5 * clamp(dt_ratio, 0.001, 0.999)
        T_nis = base_thresh * max(Phi^{-1}(p), 0.5).
    """
    r = min(max(float(dt_ratio), 0.001), 0.999)
    p = 1.0 - 0.5 * r
    phi_inv = _STD_NORM.inv_cdf(p)
    return float(base_thresh * max(phi_inv, 0.5))


def gaussian_false_pending_prob(nis_threshold):
    """Exact probability ``P(Z^2 > T_nis) = 2 (1 - Phi(sqrt(T_nis)))`` that a
    stationary Gaussian increment ``Z ~ N(0, 1)`` trips the pending gate."""
    if nis_threshold <= 0.0:
        return 1.0
    z = math.sqrt(float(nis_threshold))
    return float(2.0 * (1.0 - _STD_NORM.cdf(z)))


def truncated_normal_second_moment(nis_threshold):
    """Exact conditional second moment ``E[Z^2 | Z^2 <= c]`` for ``Z ~ N(0, 1)``.

    Because both ``netsnail`` and ``lob-triad`` update their EMA variance ONLY
    on nominal (non-pending) arrivals where ``diff^2 / var <= c``, the steady-
    state variance estimator under stationary Gaussian noise sees a truncated
    distribution whose expectation is strictly below ``1.0``:

        E[Z^2 | |Z| <= z] = 1 - 2 z phi(z) / (2 Phi(z) - 1),  z = sqrt(c).
    """
    if nis_threshold <= 0.0:
        return 0.0
    z = math.sqrt(float(nis_threshold))
    pdf = _STD_NORM.pdf(z)
    mass = 2.0 * _STD_NORM.cdf(z) - 1.0
    if mass <= 0.0:
        return 0.0
    return float(1.0 - (2.0 * z * pdf) / mass)


def simulate_gated_ema_variance(alpha, nis_threshold, steps=40000, burn=4000,
                                seed=7, clamp_d2=None):
    """Simulate the gated variance EMA under i.i.d. ``N(0, 1)`` increments to
    measure actual steady-state variance bias against :func:`truncated_normal_second_moment`.

    Note: because the gate threshold scales with the current running ``var``
    (``diff^2 <= c * var``), self-reinforcing shrinkage makes the fixed-point
    steady-state ``E[var]`` slightly lower than the single-step truncation
    factor ``E[Z^2 | Z^2 <= c]`` when ``c`` is small. Both are reported honestly.
    """
    rng = np.random.default_rng(seed)
    zs = rng.standard_normal(steps + burn)
    var = 1.0
    one_m_a = 1.0 - alpha
    acc = 0.0
    pending_count = 0
    for i, z in enumerate(zs):
        d2 = float(z * z)
        nis = d2 / max(var, 1e-12)
        if nis > nis_threshold:
            if i >= burn:
                pending_count += 1
        else:
            d2_eff = d2
            if clamp_d2 is not None:
                d2_eff = min(max(d2_eff, clamp_d2[0]), clamp_d2[1])
            var = one_m_a * var + alpha * d2_eff
        if i >= burn:
            acc += var
    return {
        "mean_var_measured": float(acc / steps),
        "single_step_truncated_theory": truncated_normal_second_moment(nis_threshold),
        "pending_rate_measured": float(pending_count / steps),
        "pending_rate_unbiased_theory": gaussian_false_pending_prob(nis_threshold),
    }


# --- Part 4: Packet-burst drop & H_clock quarantine horizons ------------------

def hclock_clumps_to_quarantine(initial_score=0.0):
    """Exact number of consecutive same-tick clumps (``+1.15``) and transit
    jumps (``+1.85``) needed for ``netsnail``'s ``h_clock_burst_score`` to
    reach the quarantine threshold ``2.5``."""
    thresh = PUBLISHED["netsnail_hclock_thresh"]
    rem = max(0.0, thresh - float(initial_score))
    k_clump = 0 if rem == 0.0 else math.ceil(rem / PUBLISHED["netsnail_hclock_clump_add"])
    k_jump = 0 if rem == 0.0 else math.ceil(rem / PUBLISHED["netsnail_hclock_jump_add"])
    return {"clumps_to_quarantine": int(k_clump), "jumps_to_quarantine": int(k_jump)}


def hclock_nominal_ticks_to_recover(score, target=None):
    """Smallest number of nominal packets (decay ``* 0.88``) for
    ``h_clock_burst_score`` to fall strictly below ``target`` (default ``1.0``,
    the RTT-adaptation gate at ``jitter_morse.rs:212``)."""
    if target is None:
        target = PUBLISHED["netsnail_hclock_rtt_gate"]
    s = float(score)
    if s < target:
        return 0
    decay = PUBLISHED["netsnail_hclock_decay"]
    k = int(math.floor(math.log(target / s) / math.log(decay))) + 1
    # Verify exact recurrence against floating-point boundary
    while s * (decay ** k) >= target:
        k += 1
    while k > 0 and s * (decay ** (k - 1)) < target:
        k -= 1
    return int(k)


def rewind_collapse_morse_edge(rtt_ticks, w_max=32, kappa=0.25):
    """Exact Morse impulse ``I_morse`` at which ``netsnail``'s effective rewind
    horizon ``w_eff`` collapses to 0 ticks (outside quarantine)."""
    base = float(min(int(rtt_ticks) + 4, int(w_max)))
    return float(base / kappa)


def netsnail_burst_horizons(eps=0.05):
    """Epstein (2008) Corollary 18 i.i.d. per-tick arrival probability floors
    ``gamma >= 1 - eps**(1/k)`` for ``netsnail``'s three structural burst
    boundaries:

      - ``k = 10`` ticks (78.1 ms): ``transit_excess >= 10`` jump detector
      - ``k = 32`` ticks (250.0 ms): ``w_max = 32`` rewind & ``cmd_ring`` horizon
      - ``k = 64`` ticks (500.0 ms): ``ack_mask_u64`` bitmask & quarantine length
    """
    hz = PUBLISHED["netsnail_tick_hz"]
    horizons = [
        ("transit_jump_trigger", PUBLISHED["netsnail_jump_excess_ticks"]),
        ("rewind_and_cmd_ring_w_max", PUBLISHED["netsnail_w_max"]),
        ("ack_mask_u64_and_quarantine", PUBLISHED["netsnail_ack_mask_bits"]),
    ]
    rows = []
    for label, k in horizons:
        rows.append({
            "horizon": label,
            "k_ticks": int(k),
            "duration_ms": float(1000.0 * k / hz),
            "eps": float(eps),
            "gamma_min_iid": float(_epstein_gamma_required(eps, k)),
            "max_loss_rate_iid": float(1.0 - _epstein_gamma_required(eps, k)),
        })
    return rows


def open_loop_drop_variance_ar1(p0, k, phi, q):
    """Open-loop prediction variance after ``k`` consecutive dropped packets
    for discrete AR(1) ``x_{t+1} = phi x_t + w_t`` (Epstein map ``h_k``):

      - ``|phi| == 1`` (random walk): ``p0 + k * q``
      - ``|phi| != 1``: ``phi^(2k) p0 + q (1 - phi^(2k)) / (1 - phi^2)``.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if abs(abs(phi) - 1.0) < 1e-12:
        return float(p0 + k * q)
    phi2k = (phi * phi) ** k
    return float(phi2k * p0 + q * (1.0 - phi2k) / (1.0 - phi * phi))


def drop_gap_gate_table(ticks=(1, 4, 10, 32, 64, 80, 128)):
    """Compare ``netsnail``'s pullback dynamic NIS threshold vs drop gap ``k``
    at 128 Hz, showing the fail-tightening curve (threshold drops 5.3x from
    17.29 at k=1 to 3.25 for k >= 79)."""
    tau_ref = float(PUBLISHED["netsnail_tau_ref_ticks"])
    base = PUBLISHED["netsnail_nis_base"]
    rows = []
    for k in ticks:
        dt_ratio = min(max(k / tau_ref, 0.001), 0.999)
        thresh = dynamic_nis_threshold(dt_ratio, base)
        rows.append({
            "gap_ticks": int(k),
            "gap_ms": float(1000.0 * k / tau_ref),
            "dt_ratio": float(dt_ratio),
            "nis_threshold": thresh,
            "false_pending_gaussian": gaussian_false_pending_prob(thresh),
            "single_step_var_truncation": truncated_normal_second_moment(thresh),
        })
    return rows
