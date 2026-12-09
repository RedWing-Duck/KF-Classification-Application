# Reciprocal Audit: DarkSnail `netsnail` and `lob-triad` EMA Gains and Burst Horizons

**Audited source files (read-only from DarkSnail workspace):**
- `netsnail/rust/netsnail_rs/src/jitter_morse.rs` (L35–52, L141–160, L191–246)
- `lob-triad/rust/lob_triad_rs/src/safe_core.rs` (`step_morse_gate`, L947–1023) and `src/lib.rs` (`MorseGateState::default`, L214–229)

**What this is:** a reciprocal audit applying `kfclass.core` and the discrete-time intermittent-observation tools in `audits/epstein2008.py` to two production `#![no_std]` Rust fixed-gain EMA filters and their packet-burst horizons. Code: `audits/darksnail_netsnail_lob.py`; runnable check: `python audits/run_darksnail_netsnail_lob.py`; tests: `tests/test_darksnail_netsnail_lob.py`.

## Provenance, license, and acceptance (annotation added 2026-12-09)

The audited source files — `netsnail/rust/netsnail_rs/src/jitter_morse.rs` and `lob-triad/rust/lob_triad_rs/src/safe_core.rs` (with `src/lib.rs`) — are DarkSnail's work, as is the `kf_wasm_bridge` material and the reference vectors in `bridges/` that accompany this audit. DarkSnail's bridge material is released under **CC0-1.0**; CC0-1.0 material is accepted into this repository, whose own code remains under the **GNU Affero General Public License v3.0 (AGPL-3.0)** (see the repository `LICENSE`). This audit was prepared by DarkSnail as the reciprocal half of the Tier 3 bridge exchange and was verified before acceptance on 2026-12-09: the runnable check prints `AUDIT PASSED`, the audit tests pass 25/25, the closed-form EMA MSE agrees with `scipy.linalg.solve_discrete_lyapunov` to at most 1.67e-16, the two-rays certification in §3 reproduces with this repository's `kfclass.core.classify`, and the gated-EMA shrinkage figures in §4 reproduce (the ~24.5% figure is the Monte Carlo number; the 1-step theory value is 12.6%). The acceptance record is in `audits/REVIEW-FIXES-2026-12-09.md`.

## What the source code specifies

Both crates maintain a scalar fixed-gain exponential moving average (EMA) of squared innovations gated by an Acklam $\Phi^{-1}$ pullback threshold:

| quantity | `netsnail` (`jitter_morse.rs`) | `lob-triad` (`safe_core.rs`) |
|---|---|---|
| EMA gain $\alpha$ / decay $1-\alpha$ | `0.08` / `0.92` (`L209`) | `0.05` / `0.95` (`L1020`) |
| reference timescale $\tau_{\text{ref}}$ | `128` ticks (`1.0 s` at `128 Hz`, `L142`) | `1_000_000_000 ns` (`1.0 s`, `lib.rs:226`) |
| base NIS multiplier | `6.5` (`L194`) | `10.828` (`lib.rs:225`) |
| $\Phi^{-1}$ floor | `0.5` (`L143`) | `0.5` (`L1006`) |
| variance / $d^2$ clamp | `var >= 0.25`, `d2 in [0.05, 16.0]` (`L192,208`) | `var >= 1e-12`, `d2 >= 1e-12 * var` (`L1000,1019`) |
| burst/rewind horizons | `jump >= 10` ticks, `w_max = 32`, `ack_mask_u64 = 64`, quarantine `64` ticks (`L101,119,155,230`) | 1-sample causal deferral (`L961–997`) |

## Measured vs theoretical

### 1. Hardcoded EMA time constants and i.i.d. smoothing ratio

| filter | $\alpha$ | $\tau = -1/\ln(1-\alpha)$ | half-life | i.i.d. variance ratio $\alpha/(2-\alpha)$ | equivalent window $N_{\text{eq}}$ |
|---|---:|---:|---:|---:|---:|
| `netsnail` | `0.08` | `11.993` ticks (`93.7 ms`) | `8.31` ticks | `0.041667` (`1/24`) | `24.0` |
| `lob-triad` | `0.05` | `19.496` ticks | `13.51` ticks | `0.025641` (`1/39`) | `39.0` |

### 2. AR(1) fixed-gain EMA MSE: closed form vs Lyapunov vs Monte Carlo

For a stationary discrete AR(1) signal $x_k = \phi x_{k-1} + w_k$ ($|\phi| < 1$, $\operatorname{Var}(w_k) = q$) observed with noise variance $r$ and tracked by $\hat{x}_k = (1-\alpha)\hat{x}_{k-1} + \alpha(x_k + v_k)$, the exact steady-state MSE solves the 2×2 discrete Lyapunov equation in closed form:

$$P_{ee}(\alpha) = \frac{2(1-\alpha)^2 q}{(2-\alpha)(1+\phi)(1-\phi(1-\alpha))} + \frac{\alpha r}{2-\alpha}.$$

Check at $\phi = 0.98$, $q = 0.04$ ($\operatorname{Var}(x) = 1.010101$), $r = 1.0$:

| gain $\alpha$ | closed-form $P_{ee}$ | discrete Lyapunov | abs error | 60k-step MC |
|---|---:|---:|---:|---:|
| `0.05` (`lob-triad`) | `0.29665289` | `0.29665289` | `5.55e-17` | `0.28681` |
| `0.08` (`netsnail`) | `0.22267732` | `0.22267732` | `1.67e-16` | `0.21445` |
| `0.40` (high gain) | `0.27206531` | `0.27206531` | `0.00e+00` | `0.26706` |

### 3. Failure-set classification over the gain sweep (`kfclass.core`)

Reparameterising $\alpha(\theta) = \theta / (1 + \theta)$ maps $\theta \in (0, \infty)$ bijectively onto $\alpha \in (0, 1)$, so `kfclass.core.analyse` and `kfclass.core.classify` compute the exact finite signature of $P_{ee}(\alpha)$:

- Endpoint limits: $L_- = q/(1-\phi^2) = 1.010101$ ($\alpha \to 0^+$), $L_+ = r = 1.000000$ ($\alpha \to 1^-$).
- Unique interior minimum: $\alpha^* = 0.167513$, $\text{MSE}^* = 0.174386$.
- Because there is a single minimum and no interior maximum, the failure set $F(R^2) = \{\alpha : P_{ee}(\alpha) > R^2\}$ takes only `All`, `two rays`, `lower ray`, `upper ray`, or `Empty` — **no bounded interior failure window exists** in the EMA gain sweep.
- At $R^2 = 0.35$, `classify()` returns **`two rays`** with failure components $\alpha \in (0, 0.03841)$ and $(0.50421, 1.0)$: both hardcoded gains (`0.05` and `0.08`) pass, with `lob-triad`'s `0.05` sitting `0.0116` above the lower-ray failure edge.

### 4. Pullback threshold tightening and gated-EMA variance shrinkage

As inter-arrival gap $k$ grows, both crates evaluate $p = 1 - 0.5\,\text{clamp}(k/\tau_{\text{ref}}, 0.001, 0.999)$ and set $T_{\text{nis}} = c_0 \max(\Phi^{-1}(p), 0.5)$. For `netsnail` (`128 Hz`, $c_0 = 6.5$):

| gap $k$ (ticks) | gap (ms) | $T_{\text{nis}}$ | $P_{\text{false pending}}$ ($\mathcal{N}(0,1)$) | 1-step $\mathbb{E}[Z^2 \mid Z^2 \le T]$ |
|---:|---:|---:|---:|---:|
| `1` | `7.8` | `17.290` | `0.00003` | `0.9994` |
| `10` | `78.1` | `11.451` | `0.00071` | `0.9912` |
| `32` | `250.0` | `7.477` | `0.00625` | `0.9478` |
| `64` | `500.0` | `4.384` | `0.03627` | `0.8064` |
| `80+` | `625+` | `3.250` | `0.07142` | `0.6950` |

Because nominal variance updates are skipped whenever $\text{nis} > T_{\text{nis}}$, persistent long gaps cause **self-reinforcing downward bias** in the running EMA variance: in 30k-step Monte Carlo, `netsnail` at $k=1$ ($T=17.29$) measures $\mathbb{E}[\text{var}] = 0.9898$ (1-step theory `0.9994`, $<1\%$ bias), whereas `lob-triad` at `dt_ratio = 0.8` ($T = 5.414$) measures $\mathbb{E}[\text{var}] = 0.7552$ vs 1-step theory `0.8736` (`~24.5%` steady-state underestimation).

### 5. Packet-burst drop & `H_clock` quarantine horizons (`netsnail`)

- **`H_clock` deterministic burst thresholds (`jitter_morse.rs:152–160, 224–231`):** quarantine (`>= 2.5`) triggers after exactly **3** consecutive same-tick clumps (`+1.15`) or **2** consecutive large transit jumps (`+1.85`); recovering below the RTT-adaptation gate (`< 1.0`, decay `* 0.88`) from `2.5` takes **8** nominal packets.
- **Rewind collapse edge (`L38–52`):** outside quarantine, `w_eff` reaches `0` at $I_{\text{morse}} = 4 \min(\text{rtt} + 4, 32)$ (`64.0` at `rtt = 12`).
- **Epstein Corollary 18 i.i.d. arrival floors ($\varepsilon = 0.05$):** crossing $k=10$ (`78.1 ms` jump), $k=32$ (`250 ms` `w_max`), and $k=64$ (`500 ms` `ack_mask_u64`) consecutive drops with probability $\le 0.05$ requires $\gamma \ge 0.2589$, $0.0894$, and $0.0457$ under i.i.d. Bernoulli loss. Because i.i.d. loss only reaches 32–64 consecutive drops under extreme packet loss ($>91\%$), this confirms why `netsnail` relies on the deterministic `H_clock` clump counter to detect correlated lag-switch bursts rather than an i.i.d. drop bound alone.

## Limits of this audit

- **Continuous OU theorem vs discrete EMA:** Holder (2026) proves the four-shape theorem for continuous-time scalar stationary linear OU filters. Here `kfclass.core` is used as a 1D smooth-curve topology classifier on the exact discrete AR(1) EMA MSE $P_{ee}(\alpha(\theta))$; it is an analogue application, not a claim that the Rust EMA is a continuous OU Kalman filter.
- **Nonlinear gate & clamping:** `netsnail`'s `d2.clamp(0.05, 16.0)`, `var.max(0.25)`, 1-sample `pending_impulse` deferral, and `f32` canonicalization are nonlinear; only the linear AR(1) tracking curve and the truncated-Gaussian variance bias have closed-form expressions, with the coupled steady-state bias verified by direct Monte Carlo.
- **Single-regime illustration:** The numerical AR(1) regime ($\phi=0.98, q=0.04, r=1$) illustrates how `0.05` and `0.08` sit relative to the two-ray edges; actual network jitter or order-book mid-price dynamics vary by link and venue and should be evaluated with empirical $(\phi, q, r)$.
