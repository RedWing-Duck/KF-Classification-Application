# Thesis-Alignment Fixes — 2026-12-09

Fixes arising from DarkSnail's thesis ↔ code alignment audit
(2026-12-09; audited code at `c77b821`, thesis = Holder 2026,
*Shape Classification of Failure-Sets in Stationary Linear Filters*,
Final-1.1, October 2026). Every finding below was reproduced against
the pre-fix code before being fixed. Test suite: **243 → 254
passing**; the Proposition 4.3 / 4.5 reproduction still matches
**27/27** rows. New regression tests:
`tests/test_thesis_alignment_fixes.py` (11 tests) plus one updated
and one new test in `tests/test_approach_direction.py`.

## 1. κ = 2 precision derivative (audit §2.2) — CRITICAL

At the exact window-onset boundary κ = c/(F·Π₀) = 2
(`precision_sweep(50.0, 1.0, 1.0, 0.01)`), the unfactored chain-rule
derivative cancels catastrophically as Π → 0 (its two terms tend to
+2F²/λ and −2F²/λ). The float scan reported 488 spurious turning
points (and, on this build, `analyse()` raised outright in the
turning-point brentq), `approach_minus` came out "undetermined"
instead of "below", and the interval scan stalled uncertified.

- `kfclass/core.py::precision_sweep` now evaluates the factored
  derivative of thesis Proposition 5.8 / Lemma 3.7,

      dσ²/dΠ = c[λΠ₀²(c − 2FΠ₀) − 4ΣΠ₀²Π − (c² + λc + 2ΣΠ₀)Π²]
               / (2(Π+Π₀)⁴(λ+G)²),

  in ratio coordinates (v = Π/Π₀ below Π₀, u = Π₀/Π above it), with
  the squared scale factor applied as two successive divisions so
  nothing overflows/underflows across the scan range or for Π₀ up
  to ~1e160. At κ = 2 the constant term is identically 0 and every
  remaining term is manifestly negative, as Proposition 5.8
  requires.
- `kfclass/interval.py::_precision_certified` evaluates the
  interval extension of the same factored form (float constants
  computed as the float code computes them, the pattern of
  `_coupling_certified`'s K).
- `kfclass/core.py::analyse` hardened: if a sampled derivative
  sign change's bracket no longer straddles zero on recomputation,
  the cell is recorded in `unresolved` instead of raising in
  brentq (both the base scan and the suspicious-cell refinement).

Regression witnesses (audit §2.2): `analyse(precision_sweep(50))`
→ 0 turns, `approach_minus = "below"`, `approach_plus = "above"`,
`unresolved = []`; classify → Empty at R² = 0.01, lower ray at
R² = 0.0075 with edge log10(p) = 1.949579397375479 (the analytic
(75 + 25√17)/2), All at R² = 0.005;
`analyse_certified("precision", Pi0=50.0)` → fully certified,
0 turns, ~0.2 s (pre-fix: >60 s stall, unresolved [[−60, −1.422]]).
Existing precision results unchanged (e.g. the Π₀ = 1 window
(0.0468, 8.553) at R² = 0.03; the Prop 5.13 hill-precision bands).

## 2. Hill sweep at Π = 1e160 (audit §2.3 item 2)

`core.hill_sweep` formed `Pi**2` (OverflowError at Π = 1e160) and
`interval._hill_certified` precomputed `Pi * Pi` (= inf) with a
matching overflow path. Both now evaluate in ratio coordinates
(r = θ/Π, s = Π/θ), mirroring DarkSnail's Rust bridge:
G = c/(1+r²), dG/dθ = −2cr/(Π(1+r²)²) for θ ≤ Π;
G = cs²/(1+s²), dG/dθ = −2cs²/(θ(1+s²)²) for θ > Π.

Regression: `analyse(hill_sweep(1e160))` raises nothing and
classifies All / upper ray / Empty at R² = 0.004 / 0.0075 / 0.02;
`analyse_certified("hill", Pi=1e160)` returns without exception
(it reports one unresolved underflow region — honestly, not
silently — so `fully_certified` is False there).

One existing test changed meaning, deliberately:
`tests/test_approach_direction.py::test_pi1e80_piece_stays_flagged_unresolved`
previously covered hill at Π = 1e80, where the piece direction was
undeterminable *because* the derivative underflowed through the
overflowing denominator. With the ratio form the derivative is
tiny but correctly signed, the direction resolves (dir = +1), and
no flag is raised — the behaviour DarkSnail's bridge exhibits.
The flag test now covers exp/tanh (which still underflow), and a
new test pins hill's resolved state; approach labels are unchanged
("above" / "below").

## 3. Correlated noise (audit §3)

`applications/correlated_noise.py`:

- `window_matched_variance` and `lower_ray_edge_matched_power`
  raise `ValueError` for R² ≤ 0 (thesis hypothesis H1). Pre-fix:
  bogus window (0.071797, 13.928203) at R² = −1,
  ZeroDivisionError at R² = 0, brentq sign error at R² = −1,
  `inf` returned at R² = 0. (`window_matched_variance`'s small
  root already used τ₋ = 1/(λ²τ₊); no change needed there.)
- `nu` is factored as `2.0 * (Sig/lam) * (Pi/lam)` in
  `p_matched_power` and `lower_ray_edge_matched_power`; the direct
  `2*Sig*Pi/lam**2` raised OverflowError at lam = 1e200.
- `lower_ray_edge_matched_power` now uses the exact factored
  closed form of thesis Proposition 6.7 (audit §3.1),

      τ* = (r* − r)(νr + 2(1 + √(1+ν)))
           / (λ·ν·r·((2 − r) + 2√((1−r)(1 + 1/ν)))),

  with r = R²/F and r* = 2/(1 + √(1+ν)) = P(0+)/F, instead of the
  bracketed log-space brentq solve. None is still returned when
  R² ≥ P(0+). Verified values unchanged: 116.4990774876346
  (defaults, R² = 0.001), 7.8552379047238 (R² = 0.0075),
  4.225107936450e-13 (lam = 1e12 witness), 1.719900987672e-13
  (lam = 1e14 witness); new at lam = 1e200: 1.7199009876724153e-199
  (pre-fix: OverflowError), matching the audit's 60-digit oracle.

## 4. Citation sync (audit §5.1)

The repository carried pre-Task-14 thesis numbering, inherited
from the verification record. Synced to the final October 2026
thesis (verified against Final-1.1):

| Was | Now | Where |
|---|---|---|
| Theorem 1.2 | Theorem 2.2 | core.py docstring, README |
| Lemma 3.1 | Lemma 3.6 | core.py (`dsigma2_dG`) |
| Theorem 3.2 (fixed-Π sweeps cannot window) | Theorem 4.1 | showcase/make_figures.py |
| Proposition 4.2 / Prop 4.2 | Proposition 4.3 / Prop 4.3 | README, examples/prop42_reproduction.py, tests, bridges/generate_reference_vectors.py, audits/INTERVAL-CERTIFICATION.md, audits/REVIEW-FIXES-2026-12-09.md, showcase/make_figures.py, showcase pages (via DarkSnail's refreshed bridge patch) |
| Proposition 5.2 / Prop 5.2 | Proposition 4.5 / Prop 4.5 | same |

Notes:

- `examples/prop42_reproduction.py` keeps its filename (it is
  referenced by path in the README, the generator, and the
  vectors' provenance); only its contents were updated.
- `bridges/kf_reference_vectors.json`: the `case_label` strings
  ("Prop 4.2 P1" → "Prop 4.3 P1", "Prop 5.2 coupling" → "Prop 4.5
  coupling"; 27 labels) were updated to match the generator that
  produces them. No vector values changed. The JSON's schema keys
  (`prop42_and_prop52_rows`) and DarkSnail's
  `bridges/verify_rust_wasm_port.py` keep the old identifiers —
  they are the historical contract names of the accepted bridge
  files, not thesis citations in prose.
- Identifiers named after the old numbers (`prop42` module /
  function / test names) are unchanged for the same reason.

## 5. Documentation corrections (audit §3.2, §5.2, §2.3 item 1)

- "The one place the optimal filter produces a window" →
  "one of the regimes where the optimal filter itself produces a
  bounded window (the β=1 slice of Theorem 7.8's 0<β<2 window
  band; see also Proposition 7.11)" — in
  `applications/CORRELATED-NOISE-S6.md` and the matching verdict
  sentence in `showcase/index.html`. (Chapter 7 of the thesis
  proves optimal-filter windows across 0<β<2 and under non-monotone
  delay, so "the one place" overstated §6.2.)
- Worked-value provenance: the λ=Σ=v=1, R²=0.40 values are now
  attributed to "the Stage 6 / Task 10 verification record
  (Proposition 6.10)" in `applications/correlated_noise.py`,
  `applications/run_correlated_noise.py`, and
  `applications/CORRELATED-NOISE-S6.md`. (The thesis's own §6.2 /
  Figure B.7 example uses λ=1, Σ=0.01, v=0.05, Pmax = 0.008333.)
- Causal-garbling qualifier: the showcase's diagnostic sentence
  now reads "along a causally ordered sweep a window, two-rays, or
  mixed class is a certificate…" (thesis Corollary 7.4).
  README.md does not quote the diagnostic, so no README change
  applied there.
- `kfclass/core.py`'s module docstring now states the H2 scope
  explicitly: the classifier assumes strictly monotone pieces
  (Theorem 2.2); constant plateaus (H2', Theorem 2.4) are not
  handled for rising-from-plateau curves (audit §2.3 item 1).

## 6. DarkSnail bridge refresh (same day)

DarkSnail's refreshed incremental patch (against the showcase
merge) was applied after the fixes above: rebuilt
`kf_wasm_bridge.wasm` (37,229 B, SHA-256
6ffeec00ffbb52d84eb6c89062bb3f61697d99b0f60eb6d9ee6a31754196f30f,
0 host imports, 19 exports — his bridge carries the same factored
Proposition 5.8 derivative and the NaN fail-safe), the κ=2 preset
in `showcase/kf_wasm_demo.html`, and the Proposition 4.3 / 4.5
citations in both showcase pages. The garbling-qualifier and
§6.2-wording edits above were kept alongside his hunks. The
showcase footer test count was updated to the post-fix suite
count (254).

## 7. Follow-up (same day): `hill_precision_sweep` promoted

The one audit item left open by the package above — §2.3
item 5, the missing Hill-in-precision family in `core.py` /
`cli.py` — has since landed as a follow-up.
`kfclass.core.hill_precision_sweep(Pi0, n=2, c, lam, sig)` now
builds the curve in core with a factored derivative (the
chain-rule terms combined over a common denominator, the
explicit-Π term collapsed by `G(1 + r) = c`, evaluated in ratio
coordinates so `(Pi0/Pi)^n` is never formed), the CLI accepts
`--sweep hill_precision` (with `--Pi0`, `--c`, `--n`), and
`kfclass.interval`'s certified registry takes its float pair
from the core constructor instead of a local rebuild. The curve
is pointwise identical to both pre-existing implementations
(the interval registry's float pair and
`showcase/make_figures.py`'s chain-rule pair): f agrees to
≤ 2.3e-16 relative and df to ≤ 7.3e-15 relative in the bulk,
with no derivative sign disagreements. Proposition 5.13's
witnesses are pinned in `tests/test_hill_precision_sweep.py`:
the nine bands at Π₀ = 20 (All, All, lower ray, (1,0,1),
(1,0,1), window, window, Empty, Empty, with m = 0.00976153 and
M = 0.01086521), the below-F mixed band at Π₀ = 28
(m = 0.00952108, M = 0.00965364), float-vs-certified agreement,
and the showcase case (Π₀ = 20, R² = 0.0099 → mixed (1, 0, 1)).
Suite count after the follow-up: 267 tests.
