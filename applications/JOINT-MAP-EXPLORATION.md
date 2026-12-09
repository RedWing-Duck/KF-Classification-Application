# EXPLORATION — joint two-parameter maps of the scalar families

**This file documents exploration, not thesis content.** The thesis
(Holder 2026) is a scalar theory: its classification (Theorem 2.2)
covers one-parameter sweeps. Nothing here extends it. Each cell of
every map below is one ordinary scalar sweep, built by an existing
`kfclass.core` constructor and classified by `analyse`/`classify` at
one fixed tolerance. The maps are a bookkeeping device for looking
at *where the scalar classes sit* in a two-parameter plane. Any
structure reported is a computed observation at grid resolution.

Code: `applications/joint_map.py`; runner:
`applications/run_joint_map.py`; tests: `tests/test_joint_map.py`.

## What was built

* `class_grid(build, u_values, v_values, R2)` — generic map builder
  returning class codes (0 Empty, 1 lower ray, 2 upper ray, 3 two
  rays, 4 window, 5 All, 6 other/mixed) plus the full signature
  components `(ell, up, k)` per cell.
* `precision_map` — `precision_sweep` over `(Pi0, c)`, at
  `R2 = 0.0105` (i.e. `1.05 F` at the defaults `F = 0.01`).
* `hill_precision_maps` — `hill_precision_sweep` over `(Pi0, c)` at
  `R2 = 0.0099`, one map per Hill exponent `n = 1, 2, 3`.
* `relay_surface` — the raw surface `sigma2(G, Pi)` with its
  superlevel mask at `R2`, and `optimal_envelope` returning the
  optimal-gain curve `G*(Pi)` and envelope values `sigma_*^2(Pi)`
  as data arrays (no plotting anywhere; text output only).
* `ordering_probe` — a numerical consistency check of the ordering
  predictions of thesis §7.1–§7.2 (below).

## Slice consistency (the internal witness)

Every map cell was recomputed independently from the 1D constructor
and compared with the map's stored class: **0 mismatches over all
189 map cells** (117 precision + 3 × 24 Hill), in the tests and in
the runner. The relay surface was checked the other way: the
failure-region boundary along fixed-`Pi` columns, extracted by a
direct scan of `sigma2` (`relay_column_edges`, no `analyse`
involved), matches the interior edges of the 1D gain-sweep
classification to < 1e-4 dex at every column tested, including the
degenerate columns (`Pi = 1`, `R2 = 0.0075`: the whole column fails,
class All, no edges on either path). The envelope satisfies
`sigma2(G*(Pi), Pi) = sigma_*^2(Pi)` to 1e-12, and `sigma_*^2`
matches the Proposition 3.5 closed form
`2 Sig / (lam + sqrt(lam^2 + 2 Sig Pi))` to 1e-12.

Two thesis values fall inside the maps and are pinned by tests:
the §1.2 precision window (`Pi0 = 1`, `c = 1`, `R2 = 0.05` →
window `(1/9, 4)` in `Pi`), and Proposition 5.13's mixed cell
(Hill `n = 2`, `Pi0 = 20`, `c = 1`, `R2 = 0.0099` → mixed
`(1, 0, 1)`).

## What the maps show (computed observations)

* **Precision map.** At `R2 = 1.05 F` the plane splits cleanly into
  a window region and an Empty region along a staircase diagonal —
  no other class appears. Proposition 5.8 says a peak above `F`
  (hence any window at `R2 > F`) needs `kappa = c / (F Pi0) > 2`.
  The computed boundary is *stricter and not a constant-kappa
  line*: every window cell has `kappa >= 3.16`, but at
  `kappa ≈ 5.62` both outcomes occur — `(Pi0, c) = (1.78, 0.1)` is
  Empty with peak `M = 0.01028 < R2`, while `(100, 5.62)` is a
  window with `M = 0.01661 > R2`. At fixed `kappa` the peak height
  `M` grows with `c` (equivalently with `Pi0` along the
  constant-kappa ray), so the `M > R2` cut that defines the
  boundary at this tolerance depends on `c` separately, not only
  through `kappa`. The window region is exactly the set of cells
  whose scalar curve peaks above `R2`, as it must be — the map's
  content is the *shape* of that set in the plane.
* **Hill-precision maps.** At `n = 1` every cell is a lower ray (no
  mixed class anywhere on the grid). Mixed `(1, 0, 1)` cells appear
  at `n = 2` — `(Pi0, c) = (10, 0.5), (20, 1), (20, 2), (28, 2),
  (50, 2)` — and the mixed set grows and shifts at `n = 3`
  (7 cells, adding `(10, 1)` and `(10, 2)`). All other cells are
  lower rays at this tolerance. This is consistent with the
  pair-birth picture of Theorem 5.12 / Proposition 5.13 (the mixed
  band needs the min–max pair `m < M` straddling the tolerance
  band), but the map adds nothing to those results; it only locates
  the cells on this grid.
* **Relay surface.** At `R2 = 0.0075` the pass region in the
  `(log G, log Pi)` plane is a tongue around the optimal envelope:
  for `Pi < Pi_c ≈ 88.89` (where `sigma_*^2(Pi_c) = R2`) every gain
  fails; above `Pi_c` a band of gains around `G*(Pi)` passes, with
  a two-rays failure set on either side. At `Pi = 100` the band
  edges are the round values `G = 0.5` and `G = 1`. All of this is
  the scalar gain-sweep picture (Theorem 4.1 / Proposition 4.5)
  restated pointwise; the surface contributes the joint view, not
  new classes.

## The §7.1–§7.2 ordering probe

Proposition 7.7 gives *explicit* garbling status for three families,
so the full probe was implemented rather than the precision-only
fallback:

* precision (Prop 7.7(a)): ordered; `sigma_*^2(Pi)` is
  non-increasing in `Pi` on the sampled grid — **consistent** with
  Theorem 7.2;
* matched zero-frequency power, §6.1 (Prop 7.7(b)): ordered;
  `p_matched_power(tau)` is non-increasing in `tau` — **consistent**
  (this is the ordering behind Theorem 6.6);
* matched variance, §6.2 (Prop 7.7(c)): *not* ordered (spectra
  cross); no monotonicity is predicted, and the curve indeed humps
  (`Pmax = 0.008333` at `tau = 1` for `Sig = 0.01`, `v = 0.05`) —
  **consistent**, and it is the hump that lets this family window
  while Corollary 7.3 forbids windows along ordered sweeps.

What this probe is: a numerical consistency check of the
monotonicity predictions that §7.1–§7.2 make for these three scalar
optimal-error curves. What it is not: a test of Theorem 7.6. No
garbling is constructed, no spectra are compared, and the
equivalence of the orderings (causal / spectral / pathwise) is not
exercised. A monotone matched-variance curve would not have
refuted Prop 7.7(c) either (Proposition 7.13: ordering is
sufficient, not necessary); the observed hump is simply what the
text leads one to expect.

## What this does NOT establish

* No multivariate or two-parameter classification theory. The
  thesis's theorems are about one-parameter sweeps; a 2D map of
  scalar classes inherits no theorem of its own.
* No proof of anything: all boundaries are grid-resolution
  numerics from the float scan, subject to the resolution limits
  documented in `analyse`.
* No statement about multivariate filters, joint estimation, or
  any system beyond the scalar families already in the repo.
* The ordering probe does not test Theorem 7.6 (see above); it
  checks three monotonicity predictions on scalar curves.
