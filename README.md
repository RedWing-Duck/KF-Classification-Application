# KF-Classification-Application

Apply the Holder failure-set classification to scalar OU / Kalman filters:
a classifier tool, third-party filter audits, and application pilots.

## What the tool does

Take a scalar stationary linear filter of an Ornstein–Uhlenbeck signal,
described by a gain family `theta -> G(theta)`, and a fixed error-variance
tolerance `R2`. As the swept parameter `theta` varies, the filter's
steady-state error variance traces a curve `sigma2(theta)`. The **failure
set** is

```
F(R2) = { theta : sigma2(theta) > R2 }
```

— the parameter values at which the filter fails its tolerance.

This tool returns the **shape** of that failure set, computed from the
curve's finite signature (endpoint limits, turning-point values, and the
two approach directions), using the Theorem 2.2 construction of the
thesis:

- **Empty** — the filter meets its tolerance everywhere
- **All** — it fails everywhere
- **lower ray** — it fails for small `theta`, up to a crossing
- **upper ray** — it fails for large `theta`, from a crossing on
- **two rays** — it fails at both ends and passes in the middle
- **window** — it fails only inside a bounded interval: it can pass a
  spot check on both sides of the window and still fail in between
- **mixed** — a ray combined with one or more bounded windows

It also returns the failure components (the actual `theta` intervals),
the turning points, and the endpoint limits with their approach
directions.

The underlying model, for a constant gain `G` and precision `Pi`, is

```
sigma2(G, Pi) = (sig + G^2 / (2 * Pi)) / (lam + G)
```

with the thesis worked-example defaults `lam = 1`, `sig = 0.01`.

### Sweeps included

| sweep      | swept parameter | gain family                          |
|------------|-----------------|--------------------------------------|
| `prior`    | `Pi_0`          | `G = c * Pi / (Pi + Pi_0)`           |
| `coupling` | `c`             | `G = c * Pi / (Pi + Pi_0)`           |
| `hill`     | `Pi_0`          | Hill-type gain                       |
| `tanh`     | `Pi_0`          | tanh-saturating gain                 |
| `exp`      | `Pi_0`          | exponential-saturating gain          |
| `precision`| `Pi`            | `G = c * Pi / (Pi + Pi_0)`           |
| `hill_precision` | `Pi`      | Hill gain `G = c / (1 + (Pi_0 / Pi)^n)`, `n = 2` |

The `hill_precision` sweep — the Hill gain carried by the
precision sweep — is the thesis's mixed-class family
(Theorem 5.12 / Proposition 5.13): the fixed-`Pi` gain sweeps
above can never produce a window or a mixed class
(Theorem 4.1), while this sweep realises the mixed class
`(1, 0, 1)` (at `Pi_0 = 20`, `R2 = 0.0099`, among others).

### Certified turning-point scan

For the sweeps above, `kfclass.interval.analyse_certified` re-runs the
turning-point scan with interval arithmetic and outward rounding,
so that "no turning point in this range" becomes a proved
statement inside the scanned range instead of a sampled one:
every region it reports certified empty provably contains no
turning point, and every turning point lies in a returned
enclosure or in a region explicitly reported unresolved. The
guarantee is conditional on the interval derivative
implementations being correct interval extensions of the
closed-form derivatives, and the endpoint limits remain
uncertified float evaluations — the exact wording, the design,
and the results (including the tanh/exp underflow tails, which
come back unresolved rather than certified) are in
[audits/INTERVAL-CERTIFICATION.md](audits/INTERVAL-CERTIFICATION.md).

## Install and run

Requires Python 3 with `numpy` and `scipy` (`pytest` for the tests):

```sh
pip install -r requirements.txt
```

Classify a failure set:

```sh
python -m kfclass.cli classify --sweep prior --Pi 60 --R2 0.008610330811826106
```

Print only the finite signature of a sweep curve:

```sh
python -m kfclass.cli signature --sweep prior --Pi 60
```

Add `--json` to `classify` (or `signature`) for machine-readable output.

### Worked example (verified output)

The command above is Proposition 4.3, case P2 of the thesis, at the
recorded tolerance `R2 = 0.008610330811826106`. Its actual output:

```
sweep: prior  (Pi=60, Pi0=1, c=1)
R2 = 0.008610330812
class: two rays
failure components (theta):
  (1e-250, 12.02343302)
  (239.733999, 1e+250)
L_minus (theta -> 0)   : 0.009166666667  (approach: below)
L_plus  (theta -> inf) : 0.01  (approach: below)
limit check            : [True, True]
turning points:
  min at theta = 64.16198487, sigma2 = 0.008053994957
critical values: 0.009166666667, 0.01, 0.008053994957
```

Reading it: at this tolerance the filter fails for small `Pi_0` and for
large `Pi_0`, and passes in between — a two-ray failure set. The failure
components match the verification record (`t8_3.json`) for this case.

### Reproduction and tests

```sh
python examples/prop42_reproduction.py   # Prop 4.3 P1/P2/P3 + Prop 4.5 rows vs the verification record
python -m pytest tests/                  # the same rows as pytest cases, plus model sanity tests
```

At v0 the reproduction script matches the verification record on
27/27 rows, and the test suite passes 17/17. With the v0.2 audits
(Epstein 2008, Sinopoli 2004, Mo & Sinopoli 2008, and the five
reference audits listed in the roadmap), the Phase 2 interval
certification, the 2026-12-09 approach-direction fix, and the
accepted DarkSnail reciprocal audit and bridge vectors, the
residual fixes from DarkSnail's HEAD re-run (finding 4 sub-claim
(ii), the off-midpoint narrow-window witness, and the analyse()
performance regression), and the thesis-alignment fixes from
DarkSnail's Final-1.1 audit (the factored Proposition 5.8
precision derivative, the Hill Π = 1e160 ratio evaluation, the
Proposition 6.7 closed form, and the citation sync to the final
thesis numbering), the full
suite is now 254 tests, all passing (including the 2026-12-09
review-fix regression tests; see
audits/REVIEW-FIXES-2026-12-09.md,
audits/INTERVAL-CERTIFICATION.md, and
audits/THESIS-ALIGNMENT-FIXES-2026-12-09.md).

## Source and credit

- Thesis: John Holder (2026). Concept DOI:
  [10.5281/zenodo.23439074](https://doi.org/10.5281/zenodo.23439074)
- Verification repository (the classifier code in `kfclass/core.py` is
  adapted from its Task 8 classifier, `classification/t8_common.py`, and
  the test rows come from its `classification/results/t8_3.json`):
  https://github.com/RedWing-Duck/Bounded-Failure-Window

## Applications

- **Filter audit / diagnostic.** Run the classifier over a published or
  in-house scalar filter model across a parameter sweep. A window,
  two-ray, or mixed class is a concrete, checkable finding about where
  that filter fails — including failures that spot checks at single
  parameter values would miss.
- **Tuning.** The class tells an engineer more than pass/fail at one
  setting: a threshold says where the safe side is, a window says which
  band to avoid or jump over, and two rays say the safe region is in
  the middle.
- **Benchmark for new filter methods.** New scalar filter designs can be
  run through the same classification, so their failure behaviour is
  reported in a common, comparable form instead of a single error number.

## Status and scope

Honest limits, stated plainly:

- **Scalar only.** The classification covers scalar stationary linear
  OU filters. Real systems are usually multivariate; the honest use
  here is on genuinely scalar channels or subsystems, or on scalar
  reductions used as a diagnostic — not as a claim about a full
  multivariate system.
- The classes are computed by the thesis Theorem 2.2 construction from
  the curve's finite signature, located numerically (root-finding on a
  pre-registered grid, as in the source verification work).
- **Some class sets in the thesis rest on numerical evidence, not
  proof** — in particular the class sets of sampled relays and
  two-stage gains. This tool computes; it does not by itself prove.
- v0 is a command-line tool and a small Python package. There is no
  GUI and no plotting yet.

## Roadmap

- **v0.2 — third-party model audits.** Apply the classifier to
  published scalar filter models by other authors and publish short,
  checkable audit notes (the pattern already used for the DSM Kalman
  filter benchmark in the thesis work).
  - ✅ First audit complete: Epstein, Shi, Tiwari & Murray (2008),
    Example 14 — the paper's published `Pbar = 1.519`, `kmin = 2`,
    `kmax = 3`, and `X* = 1.7174` at tolerance `M = 6.25` all
    reproduced from its published parameters, with an honest
    analogue reading in classification terms:
    [audits/EPSTEIN-2008-AUDIT.md](audits/EPSTEIN-2008-AUDIT.md)
    (code in `audits/epstein2008.py`, runnable check
    `python audits/run_epstein2008.py`).
  - ✅ Second audit complete: Sinopoli, Schenato, Franceschetti,
    Poolla, Jordan & Sastry (2004), scalar case — the published
    critical arrival probability `lam_c = 0.36` for `A = −1.25`,
    `C = 1`, `Q = 1`, `R = 2.5` reproduced exactly, the MARE bound
    curve and Monte Carlo of the random recursion computed, and
    the finite-tolerance classification edges `lam*(R2)` shown
    decreasing to `lam_c` as `R2` grows:
    [audits/SINOPOLI-2004-AUDIT.md](audits/SINOPOLI-2004-AUDIT.md)
    (code in `audits/sinopoli2004.py`, runnable check
    `python audits/run_sinopoli2004.py`).
  - ✅ Counterexample harness set up, first-run verdict
    **established**: Mo & Sinopoli (2008), Section V — for
    `A = diag(2, −2)` with rank-one `C = [[1,1],[1,1]]`, the
    published critical value `pc = 15/16` (not the naive `3/4`)
    was tested against a `C = I` control; the deterministic MARE
    pattern and a Monte Carlo probe both reproduce the published
    contrast:
    [audits/MO-SINOPOLI-2008-SETUP.md](audits/MO-SINOPOLI-2008-SETUP.md)
    (code in `audits/mo_sinopoli2008.py`, runnable harness
    `python audits/run_mo_sinopoli2008.py`).
  - ✅ Reference audit: Schenato, Sinopoli, Franceschetti, Poolla
    & Sastry (2007) — the Theorem 5.3 critical-probability bounds
    `p_min` / `p_max` recomputed; the scalar example
    (`|A| = 1.1`, printed `nu_c = 0.173`) matches the formula
    value 0.17355 as a truncation, and for the Mo & Sinopoli
    eigenvalues the bracket is `[0.75, 0.9375]`, its upper end
    exactly the `pc = 15/16` above:
    [audits/SCHENATO-2007-AUDIT.md](audits/SCHENATO-2007-AUDIT.md)
    (code in `audits/schenato2007.py`, runnable check
    `python audits/run_schenato2007.py`).
  - ✅ Reference audit: Censi (2009), Proposition 1 — the two
    critical values `1 − 1/a²` (for `E[e²]`) and `1 − 1/|a|`
    (for `E|e|`) verified at `a = 2`: the MARE pattern splits at
    `gamma_c = 0.75`, and a Monte Carlo of the actual error at
    `gamma = 0.6` shows `E|e|` settled while `E[e²]` is not —
    the failure set depends on the error functional:
    [audits/CENSI-2009-AUDIT.md](audits/CENSI-2009-AUDIT.md)
    (code in `audits/censi2009.py`, runnable check
    `python audits/run_censi2009.py`).
  - ✅ Reference audit: Saho (2016) — the Benedict–Bordner and
    Kalata alpha-beta gain relations and the printed stability
    region verified; the variance index derived from the paper's
    filter equations (its Eq. (5) is fragmented in the PDF text
    layer) and the printed design value `beta = 0.417` at
    `a_d = 0.3` reproduced by minimising the paper's objective:
    [audits/SAHO-2016-AUDIT.md](audits/SAHO-2016-AUDIT.md)
    (code in `audits/saho2016.py`, runnable check
    `python audits/run_saho2016.py`).
  - ✅ Reference audit: Becker, kalmanfilter.net Example 6 — the
    scalar constant-value Kalman filter re-run on the page's
    printed measurement sequence; its five headline values
    (`K_1`, `K_2`, `K_10`, `p(10,10)`, `x_hat(10,10)`) reproduce
    at the page's displayed precision, a transient-only
    calibration check of the scalar KF arithmetic:
    [audits/BECKER-EXAMPLE6-AUDIT.md](audits/BECKER-EXAMPLE6-AUDIT.md)
    (code in `audits/becker_example6.py`, runnable check
    `python audits/run_becker.py`).
  - ✅ Reference audit: ControlSystems.jl `alpha_beta` /
    `alpha_beta_gamma` documentation — all printed worked
    examples reproduce from the documented formulas (Kalata
    defaults shared with the Saho audit; `gamma = beta²/(2 alpha)`;
    critically damped triple at `s = 0.9`); one discrepancy
    inside the page (its stated bound `beta <= 2 − alpha` vs its
    Kalata default above `alpha ≈ 0.928`) is recorded in the note:
    [audits/CONTROLSYSTEMS-JL-AUDIT.md](audits/CONTROLSYSTEMS-JL-AUDIT.md)
    (code in `audits/controlsystems_jl.py`, runnable check
    `python audits/run_controlsystems.py`).
  - ✅ Reciprocal audit (Tier 3 bridge exchange): DarkSnail's
    `netsnail` and `lob-triad` fixed-gain EMA filters (gains
    0.92/0.08 and 0.95/0.05) and their packet-burst drop horizons,
    audited with this repository's classifier — the closed-form
    AR(1) EMA MSE matches the discrete Lyapunov solution, the gain
    sweep certifies a two-rays failure topology with no hidden
    interior window, and the gated-EMA variance shrinkage under
    persistent timing gaps is quantified:
    [audits/DARKSNAIL-NETSNAIL-LOB-AUDIT.md](audits/DARKSNAIL-NETSNAIL-LOB-AUDIT.md)
    (code in `audits/darksnail_netsnail_lob.py`, runnable check
    `python audits/run_darksnail_netsnail_lob.py`). The bridge
    contract vectors for DarkSnail's CC0-1.0 Rust/WASM32 port live
    in [bridges/](bridges/) (`kf_reference_vectors.json` with its
    generator and verifiers); this repository remains AGPL-3.0.
  - ✅ Third-party audit: Crouse (2023) — the process-noise
    scale-factor design of the FUSION 2023 paper (the paper itself
    supplied by the author); both of his cost functions, the
    asymptotic constant-acceleration MSE and the 200-step
    trajectory peak, swept over `q` and classified at tolerances
    300/350/400/800: his minimum gain recovered as the
    tolerance-400 lower-ray edge (`q = 77.78` asymptotic,
    `q = 8.10` trajectory), a largest usable `q` appearing at
    tighter tolerances, and the Sudano tracking-index root
    structure documented:
    [audits/CROUSE-2023-AUDIT.md](audits/CROUSE-2023-AUDIT.md)
    (code in `audits/crouse2023.py`, runnable check
    `python audits/run_crouse2023.py`).
- **Applications of other thesis aspects.**
  - ✅ Correlated noise (thesis §6): both normalisations recomputed
    from the thesis equations — §6.2 matched variance gives the
    optimal filter a bounded window ((0.145898, 6.854102) at
    R² = 0.40, peak 0.50 at τ = 1/λ), §6.1 matched power gives only a
    lower ray, and the thesis's worked values P(1) = 0.0098039 and
    P(10) = 0.0067813 reproduce exactly:
    [applications/CORRELATED-NOISE-S6.md](applications/CORRELATED-NOISE-S6.md)
    (code in `applications/correlated_noise.py`, runnable check
    `python applications/run_correlated_noise.py`).
- **v0.3 — a real-data pilot.** One real scalar dataset, end to end:
  fit the OU/filter model, sweep, classify, and report what the
  failure-set shape says about that system.

## License

GNU Affero General Public License v3.0 (AGPL-3.0) — see
[LICENSE](LICENSE). Copyright (c) 2026 John Holder.
