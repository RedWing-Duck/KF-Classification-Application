# Audit: ControlSystems.jl, alpha-beta and alpha-beta-gamma gains

**Source:** ControlSystems.jl documentation, "Design methods"
(synthesis) page, sections on `alpha_beta` and
`alpha_beta_gamma`,
https://juliacontrol.github.io/ControlSystems.jl/dev/lib/synthesis/
(page opened and read in full for this audit).

**What this is:** a v0.2 reference audit for this repository.
ControlSystems.jl is a maintained open-source control library;
its documentation prints the classical alpha-beta(-gamma) gain
relations together with worked numeric examples. This audit
implements the documented formulas and checks every printed
number. Code: `audits/controlsystems_jl.py`; runnable check:
`python audits/run_controlsystems.py`; tests:
`tests/test_controlsystems_jl.py`.

## What the page publishes

- `alpha_beta(alpha, Ts; beta = ...)`: the default `beta` is the
  **Kalata relation** `beta = 2(2 − alpha) − 4 sqrt(1 − alpha)`
  (the page states the function's validity condition
  `0 < beta <= 2 − alpha`), and a critically damped design is
  offered: `alpha = 1 − s²`, `beta = (1 − s)²`.
- `alpha_beta_gamma(alpha, Ts; beta = ..., gamma = ...)`: the
  same Kalata default for `beta`, the default
  **`gamma = beta² / (2 alpha)`**, and a critically damped design
  `alpha = 1 − s³`, `beta = (3/2)(1 − s)²(1 + s)`,
  `gamma = (1 − s)³`.
- Two worked examples, quoted from the page: "If α = 0.5, then
  β ≈ 0.1716 and γ ≈ 0.0294", and "for s = 0.9 we get
  α = 0.271, β = 0.0285 and γ = 0.001. For α = 0.271, the default
  choice of β and γ are β = 0.0427 and γ = 0.0034 respectively."

## What was recomputed, and what matched

All six printed numbers reproduce from the page's own formulas,
at the page's displayed precision (four decimals):

| printed | computed | formula |
|---|---|---|
| β ≈ 0.1716 at α = 0.5 | 0.171573 | Kalata |
| γ ≈ 0.0294 at α = 0.5 | 0.029437 | γ = β²/(2α) |
| α = 0.271 at s = 0.9 | 0.271 | 1 − s³ |
| β = 0.0285 at s = 0.9 | 0.0285 | (3/2)(1−s)²(1+s) |
| γ = 0.001 at s = 0.9 | 0.001 | (1−s)³ |
| β = 0.0427 at α = 0.271 | 0.042740 | Kalata |
| γ = 0.0034 at α = 0.271 | 0.003370 | γ = β²/(2α) |

The Kalata relation is **not** re-implemented here: it is
imported from the Saho (2016) audit (`audits/saho2016.py`), where
the same relation is audited against its original publication —
one implementation, two independent published sources agreeing
on it, which is itself a small cross-check. The critically
damped alpha-beta design at `s = 0.9` gives `(α, β) = (0.19,
0.01)`, and the Kalata default satisfies the page's stated
condition `0 < β <= 2 − α` throughout (0, 1).

One convention warning from the page is worth carrying into any
future comparison: the page notes that some other references
write the acceleration update with `2γ` where this library uses
`γ`, i.e. the gamma gain's definition differs by a factor of two
between conventions. The numbers above are in the page's
convention.

**One discrepancy inside the page's own documentation, recorded
rather than adjusted away.** The page states the condition
`0 < β <= 2 − α` for `alpha_beta`, but its own default — the
Kalata relation — satisfies that condition only up to
`α = 4√3 − 6 ≈ 0.9282`: at `α = 0.95` the Kalata default gives
`β = 1.2056`, above the stated bound `2 − α = 1.05`. (The Kalata
curve stays inside Saho's stability region
`0 < β < 4 − 2α` on the whole interval — the two sources state
different bounds, and the library's stated bound is the tighter
one near `α = 1`.) Whether the page's condition is meant only
for user-supplied `β` values is not stated on the page; the
audit simply records that the printed default and the printed
condition disagree for `α ≳ 0.93`. None of the page's printed
worked examples is affected — they all sit at `α <= 0.5`, well
inside the agreement range.

## The classification reading

None beyond cross-reference, and the audit does not invent one.
The page publishes gains only — no noise model, no error
variances, no thresholds — so there is no failure boundary to
classify. Its value to this repository is as a second,
independent, maintained source for the Kalata gain relation
audited against Saho (2016), and as a worked-example check of
the critically damped design formulas.

## Limits of this audit

- **Documentation, not the library's code.** The audit checks
  the formulas and numbers the documentation page prints; it
  does not install or run ControlSystems.jl itself, and says
  nothing about the library's implementation.
- **Gains only**, as scoped above.
- The ControlSystems.jl authors did not use, endorse, or comment
  on this repository; the page is a public reference, cited as
  one.
