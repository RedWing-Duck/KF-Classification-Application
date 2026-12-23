# What the classification adds, audit by audit

An exact match is the success criterion for an audit: the classification
reading reproduces the published number. This note lays out, for each
completed audit, what the original authors had to do to get their number,
what the classification route gives, and — stated as plainly — what it does
not give. No claim below says any of these authors used, or would endorse,
this reading.

The general claim, from the thesis itself (Holder 2026, Zenodo
10.5281/zenodo.23439074): for a scalar stationary linear OU filter, the
failure-set class at *every* tolerance is fixed by a finite signature
(endpoint limits, turning-point values, two approach directions). The
standard alternative is a sweep: pick a tolerance, sample the parameter,
check, repeat for the next tolerance. The signature replaces the sweep,
and it decides *existence* questions (is there a bounded window at all?)
before any locating step — a coarse sweep can step over a narrow window
without ever seeing it.

Three of the audits below are discrete-time intermittent-observation
models, not continuous OU filters, so for them this is an analogue
application: the object carried over is the failure set and its edge
function, not the thesis's sigma^2 formula itself. The fourth, Crouse
2023, is a different kind of analogue again: a design-parameter sweep
of a filter's own cost function, and its section states that scope
separately.

## Epstein et al. 2008, Example 14

Their route: solve the Riccati equation for Pbar = 1.519, then iterate
h(X) = A^2 X + Q from the endpoints to find, for the one tolerance they
picked (M = 6.25), that the crossing takes kmin = 2 to kmax = 3 drops.

What the classification route adds:

- **All tolerances at once.** Their answer is two integers for one M.
  The edge function k*(X, M) and the critical tolerances
  h_k(Pbar) = 3.067, 5.683, 10.105, 17.579, ... give the crossing count
  for every tolerance: the whole staircase, not one step of it.
- **The dividing point as a closed form.** X* = 1.7174 falls out of
  solving h_2(X) = M directly; it is the edge of the failure set in the
  starting-covariance direction, not a number found by search.
- **The inverse question in one step.** Pick the burst length you can
  tolerate and read off the tolerance, or the arrival rate, that buys it
  (their Corollaries 17–18 contain pieces of this; the edge function is
  the single object both directions read from).

What it does not add: a faster way to get Pbar. That still comes from the
Riccati equation, theirs or anyone's.

## Sinopoli et al. 2004

Their route: a closed-form lower bound on the critical arrival
probability (Thm. 3), an upper bound from an LMI (Cor. 1), and a
coincidence argument — the bounds meet when C is invertible, which pins
lambda_c = 0.36 in the scalar case. Their Fig. 1 plots bounds on E[P]
against lambda, computed pointwise.

What the classification route adds:

- **Finite-tolerance answers, which the critical value alone cannot
  give.** lambda_c = 0.36 only answers "is E[P] bounded at all?" The
  edge function lambda*(R2) answers the engineering question: E[P] <= 50
  needs lambda >= 0.391; E[P] <= 200 needs lambda >= 0.368; and
  lambda*(R2) sinks to 0.36 as R2 grows, so their critical value is the
  infinite-tolerance limit of the edge. One curve, every tolerance —
  read off, not re-solved per point.
- **The shape, not just the point.** In lambda the failure set is a
  lower ray at every finite tolerance. That is a classification
  statement: there is no window and no second ray to miss, at any
  tolerance, and that is known from the edge's monotonicity rather than
  from sampling more lambda values.

What it does not add: in the scalar case their formula is already exact
and closed-form, so there is no shortcut for lambda_c itself. The gain is
the finite-tolerance family around it. (The edges in the audit are
computed from their MARE curve, labelled as such in the audit note.)

## Mo & Sinopoli 2008

Their route: a characterisation of the critical value whose proof runs
through the boundedness of E[16^{t_s}] over gap sequences; the
counterexample (A = diag(2, -2), rank-one C) has pc = 15/16, not the
3/4 the scalar formula gives.

What the classification route adds:

- **A decidable test instead of a proof obligation.** The harness
  (probe + invertible-C control + deterministic MARE pattern) establishes
  the counterexample numerically and isolates the cause: the control
  system, identical except C = I, is critical at exactly 3/4. The
  boundary of the scalar formula is mapped, not just asserted.
- **A warning the classification makes structural.** Two equal-magnitude
  modes coupled through a rank-one measurement behave like a *product*
  threshold (1 - 1/(|mu_1 mu_2|)^2 = 15/16), not a *maximum* threshold
  (1 - 1/max|mu|^2 = 3/4). A scalar audit that does not check eigenvalue
  multiplicity and the rank of C will report the wrong edge with full
  confidence.

What it does not add: a shortcut to pc. The product formula is already
closed-form (it is Schenato's p_max). The value here was verification
and the boundary map, and the note says so.

## Crouse 2023

Their route: explicit MSE and bias expressions for a mismatched
constant-gain filter, then two design criteria on the process-noise
scale factor q for the 1D DCWNA model: choose q so the asymptotic
position MSE equals the measurement variance (his minimum gain), or
choose q minimising the asymptotic position MSE (his maximum gain).
A finite-horizon variant scores the peak position MSE over his
200-step sinusoid instead. The paper itself was supplied by the
author in December 2026.

What the classification route adds:

- **The whole failure set, on both cost functions.** At the
  measurement-variance tolerance the failure set in q is a lower ray
  whose edge is his minimum gain (q = 77.78 asymptotic, q = 8.10
  trajectory peak). At tighter tolerances (350, 300) a second ray
  appears: a largest usable q (4318.89 and 4328.75 at tolerance 350)
  that neither of his criteria names.
- **The comparison quantified.** The failure-set shapes agree at
  every tolerance tested; the low-side edges move by a factor of
  about 8 to 42 between the two cost functions, while the high-side
  edges nearly coincide at tolerance 350 and differ by about 14% at
  tolerance 300.

What it does not add: a better optimum. His minimum is his minimum.
And a scope limit, stated in the audit note: q is the filter's design
parameter, not a truth-side mismatch, so the classification describes
the shape of his cost curves; it does not by itself certify
miscalibration in the thesis sense.

## Where the shortcut is largest

For filters inside the thesis's own scope (scalar, stationary, linear,
OU), the signature is a genuine replacement for sweeping: one finite
computation settles the class at all tolerances, including existence of
windows a sweep can miss. For simulation-validated filters, an
analytic edge computed at design time precedes the simulation step
entirely: it says where the failures are before anything is simulated,
and the simulation then only has to confirm, not search.
