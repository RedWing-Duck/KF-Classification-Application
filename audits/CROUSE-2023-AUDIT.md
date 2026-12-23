# Audit: Crouse (2023), mismatched-filter MSE expressions and process-noise scale-factor design

**Paper:** D. F. Crouse, "Mismatched Filter Design Applied to 1D
and 2D Sinusoidal Models", *Proceedings of the 26th International
Conference on Information Fusion (FUSION 2023)*, Charleston, SC,
2023, pp. 1-8. DOI 10.23919/FUSION52260.2023.10224097.
Copy used: supplied by the author (email, 2026-12-22), who also
pointed to the slice audited here: the MSE as the process noise
scale factor varies, at a fixed number of steps.

**What this is:** a v0.2 third-party audit for this repository,
and a showcase application. The paper's explicit MSE and bias
expressions were implemented as printed, both of its 1D design
cost functions were swept over the scale factor `q`, and the
failure set of each cost was classified at four tolerances.
Code: `audits/crouse2023.py`; runnable check:
`python audits/run_crouse2023.py` (writes
`audits/crouse2023_results.json`); tests:
`tests/test_crouse2023.py`.

## What the paper publishes

The paper derives, for a constant-gain linear filter running on
a deterministic trajectory it does not model, recursive
expressions for the bias and the MSE matrix of the filter error
(Section IV, Eqs. (17)-(27)), with closed asymptotic forms for a
constant input: the bias `(A - I)^{-1} B a` (Eq. (22)) and the
MSE matrix from a Sylvester equation (Eq. (28)), where
`A = (I - W H) F` and `B = I - W H`. Section V turns those
expressions into a design procedure for the scalar scale factor
`q` multiplying the process-noise covariance (Eq. (8)): choose
`q` to minimise the position MSE (a maximum gain), or choose
`q` so the position MSE equals the measurement variance (a
minimum gain). Section VII-A works the procedure on a 1D
sinusoid tracked by a DCWNA filter.

**The paper publishes no numeric gain values for the 1D
example.** Its Fig. 2b plots position RMSE curves over the
200-step trajectory for the min-MSE and MSE = R gains (each in
a trajectory version and a maximum-acceleration version) and
for Sudano's gain. The text states two qualitative conclusions:
Sudano's solution "is generally worse than just connecting the
measurements", and "the asymptotic solutions have nearly
identical performance to the optimal solution". Those
statements, plus the internal consistency of the machinery, are
what this audit checks. Nothing below is presented as a
reproduction of a Crouse number, because there is no published
number to reproduce.

## Setting

All parameters are the paper's (Sections III and VII-A):
DCWNA model, `F = [[1, T], [0, 1]]`,
`Q(q) = q [[T^3/3, T^2/2], [T^2/2, T]]`, position-only
measurements with `H = [1, 0]`, `T = 1` s, measurement variance
`R = 400` (20^2, m^2). The sinusoid has amplitude
`rho = 9.8` m, frequency `omega = 1` rad/s, `v0 = 10` m/s,
`p0 = 0`, phase 0, and runs 200 steps; its peak acceleration
`rho omega^2 = 9.8` m/s^2 is the constant worst-case input of
the asymptotic problem (Eq. (4)). The trajectory is the
paper's Eqs. (32)-(33) as printed: position
`x(t) = p0 + v0 t + rho sin(omega0 + omega t)`, velocity
`v0 + rho omega cos(omega0 + omega t)`. With the paper's
parameters the velocity at `t = 0` is therefore
`v0 + rho omega = 19.8` m/s, not 10 m/s: `v0` is the constant
drift term in the printed equation, and this audit implements
the equation as printed. The phase convention is not
cosmetic. Replacing `rho sin(omega t)` by
`rho (1 - cos(omega t))`, the form whose initial velocity
really is 10 m/s, moves the trajectory minimum to 183.3 at
`q` near 1.49 (checked independently of the build). Nothing
in the paper supports that form; it is recorded here only to
show why the printed equation is the one used. The gain `W(q)` is the
steady-state Kalman gain of the assumed model, from the
posterior Riccati equation (Eq. (30)) with `W = P H' R^{-1}`
(Eq. (31)).

Two cost functions are swept over `q` in `[1e-11, 1e9]`:

- **Asymptotic cost:** the position MSE under the constant
  9.8 m/s^2 input held forever, from Eq. (22) and the Sylvester
  equation (28) (computed in the decomposed form
  `M = Cov + b b'`, with `Cov = A Cov A' + W R W'`).
- **Trajectory-peak cost:** the paper's finite-duration
  procedure (Section V) on the actual sinusoid. The MSE matrix
  starts at the no-maneuver asymptotic solution for that `q`,
  the bias starts at zero, and Eqs. (20) and (26) propagate
  both along the trajectory inputs `a_{k-1} = x_k - F x_{k-1}`
  (Eq. (12)). The cost is the maximum position MSE over the
  200 steps.

## What was computed

**Asymptotic cost.** The curve is U-shaped in `log q`, with
minimum **291.2611** at **q = 346.2022**. As `q -> 0` it blows
up (MSE at `q = 1e-9` is 3.8e13; the asymptotic bias, not the
noise, dominates). As `q -> infinity` it approaches `R = 400`
from below: 399.4899 at `q = 1e6`, 399.9995 at `q = 1e9`.

**Trajectory-peak cost.** Also U-shaped in `log q`, with
minimum **256.1944** at **q = 70.5636**. At that gain the peak
is reached at step 3 of 200, an early transient: the curve
starts at 203.3860 and ends at 203.9656, and the step-3 peak
sits about 26% above both.

**Failure sets.** For tolerance `tau`, the failure set is
`{q : cost(q) > tau}`, with edges refined by bisection.
Shapes are named in this repository's taxonomy.

| tolerance | asymptotic cost | trajectory-peak cost |
|---|---|---|
| 800 | lower ray, edge 29.3550 | lower ray, edge 0.7029 |
| 400 | lower ray, edge 77.7846 | lower ray, edge 8.1005 |
| 350 | two rays, edges 105.6737 and 4318.8883 | two rays, edges 12.8842 and 4328.7460 |
| 300 | two rays, edges 202.7180 and 694.3120 | two rays, edges 23.7920 and 793.5231 |

At tolerances 350 and 300 the pass set is the bounded window
between the two edges: for the asymptotic cost, `q` in
[105.6737, 4318.8883] at tolerance 350 and [202.7180, 694.3120]
at tolerance 300; for the trajectory cost, [12.8842, 4328.7460]
and [23.7920, 793.5231]. At tolerance 400, Crouse's own
connecting-the-dots line, and at 800, only the low side fails:
any `q` above the single edge passes, because both costs
approach 400 from below and never cross it again.

## The two costs compared

![Both Crouse cost curves over log q, with the 300, 350, and 400 tolerance lines](crouse-two-cost-showcase-2026-12-22.png)

The two cost functions answer different questions, and the
computed numbers keep them separate. The asymptotic cost holds
the worst-case acceleration constant forever, so its bias term
accumulates without relief; the trajectory cost runs the
actual sinusoid, whose acceleration changes sign twice per
period, over a finite 200 steps, and reports the worst single
step. Three differences follow from the numbers.

- **The trajectory problem is easier, and wants a smaller
  gain.** Its minimum, 256.1944, sits 35.07 (about 12%) below
  the asymptotic minimum, 291.2611, and its argmin,
  q = 70.5636, is about a factor of 5 below the asymptotic
  argmin, q = 346.2022.
- **The low-side edges differ by a factor of about 8 to
  42.** At
  tolerance 400 the trajectory cost passes from q = 8.1005 up,
  the asymptotic cost only from q = 77.7846; at tolerance 800
  the edges are 0.7029 against 29.3550, a factor of about 42.
  A gain that is far too small for the constant-input problem
  can still track the sinusoid, because the sinusoid's bias
  oscillates instead of accumulating. Designing to the
  asymptotic cost on the low side is conservative by a
  factor of about 8 to 10 at tolerances 300 to 400, and by a
  factor of about 42 at tolerance 800.
- **The high-side edges nearly coincide at tolerance 350,
  less so at 300.** At tolerance 350
  the upper edges are 4318.8883 (asymptotic) and 4328.7460
  (trajectory), within 0.3% of each other; at tolerance 300
  they are 694.3120 and 793.5231, about 14% apart. The mechanism is shared: at
  large `q` both costs are governed by the measurement-noise
  floor and approach 400 from below. At `q = 1e6` the two
  costs agree to seven significant digits (399.4899), because
  there the trajectory MSE curve is flat in time (step 0, peak
  and final values all 399.4899) and its peak is the
  asymptotic value.

The shapes, though, agree at every rung: lower ray at 800 and
400, two rays at 350 and 300, for both costs. What changes
between the two problems is where the edges sit, not what kind
of failure set the sweep produces. In classification terms,
Crouse's two published criteria are two points on this
picture: his minimum gain (MSE = R) is the tolerance-400
lower-ray edge (q = 77.7846 asymptotic, q = 8.1005
trajectory), and his maximum gain (min MSE) is the argmin
(q = 346.2022 asymptotic, q = 70.5636 trajectory). Neither
criterion names the upper edge that appears at tolerances
between the minimum and 400: at tolerance 350, for instance,
there is also a largest usable `q` (4318.8883 asymptotic,
4328.7460 trajectory), above which the filter fails again by
trusting the measurements too much.

## Verification

- **Gain machinery.** The posterior covariance used for the
  gain satisfies Eq. (30) with relative residual at most
  6.5e-15 over the tested `q` values, and the Eq. (31) gain
  agrees with the prior-form Kalman gain to 2.6e-14.
- **Two-route agreement (asymptotic cost).** The Sylvester
  route (Eq. (28), decomposed) and direct iteration of the
  recursions (20) and (26) to convergence agree to a maximum
  relative difference of 3.7e-16 at `q` in {10, 100, 346.2,
  1000}.
- **Limits.** `q -> 0` blow-up and the approach to 400 from
  below are as tabulated above; both are checked in the
  runner.
- **Fig. 2b qualitative ordering.** Evaluated on the
  trajectory, the four Crouse gain variants give peak position
  RMSE 16.006 (trajectory min-peak gain), 20.000 (trajectory
  peak = R gain, at the dots line by construction), 16.644
  (maximum-acceleration min-MSE gain) and 16.009
  (maximum-acceleration MSE = R gain); mean RMSE 14.821,
  12.757, 16.413 and 14.918 respectively, all below the dots
  line at 20. The maximum-acceleration min-MSE peak RMSE is
  within 4.0% of the trajectory-optimal one, consistent with
  the paper's "nearly identical performance" statement.
  Sudano's gain (below) gives peak RMSE 26.397 and mean RMSE
  21.466, above the dots line at 128 of the 201 time points
  (63.7%, counting step 0), consistent
  with the paper's "generally worse than just connecting the
  measurements".
- **Monte Carlo spot check (trajectory cost).** With 20,000
  trials per point and the analytic initialisation (initial
  error drawn from the no-maneuver steady covariance), the
  simulated position MSE at the analytic peak step agrees
  with the recursion: at `q = 3.0`, 536.372 against 538.157
  (0.33%, z = 0.55); at `q = 8.1005`, 399.535 against 400.000
  (0.12%, z = 0.15); at `q = 70.5636`, 257.539 against
  256.194 (0.52%, z = 0.53).

## Sudano's gain: a root-selection note

Sudano's gain comes from matching the tracking indices
`TI21 = rho^2 T^4 omega^4 / R = 0.2401` (Eq. (39)) and
`TI22 = 4 alpha beta^2 / (2 - 4 alpha + beta)` (Eq. (40)),
with `beta(alpha)` from Eqs. (37)-(38). Implemented as
printed, that equation is less tame than the paper's summary
("find the first zero crossing") suggests. `Theta` in
Eq. (38) passes through zero near `alpha = 0.0656`, so
`beta` has a pole there; and `TI22` itself has a pole near
`alpha = 0.8714`, where its denominator vanishes. Filtering
out both poles leaves exactly two genuine roots:
`alpha = 0.0672, beta = 1.7677` (peak trajectory RMSE 96.135)
and `alpha = 0.3059, beta = 0.5006` (peak RMSE 26.397, mean
21.466). Only the second matches the paper's Fig. 2b
description of Sudano's solution, so this audit uses it, and
says so: the selection is outcome-based, made against the
paper's own published description, and both roots are
reported here and in the results file so the choice can be
checked. Plainly, the pick departs from the procedure as the
paper prints it: Crouse's summary says to evaluate
`TI22 - TI21` on a scan of `alpha` upward and take the first
zero crossing, and the first genuine root on that scan is
`alpha = 0.0672`, the one this audit does not use. Either the
printed summary is looser than the procedure actually used,
or Eqs. (37)-(38) as printed contain a typo that moves the
roots; the paper alone cannot distinguish those, so this
audit follows the paper's published Fig. 2b behavior and
flags the disagreement instead of hiding it.

## Scope note

`q` here is the filter's own design parameter, not a
truth-side mismatch parameter, and this sweep is not a
causally ordered garbling family. The classification above
describes the shape of Crouse's cost curves; it does not by
itself certify miscalibration in the thesis sense. What it
certifies is narrower and still useful: for this design
problem, the set of usable scale factors is an unbounded
interval at loose tolerances and a bounded window at tight
ones, its edges are computable by root-finding on the paper's
own expressions, and the two published design criteria sit
inside that picture as the tolerance-400 lower edge and the
argmin.

## Limits of this audit

- **The 2D example is not audited.** Section VII-B (2D
  weaving trajectory, DCWPA second-order model) is out of
  scope here; only the 1D DCWNA example of Section VII-A is
  computed.
- **Fig. 2b is checked qualitatively, not pointwise.** The
  paper publishes curves, not numbers; this audit checks the
  two stated qualitative conclusions and the internal
  consistency of the machinery, and is explicit that no
  published gain value is reproduced.
- **Sudano's root selection is outcome-based**, as detailed
  above. The pole structure of Eqs. (37)-(40) is reported as
  found in the printed formulas.
- Crouse did not use, endorse, or comment on the
  classification reading; the framing is this repository's,
  applied to his published expressions. (He did supply the
  paper and point to the `q` slice, in correspondence on
  2026-12-22.)

## Showcase paragraph (approved 2026-12-22; published on the showcase page as Test 6)

> Crouse (2023) designs a tracking filter's process noise by
> sweeping one number: the scale factor `q` on the
> process-noise covariance, scored by explicit MSE expressions
> he derives for a mismatched filter. His route gives two
> design points, a minimum gain where the MSE equals the
> measurement variance and a maximum gain where it is
> minimised. The classification route gives the whole picture
> around those points. At his connecting-the-dots tolerance
> the failure set in `q` is a lower ray whose edge is his
> minimum gain (q = 77.78 for the constant-acceleration
> cost, q = 8.10 for the peak cost on his 200-step sinusoid).
> Tighten the tolerance and a second ray appears: there is
> also a largest usable `q` (4318.89 and 4328.75 at tolerance
> 350), which neither of his criteria names. One criterion
> picks the lower crossing and the other picks the optimum;
> neither asks where the cost climbs back over a tighter
> tolerance on the high side. The same classification runs
> on both of his cost functions, the asymptotic
> constant-acceleration MSE and the trajectory peak, and the
> shapes agree at every tolerance tested while the low-side
> edges move by a factor of about 8 to 42, which quantifies,
> as this audit's own finding, how much more conservative
> the asymptotic design is on the low side. (The word
> "conservative" is this audit's, not the paper's; the paper
> reports the two designs performing nearly identically in
> 1D and does not draw the low-side comparison.) What it does
> not give: a better optimum. His minimum is his minimum;
> the classification adds the map of where the failures are,
> on both sides, from his expressions themselves.
