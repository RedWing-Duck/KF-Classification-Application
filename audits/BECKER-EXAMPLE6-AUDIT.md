# Audit: Becker / kalmanfilter.net, Example 6 (constant temperature)

**Source:** Alex Becker, *Kalman Filter from the Ground Up*,
Example 6 of the 1D Kalman filter chapter ("golden" constant
temperature example), https://www.kalmanfilter.net/kalman1d_pn.html
(page opened and read in full for this audit).

**What this is:** a v0.2 reference audit for this repository —
deliberately the smallest one here. kalmanfilter.net is a widely
used public teaching reference for the Kalman filter; this audit
re-runs its flagship scalar worked example exactly as the page
defines it and compares the printed numbers. Code:
`audits/becker_example6.py`; runnable check:
`python audits/run_becker.py`; tests:
`tests/test_becker_example6.py`.

## What the page publishes

A scalar Kalman filter estimating a constant true value of
50 °C. Initial estimate `x_hat(0,0) = 60`, initial uncertainty
`p(0,0) = 10000`, process noise `q = 0.0001`, measurement noise
`r = 0.01`, measurements every 5 seconds, printed explicitly on
the page:

```
z = [49.986, 49.963, 50.09, 50.001, 50.018,
     50.05, 49.938, 49.858, 49.965, 50.114]
```

With constant dynamics the page's recursion is
`p_pred = p + q`, `K = p_pred / (p_pred + r)`,
`x_hat += K (z − x_hat)`, `p = (1 − K) p_pred`, and its worked
table prints five headline values: `K_1 = 0.999999`,
`K_2 = 0.5`, `K_10 = 0.1265`, `p(10,10) = 0.0013`,
`x_hat(10,10) = 49.999`.

## What was recomputed, and what matched

The exact recursion was run on the page's own measurement
sequence. Published vs computed:

| value | page prints | exact recursion | verdict |
|---|---|---|---|
| `K_1` | 0.999999 | 0.99999900 | matches to < 1e-6 |
| `K_2` | 0.5 | 0.502487 | matches at the displayed precision (2 decimals); the page's "0.5" is a coarse display rounding |
| `K_10` | 0.1265 | 0.126498 | matches to < 1e-5 |
| `p(10,10)` | 0.0013 | 0.001265 | rounds to the printed value |
| `x_hat(10,10)` | 49.999 | 49.9984 | within 6e-4; see below |

The one imperfect headline value is the final estimate. The
page's worked steps carry **rounded intermediate values** (for
example it steps from `x_hat = 49.982` with `K = 0.1265`), and
following its own rounded chain at the last step gives
`49.982 + 0.1265 × 0.132 = 49.9987`, which rounds to the printed
49.999; the exact recursion gives 49.9984. The audit encodes a
1e-3 tolerance for this value and records the reason, rather than
reporting an exact match. Similarly, at least one intermediate
printed value does not follow even from the page's own rounded
inputs (`x_hat(3,3)`: printed 50.016; the printed inputs
`49.974 + 0.3388 × 0.116` give 50.013). These are display-level
slips in a hand-worked teaching table; the recursion itself, and
every headline value at its printed precision (with the two
qualifications in the table), reproduce.

## The classification reading

There is none, and the audit does not invent one. The page
publishes no steady state, no threshold, and no failure boundary:
ten steps of a transient. What this audit establishes is a
calibration fact — the scalar Kalman filter arithmetic this
repository relies on (the same predict/update core used in the
Sinopoli and Censi audits' filters) agrees, number for number,
with a widely used independent public reference. That is the
whole claim.

## Limits of this audit

- **Transient only.** Nothing here bears on steady-state
  behaviour, critical probabilities, or the classification.
- **The page's display rounding is part of the record.** Two of
  the five headline values match only at the precision the page
  actually displays; the tolerances in the code say so.
- Becker did not use, endorse, or comment on this repository;
  the page is a teaching reference, cited as one.
