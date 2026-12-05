"""Audit computations for Alex Becker's kalmanfilter.net,
"Kalman Filter book -- 1D Kalman filter, Example 6" (the constant
temperature example): a scalar Kalman filter run for ten steps on
a printed measurement sequence.

Source used for this audit (opened and read in full):
https://www.kalmanfilter.net/kalman1d_pn.html

The example, as the page defines it: the true value is a constant
50 (degrees C); the measurements arrive every 5 seconds and the
page prints them explicitly:

    z = [49.986, 49.963, 50.09, 50.001, 50.018,
         50.05, 49.938, 49.858, 49.965, 50.114]

Initial estimate ``x_hat(0,0) = 60`` with estimate uncertainty
``p(0,0) = 10000``; process noise ``q = 0.0001``; measurement
noise ``r = 0.01``.  The dynamics are the identity (constant
value), so the page's recursion is

    predict:  p_pred = p + q          (estimate carried over)
    update:   K = p_pred / (p_pred + r)
              x_hat = x_hat + K (z - x_hat)
              p = (1 - K) p_pred

The page's worked table prints, among its intermediate values,
the five headline numbers this audit targets:

    K_1 = 0.999999,  K_2 = 0.5,  K_10 = 0.1265,
    p(10,10) = 0.0013,  x_hat(10,10) = 49.999.

What the exact recursion gives, and the tolerances this audit
uses (all discrepancies are the page's own display rounding, and
they are recorded rather than smoothed over):

    K_1  = 0.99999900...   matches 0.999999 to < 1e-6
    K_2  = 0.502487...     the page displays 0.5; agreement is at
                           two decimals (0.50), not beyond
    K_10 = 0.126498...     matches 0.1265 to < 1e-5
    p_10 = 0.001265...     rounds to the printed 0.0013
    x_10 = 49.9984...      the page prints 49.999 (diff 6e-4):
                           the page's worked steps carry ROUNDED
                           intermediate values, and following its
                           own rounded chain at step 10
                           (49.982 + 0.1265 * 0.132) gives 49.9987,
                           which rounds to 49.999.  At least one
                           intermediate printed value does not
                           follow even from the page's own rounded
                           inputs (x_hat(3,3): the page prints
                           50.016; its printed inputs 49.974 and
                           0.3388 give 50.013).

Scope: the page publishes no steady state and no threshold --
this is a transient-only calibration check that this repository's
scalar Kalman filter arithmetic agrees with a widely used public
reference implementation, carried out exactly as that reference
defines it.  Nothing more is claimed.
"""

# Published setup and headline values (kalmanfilter.net Example 6).
X0 = 60.0        # initial estimate x_hat(0,0)
P0 = 10000.0     # initial estimate uncertainty p(0,0)
Q = 0.0001       # process noise
R = 0.01         # measurement noise
TRUE_VALUE = 50.0

# The measurement sequence as printed on the page.
MEASUREMENTS = [49.986, 49.963, 50.09, 50.001, 50.018,
                50.05, 49.938, 49.858, 49.965, 50.114]

PUBLISHED = {
    "K1": 0.999999,
    "K2": 0.5,
    "K10": 0.1265,
    "p10": 0.0013,
    "x10": 49.999,
}


def run_filter(measurements=MEASUREMENTS, x0=X0, p0=P0, q=Q, r=R):
    """Run the page's scalar recursion over the measurements.

    Returns a list of per-step dicts with keys ``k`` (1-based),
    ``z``, ``p_pred``, ``K``, ``x`` (posterior estimate) and
    ``p`` (posterior uncertainty), following the page's
    predict/update equations exactly.
    """
    x, p = float(x0), float(p0)
    rows = []
    for k, z in enumerate(measurements, start=1):
        p_pred = p + q
        K = p_pred / (p_pred + r)
        x = x + K * (z - x)
        p = (1.0 - K) * p_pred
        rows.append({"k": k, "z": float(z), "p_pred": p_pred,
                     "K": K, "x": x, "p": p})
    return rows
