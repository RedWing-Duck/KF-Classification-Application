"""Audit computations for Schenato, Sinopoli, Franceschetti, Poolla
& Sastry (2007), "Foundations of Control and Estimation over Lossy
Networks", Proceedings of the IEEE 95(1):163-193 -- the critical
probability bounds of their Theorem 5.3 / Lemma 5.4 and the scalar
stability example of their Section VI.

Public PDF used for this audit:
https://users.ece.cmu.edu/~brunos/Publications/Lossy%20Networks.pdf

What the paper prints (Theorem 5.3, statement (b), and Lemma 5.4):
for TCP-like protocols there is a critical arrival probability
``nu_c`` for the LQG problem, bracketed by

    p_min = 1 - 1 / max_i |mu_i(A)|^2
    p_max = 1 - 1 / prod_i |mu_i(A)|^2

where the ``mu_i(A)`` are the UNSTABLE eigenvalues of ``A``.  The
critical value equals the lower end when the input matrix ``B`` is
square and invertible (``nu_c = p_min``) and the upper end when
``B`` is rank one (``nu_c = p_max``).  Theorem 5.5 states the same
bracket for the critical OBSERVATION arrival probability of the
optimal estimator.

Scalar case (their Section VI, discussion of Fig. 2): for a scalar
system with ``|A| = 1.1`` there is only one unstable eigenvalue, so
the bracket collapses, ``p_min = p_max = 1 - 1/|A|^2``, and the
paper prints the critical probability as 0.173.  The formula gives
``1 - 1/1.21 = 0.173553719...``: the printed 0.173 is that value
truncated to three decimals (ordinary rounding would give 0.174).
This audit records both facts; see the audit note.

NOT audited here: the paper's Section VII zero-input / hold-input
LQG example (scalar ``A = 1.2``, ``B = C = 1``, ``W = U = 1``,
``R = Q = 0``, control arrival 0.5, observation arrival 1) prints an
optimal zero-input control gain of magnitude ``|Lz| = 1.02``.  That
gain is an LQG *control* gain, obtained from the control-side
Riccati equation (their Eq. (37)); this repository's harness is
estimation-only, so the value is recorded as published-only in the
audit note and no reproduction is attempted.

Relation to the rest of this repository: applied to the Mo &
Sinopoli (2008) counterexample system (unstable eigenvalues
``2, -2``), the bracket is ``[0.75, 0.9375]`` -- it contains, and
its rank-one end ``p_max`` equals, the critical value
``pc = 15/16`` established in ``audits/mo_sinopoli2008.py``.  The
scalar end ``p_min = 0.75`` is the Sinopoli et al. (2004) lower
bound of ``audits/sinopoli2004.py``.
"""

import numpy as np

# Published values (Schenato et al. 2007).
PUBLISHED = {
    # Section VI scalar example: |A| = 1.1, printed critical
    # probability 0.173 (truncation of 0.1735537...; see docstring).
    "scalar_abs_A": 1.1,
    "scalar_nu_c_printed": 0.173,
    # Section VII zero/hold example: published only, NOT reproduced
    # (an LQG control gain; see module docstring).
    "Lz_magnitude_published_only": 1.02,
}


def _unstable_magnitudes(eigenvalues):
    """Magnitudes of the eigenvalues handed in, validated unstable.

    The caller supplies the unstable eigenvalues (the paper's
    formulas run over unstable eigenvalues only); each must satisfy
    ``|mu| > 1``.
    """
    mags = [abs(complex(mu)) for mu in eigenvalues]
    if not mags:
        raise ValueError("need at least one unstable eigenvalue")
    if any(m <= 1.0 for m in mags):
        raise ValueError("all supplied eigenvalues must be unstable "
                         "(|mu| > 1); filter stable ones out first")
    return mags


def p_min(eigenvalues):
    """Lower critical bound ``1 - 1 / max_i |mu_i|^2``.

    ``eigenvalues`` is the iterable of unstable eigenvalues of ``A``
    (real or complex).  Equals the critical value when ``B`` is
    square and invertible (Theorem 5.3).
    """
    mags = _unstable_magnitudes(eigenvalues)
    return 1.0 - 1.0 / max(mags) ** 2


def p_max(eigenvalues):
    """Upper critical bound ``1 - 1 / prod_i |mu_i|^2``.

    Equals the critical value when ``B`` is rank one
    (Theorem 5.3).
    """
    mags = _unstable_magnitudes(eigenvalues)
    return 1.0 - 1.0 / float(np.prod([m * m for m in mags]))


def critical_bounds(eigenvalues):
    """The bracket ``(p_min, p_max)`` of Theorem 5.3 / Lemma 5.4."""
    return p_min(eigenvalues), p_max(eigenvalues)
