"""Audit computations for the ControlSystems.jl documentation of
``alpha_beta`` and ``alpha_beta_gamma`` -- the gain relations and
the printed numeric examples on the library's synthesis page.

Source used for this audit (opened and read in full):
https://juliacontrol.github.io/ControlSystems.jl/dev/lib/synthesis/

What the page documents:

* ``alpha_beta(alpha, Ts; beta = ...)`` -- an alpha-beta filter
  whose default ``beta`` is the Kalata relation
  ``beta = 2 (2 - alpha) - 4 sqrt(1 - alpha)``.  (That relation is
  implemented once, in ``audits/saho2016.py``, and imported here;
  the page states the condition ``0 < beta <= 2 - alpha`` for the
  function -- which its own Kalata default satisfies only for
  ``alpha <= 4 sqrt(3) - 6 = 0.9282``; see the audit note.)  The
  page also documents a
  critically damped design, parameterised by ``s``:
  ``alpha = 1 - s^2``, ``beta = (1 - s)^2``.
* ``alpha_beta_gamma(alpha, Ts; beta = ..., gamma = ...)`` -- the
  three-gain extension, with the same Kalata default for ``beta``
  and the default ``gamma = beta^2 / (2 alpha)``.  Its critically
  damped design: ``alpha = 1 - s^3``,
  ``beta = (3/2) (1 - s)^2 (1 + s)``, ``gamma = (1 - s)^3``.

The page prints two worked examples, which are the audited
numbers:

    "If alpha = 0.5, then beta ~ 0.1716 and gamma ~ 0.0294"
    "for s = 0.9 we get alpha = 0.271, beta = 0.0285 and
     gamma = 0.001.  For alpha = 0.271, the default choice of
     beta and gamma are beta = 0.0427 and gamma = 0.0034
     respectively."

All six printed numbers are reproduced by the page's own
formulas (see the run script).  The page also warns that some
other references define the acceleration state with an extra
factor of 2 (``2 gamma`` in the position where this page puts
``gamma``): a convention difference in the gamma gain's
definition, recorded in the audit note so the numbers are not
compared across conventions by mistake.

Scope: the page publishes gains only -- no noise model, no error
variances, no thresholds.  This audit is a gain-relation
reference check, scoped as such.
"""

from audits.saho2016 import kalata_beta  # noqa: F401  (shared, not duplicated)

# The page's printed worked examples.
PUBLISHED = {
    # alpha_beta_gamma defaults at alpha = 0.5:
    "alpha_example": 0.5,
    "beta_at_half": 0.1716,
    "gamma_at_half": 0.0294,
    # Critically damped alpha-beta-gamma at s = 0.9:
    "s_example": 0.9,
    "cd_alpha": 0.271,
    "cd_beta": 0.0285,
    "cd_gamma": 0.001,
    # Kalata defaults at alpha = 0.271 (the critically damped
    # alpha above, fed back through the default relations):
    "beta_default_at_cd_alpha": 0.0427,
    "gamma_default_at_cd_alpha": 0.0034,
}


def gamma_default(alpha, beta=None):
    """The page's ``alpha_beta_gamma`` default:
    ``gamma = beta^2 / (2 alpha)``, with ``beta`` defaulting to
    the Kalata relation at ``alpha``."""
    if beta is None:
        beta = float(kalata_beta(alpha))
    return beta * beta / (2.0 * alpha)


def critically_damped_ab(s):
    """Critically damped alpha-beta design:
    ``alpha = 1 - s^2``, ``beta = (1 - s)^2``."""
    return 1.0 - s * s, (1.0 - s) ** 2


def critically_damped_abg(s):
    """Critically damped alpha-beta-gamma design:
    ``alpha = 1 - s^3``, ``beta = (3/2) (1 - s)^2 (1 + s)``,
    ``gamma = (1 - s)^3``."""
    return (1.0 - s ** 3,
            1.5 * (1.0 - s) ** 2 * (1.0 + s),
            (1.0 - s) ** 3)
