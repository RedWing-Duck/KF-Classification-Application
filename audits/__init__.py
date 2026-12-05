"""Third-party filter audits (v0.2).

Each module in this package recomputes, from the published parameters,
the numbers a third-party paper prints for one of its worked examples,
and records what the Holder failure-set classification says about them
(see the audit notes, e.g. ``EPSTEIN-2008-AUDIT.md``).
"""

from . import epstein2008, mo_sinopoli2008, sinopoli2004

__all__ = ["epstein2008", "mo_sinopoli2008", "sinopoli2004"]
