"""kfclass: failure-set classification for scalar OU / Kalman filters.

Implements the classifier of Holder (2026), thesis concept DOI
10.5281/zenodo.23439074, adapted from the verification repository
https://github.com/RedWing-Duck/Bounded-Failure-Window
"""

from .core import (
    C, LAM, SIG,
    analyse, classify, critical, name, separate_borderline,
    coupling_sweep, dsigma2_dG, exp_sweep, g_star, gain_sweep,
    hill_precision_sweep, hill_sweep, precision_sweep, prior_sweep,
    sigma2, tanh_sweep,
)

__version__ = "0.1.0"

__all__ = [
    "C", "LAM", "SIG",
    "analyse", "classify", "critical", "name", "separate_borderline",
    "coupling_sweep", "dsigma2_dG", "exp_sweep", "g_star", "gain_sweep",
    "hill_precision_sweep", "hill_sweep", "precision_sweep", "prior_sweep",
    "sigma2", "tanh_sweep",
]
