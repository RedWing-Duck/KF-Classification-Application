"""Generate the correlated-noise showcase figure from the module itself.

Two panels: 6.2 matched variance (the hump and its bounded window) and
6.1 matched power (strictly decreasing, a lower ray). Nothing drawn
freehand: both curves come from applications/correlated_noise.py and the
plotted edges are the module's own computed roots.
Run: python applications/make_correlated_figure.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from applications.correlated_noise import (
    lower_ray_edge_matched_power,
    p_matched_power,
    p_matched_variance,
    window_matched_variance,
)

OUT = Path(__file__).resolve().parent.parent / "showcase" / "assets" / "correlated-noise.png"
MIDNIGHT = "#191970"
FAIL = "#c75124"

taus = np.logspace(-2, 2, 600)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

# 6.2 matched variance
ax = axes[0]
p = p_matched_variance(taus)
ax.plot(taus, p, color=MIDNIGHT, lw=2)
ax.axhline(0.40, color=FAIL, lw=1.2, ls="--")
win = window_matched_variance(0.40)
ax.axvspan(win[0], win[1], color=FAIL, alpha=0.15)
ax.plot([1.0], [0.50], "o", color=MIDNIGHT, ms=5)
ax.annotate("peak $P_{max}$ = 0.50 at $\\tau$ = 1/$\\lambda$", (1.0, 0.50),
            textcoords="offset points", xytext=(-118, -16), fontsize=8)
ax.annotate("failure window\n($\\tau_-$, $\\tau_+$) = (0.146, 6.85)", (0.9, 0.43),
            fontsize=8, color=FAIL)
ax.set_xscale("log")
ax.set_xlabel("correlation time $\\tau$ (log scale)")
ax.set_ylabel("optimal error $P$")
ax.set_title("§6.2 matched variance: the window", fontsize=10, color=MIDNIGHT)

# 6.1 matched power
ax = axes[1]
p = p_matched_power(taus)
ax.plot(taus, p, color=MIDNIGHT, lw=2)
ax.axhline(0.0075, color=FAIL, lw=1.2, ls="--")
edge = lower_ray_edge_matched_power(0.0075)
ax.axvspan(taus[0], edge, color=FAIL, alpha=0.15)
ax.annotate(f"fails: lower ray (0, {edge:.2f})", (0.012, 0.0082), fontsize=8, color=FAIL)
ax.annotate("$P$ only falls — no window", (3.0, 0.0052), fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("correlation time $\\tau$ (log scale)")
ax.set_ylabel("optimal error $P$")
ax.set_title("§6.1 matched power: the lower ray", fontsize=10, color=MIDNIGHT)

fig.tight_layout()
fig.savefig(OUT, dpi=200)
print(f"wrote {OUT} ({OUT.stat().st_size} bytes); window={win}, lower-ray edge={edge:.4f}")
