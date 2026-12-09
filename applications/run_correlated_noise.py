"""Runnable check for the correlated-noise application (thesis section 6).

Prints the section 6.2 bounded window and the section 6.1 lower ray at
the worked parameters, and asserts the recorded values.  The 6.2
parameters (lam = Sig = v = 1) and values are the Stage 6 / Task 10
verification record's for Proposition 6.10 — the thesis's own
section 6.2 worked example uses Sig = 0.01, v = 0.05.
Run: python applications/run_correlated_noise.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from applications.correlated_noise import (
    lower_ray_edge_matched_power,
    p_matched_power,
    p_matched_variance,
    window_matched_variance,
)


def main():
    # 6.2 matched variance, lam = Sig = v = 1
    pmax = float(p_matched_variance(1.0))
    print(f"6.2 peak Pmax at tau=1/lam: {pmax:.10f}  (Stage 6 / Task 10 record: 0.50)")
    assert abs(pmax - 0.50) < 1e-12
    win = window_matched_variance(0.40)
    print(f"6.2 window at R2=0.40: ({win[0]:.6f}, {win[1]:.6f})  "
          f"(Stage 6 / Task 10 record: ~(0.146, 6.85)); product tau_-*tau_+ = {win[0] * win[1]:.10f} (1/lam^2 = 1)")
    assert abs(win[0] - 0.146) < 1e-3 and abs(win[1] - 6.85) < 1e-2
    assert abs(win[0] * win[1] - 1.0) < 1e-8
    assert window_matched_variance(0.60) is None  # above the peak: no window

    # 6.1 matched power, lam = 1, Sig = 0.01, Pi = 1
    p1 = float(p_matched_power(1.0))
    p10 = float(p_matched_power(10.0))
    print(f"6.1 P(1) = {p1:.7f}  (thesis: 0.0098039)")
    print(f"6.1 P(10) = {p10:.7f}  (thesis: 0.0067813)")
    assert abs(p1 - 0.0098039) < 5e-8 and abs(p10 - 0.0067813) < 5e-8
    edge = lower_ray_edge_matched_power(0.0075)
    print(f"6.1 lower ray at R2=0.0075: (0, {edge:.4f}) -- failure only below the crossing, no window")
    assert edge is not None and 7.0 < edge < 8.5

    print("All correlated-noise checks passed.")


if __name__ == "__main__":
    main()
