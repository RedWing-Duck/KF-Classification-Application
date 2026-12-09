"""Runnable check for the Chapter 7 applications (thesis 7.3 and 7.4).

Prints the power family's windowed band and boundary regimes and the
delay sweep's classes, and asserts the recorded values.  Printed
thesis values are used where the thesis prints them (Proposition
7.11's worked example; the section 6.2 example at beta = 1); the
beta = 3/2 window is a computed consequence of Theorem 7.8/7.9 and
is labelled as such.
Run: python applications/run_chapter7.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from applications.chapter7_power_delay import (
    delay_sweep,
    p_delay,
    p_power_family,
    power_sweep,
    sigma_star2,
)
from kfclass.core import analyse, classify, name


def main():
    # ---- 7.4 delay (Proposition 7.11), lam = 1, Sig = 0.01, Pi = 1
    p0 = float(p_delay(0.0))
    pmax = float(p_delay(np.exp(-1.0)))
    print(f"7.4 P(0) = {p0:.7f}  (thesis: 0.0099505)")
    print(f"7.4 P(1/e) = {pmax:.7f}  (thesis: 0.0099763)")
    assert abs(p0 - 0.0099505) < 5e-8 and abs(pmax - 0.0099763) < 5e-8

    f, df = delay_sweep()
    A = analyse(f, df)
    assert len(A["turns"]) == 1 and abs(A["turns"][0]["theta"] - 1.0) < 1e-9
    for R2, want in ((0.00994, "All"), (0.00996, "window"), (0.00999, "Empty")):
        out = classify(A, R2)
        got = name(out["class"])
        edges = [(round(10.0 ** a, 6), round(10.0 ** b, 6)) for a, b in out["components"]]
        print(f"7.4 class at R2={R2}: {got} {edges if edges else ''}")
        assert got == want

    # ---- 7.3 power family at beta = 1 (section 6.2's example, K = 2v = 0.1)
    pk = float(p_power_family(1.0, 1.0, K=0.1, Sig=0.01))
    print(f"7.3 beta=1 peak Pmax = {pk:.7f} at tau=1  (thesis 6.2: 0.008333)")
    assert abs(pk - 0.008333) < 5e-7
    f, df = power_sweep(1.0, K=0.1, Sig=0.01)
    A = analyse(f, df)
    out = classify(A, 0.8 * pk)
    (lo, hi), = [(10.0 ** a, 10.0 ** b) for a, b in out["components"]]
    print(f"7.3 beta=1 window at R2=0.8*Pmax: ({lo:.6f}, {hi:.6f})  "
          f"(thesis 6.2: (0.091673, 10.908327))")
    assert name(out["class"]) == "window"
    assert abs(lo - 0.091673) < 1e-5 and abs(hi - 10.908327) < 1e-4

    # ---- 7.3 power family at beta = 3/2 (computed consequence, no printed values)
    f, df = power_sweep(1.5, K=2.0, Sig=0.01)
    A = analyse(f, df)
    assert len(A["turns"]) == 1
    pk = A["turns"][0]["value"]
    out = classify(A, 0.8 * pk)
    (lo, hi), = [(10.0 ** a, 10.0 ** b) for a, b in out["components"]]
    print(f"7.3 beta=3/2 peak Pmax = {pk:.8f}; window at R2=0.8*Pmax: "
          f"({lo:.6f}, {hi:.4f})  [computed consequence of Thm 7.8/7.9]")
    assert name(out["class"]) == "window"

    # ---- 7.3 boundaries (Theorem 7.8): ordered regimes, no window
    f, df = power_sweep(2.0, K=1.0, Sig=0.01)
    A = analyse(f, df, grid_hi=8.0)
    print(f"7.3 beta=2: turns={len(A['turns'])}, limit at inf = {A['L_plus']:.7f} "
          f"(sigma_*^2(1) = {sigma_star2(1.0):.7f}), class at R2=0.005: "
          f"{name(classify(A, 0.005)['class'])}")
    assert A["turns"] == [] and name(classify(A, 0.005)["class"]) == "upper ray"
    f, df = power_sweep(-0.5, K=1.0, Sig=0.01)
    A = analyse(f, df, grid_lo=-12.0)
    print(f"7.3 beta=-1/2: turns={len(A['turns'])}, limit at 0 = {A['L_minus']:.7f} "
          f"(F = 0.01), class at R2=0.005: {name(classify(A, 0.005)['class'])}")
    assert A["turns"] == [] and name(classify(A, 0.005)["class"]) == "lower ray"

    print("All Chapter 7 checks passed.")


if __name__ == "__main__":
    main()
