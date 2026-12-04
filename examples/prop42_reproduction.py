"""Reproduce the Proposition 4.2 and 5.2 classification rows.

Runs the cases recorded in the verification repository's
``classification/results/t8_3.json`` (Holder 2026 thesis verification,
Task 8.3) and prints, for every row, the class the classifier returns
next to the expected class from that record.

Usage (from the repository root):

    python examples/prop42_reproduction.py

Exits with status 0 only if every row matches.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kfclass import analyse, classify, coupling_sweep, name, prior_sweep  # noqa: E402

# (case label, analysis, [(test description, R2, expected class), ...])
# R2 values and expected classes are copied from t8_3.json.
CASES = []


def _add(label, A, rows):
    CASES.append((label, A, rows))


# --- Proposition 4.2, prior sweep (theta = Pi_0), c = 1 -------------------
_add("Prop 4.2 P1 (Pi = 500)", analyse(*prior_sweep(500.0, 1.0)), [
    ("row R2 <= V_c (interior)", 0.00275, "All"),
    ("row V_c<R2<F (interior)", 0.00775, "upper ray"),
    ("row R2 >= F (interior)", 0.015, "Empty"),
    ("V_c exact", 0.0055, "All"),
    ("V_c x(1+1e-6)", 0.005500005499999999, "upper ray"),
    ("F exact", 0.01, "Empty"),
    ("F x(1-1e-6)", 0.00999999, "upper ray"),
])

_add("Prop 4.2 P2 (Pi = 60)", analyse(*prior_sweep(60.0, 1.0)), [
    ("row R2 < s*^2 (interior)", 0.004026997478492772, "All"),
    ("row s*^2<R2<V_c (interior)", 0.008610330811826106, "two rays"),
    ("row V_c<=R2<F (interior)", 0.009583333333333333, "upper ray"),
    ("row R2 >= F (interior)", 0.015, "Empty"),
    ("sigma*^2 exact", 0.008053994956985545, "two rays"),
    ("V_c exact", 0.009166666666666667, "upper ray"),
    ("F exact", 0.01, "Empty"),
])

_add("Prop 4.2 P3 (Pi = 1)", analyse(*prior_sweep(1.0, 1.0)), [
    ("row R2 < s*^2 (interior)", 0.004975246918103915, "All"),
    ("row s*^2<R2<F (interior)", 0.009975246918103916, "two rays"),
    ("row F<=R2<V_c (interior)", 0.1325, "lower ray"),
    ("row R2 >= V_c (interior)", 0.3825, "Empty"),
    ("sigma*^2 exact", 0.00995049383620783, "two rays"),
    ("F exact", 0.01, "lower ray"),
    ("V_c exact", 0.255, "Empty"),
])

# --- Proposition 5.2, coupling sweep (theta = c), Pi = Pi_0 = 1 -----------
_add("Prop 5.2 coupling (Pi = Pi0 = 1)", analyse(*coupling_sweep(1.0, 1.0)), [
    ("row R2 < s*^2 (interior)", 0.004975246918103915, "All"),
    ("row s*^2<R2<F (interior)", 0.009975246918103916, "two rays"),
    ("row R2 >= F (interior)", 0.015, "upper ray"),
    ("sigma*^2 exact", 0.00995049383620783, "two rays"),
    ("F exact", 0.01, "upper ray"),
    ("F x(1-1e-6)", 0.00999999, "two rays"),
])


def main():
    total = matched = 0
    for label, A, rows in CASES:
        print(f"{label}:")
        for desc, r2, expected in rows:
            got = name(classify(A, r2)["class"])
            ok = got == expected
            total += 1
            matched += ok
            print(f"  {desc:<28} R2 = {r2:.10g}: got {got!r}, expected {expected!r} "
                  f"{'ok' if ok else 'MISMATCH'}")
    print(f"\n{matched}/{total} rows match t8_3.json")
    return 0 if matched == total else 1


if __name__ == "__main__":
    sys.exit(main())
