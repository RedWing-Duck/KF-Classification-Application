"""Command-line interface for the failure-set classifier.

Usage:

    python -m kfclass.cli classify  --sweep prior --Pi 60 --R2 0.008610330811826106
    python -m kfclass.cli signature --sweep prior --Pi 60
    python -m kfclass.cli classify  --sweep coupling --Pi 1 --Pi0 1 --R2 0.009975246918103916
    python -m kfclass.cli classify  --sweep hill --Pi 1 --R2 0.05 --json
    python -m kfclass.cli classify  --sweep hill_precision --Pi0 20 --R2 0.0099

Sweeps (the swept parameter theta is shown in brackets):

    prior      theta = Pi_0,  G = c * Pi / (Pi + Pi_0)        (needs --Pi, --c)
    coupling   theta = c,     G = c * Pi / (Pi + Pi_0)        (needs --Pi, --Pi0)
    hill       theta = Pi_0,  Hill-type gain                  (needs --Pi, --c)
    tanh       theta = Pi_0,  tanh-saturating gain            (needs --Pi, --c)
    exp        theta = Pi_0,  exponential-saturating gain     (needs --Pi, --c)
    precision  theta = Pi,    G = c * Pi / (Pi + Pi_0)        (needs --Pi0, --c)
    hill_precision
               theta = Pi,    Hill gain G = c / (1 + (Pi_0/Pi)^n)
                                                              (needs --Pi0, --c, --n)
"""

import argparse
import json
import sys

import numpy as np

from .core import (
    C, analyse, classify, critical, coupling_sweep, exp_sweep,
    hill_precision_sweep, hill_sweep, name, precision_sweep, prior_sweep,
    tanh_sweep,
)

SWEEPS = ("prior", "coupling", "hill", "tanh", "exp", "precision",
          "hill_precision")


def build_sweep(args):
    """Return the ``(f, df)`` pair for the requested sweep."""
    if args.sweep == "prior":
        return prior_sweep(args.Pi, args.c)
    if args.sweep == "coupling":
        return coupling_sweep(args.Pi, args.Pi0)
    if args.sweep == "hill":
        return hill_sweep(args.Pi, args.c)
    if args.sweep == "tanh":
        return tanh_sweep(args.Pi, args.c)
    if args.sweep == "exp":
        return exp_sweep(args.Pi, args.c)
    if args.sweep == "precision":
        return precision_sweep(args.Pi0, args.c)
    if args.sweep == "hill_precision":
        return hill_precision_sweep(args.Pi0, args.n, args.c)
    raise ValueError(f"unknown sweep {args.sweep!r}")  # pragma: no cover


def _fmt(v):
    if v is None:
        return "None"
    if isinstance(v, float) and not np.isfinite(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.10g}"


def _clean_json(obj):
    """Recursively replace non-finite floats with None (JSON null).

    ``json.dumps`` serialises float infinity and NaN as the raw tokens
    ``Infinity`` / ``NaN``, which are not valid RFC 8259 JSON, and its
    ``default=`` hook never fires for them (finding 5 of the 2026-12-09
    review).  Sanitising first is the only reliable fix.
    """
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _components_theta(result):
    """Failure components converted from log10(theta) to theta."""
    return [[float(10.0 ** lo), float(10.0 ** hi)]
            for lo, hi in result["components"]]


def signature_dict(A):
    return {
        "L_minus": A["L_minus"],
        "L_plus": A["L_plus"],
        "approach_minus": A["approach_minus"],
        "approach_plus": A["approach_plus"],
        "limit_check": A["limit_check"],
        "turning_points": [
            {"theta": t["theta"], "value": t["value"], "kind": t["kind"]}
            for t in A["turns"]
        ],
        "critical_values": critical(A),
    }


def print_signature(A):
    print(f"L_minus (theta -> 0)   : {_fmt(A['L_minus'])}  (approach: {A['approach_minus']})")
    print(f"L_plus  (theta -> inf) : {_fmt(A['L_plus'])}  (approach: {A['approach_plus']})")
    print(f"limit check            : {A['limit_check']}")
    if A["turns"]:
        print("turning points:")
        for t in A["turns"]:
            print(f"  {t['kind']} at theta = {_fmt(t['theta'])}, sigma2 = {_fmt(t['value'])}")
    else:
        print("turning points: none")
    print("critical values: " + ", ".join(_fmt(v) for v in critical(A)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="kfclass", description="Failure-set classifier for scalar OU filters.")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("classify", "signature"):
        p = sub.add_parser(cmd)
        p.add_argument("--sweep", choices=SWEEPS, default="prior")
        p.add_argument("--Pi", type=float, default=60.0, help="filter precision Pi")
        p.add_argument("--Pi0", type=float, default=1.0, help="reference precision Pi_0")
        p.add_argument("--c", type=float, default=C, help="gain scale c")
        p.add_argument("--n", type=int, default=2,
                       help="Hill exponent n (hill_precision sweep)")
        p.add_argument("--json", action="store_true", help="print JSON instead of text")
        if cmd == "classify":
            p.add_argument("--R2", type=float, required=True,
                           help="fixed error-variance tolerance R2")
    args = parser.parse_args(argv)

    f, df = build_sweep(args)
    A = analyse(f, df)

    if A.get("unresolved"):
        print(f"warning: {len(A['unresolved'])} unresolved region(s): the "
              "curve's direction there could not be determined on the scan "
              "grid (df zero/mixed, or structure below the refinement "
              "floor); the classification is not certified there.",
              file=sys.stderr)

    if args.command == "signature":
        if getattr(args, "json", False):
            print(json.dumps(_clean_json(signature_dict(A)), indent=2))
        else:
            print(f"sweep: {args.sweep}  (Pi={args.Pi:g}, Pi0={args.Pi0:g}, c={args.c:g})")
            print_signature(A)
        return 0

    result = classify(A, args.R2)
    cls_name = name(result["class"])
    comps = _components_theta(result)
    if result.get("borderline"):
        print(f"warning: {len(result['borderline'])} borderline "
              "decision(s): the decision is within the equality "
              "tolerance of a critical value and should be treated as "
              "unresolved unless a higher-precision or interval check "
              "separates them.", file=sys.stderr)
    if args.json:
        out = {
            "sweep": args.sweep,
            "Pi": args.Pi, "Pi0": args.Pi0, "c": args.c, "R2": args.R2,
            "class": cls_name,
            "components_theta": comps,
            "borderline": result["borderline"],
            "signature": signature_dict(A),
        }
        print(json.dumps(_clean_json(out), indent=2))
    else:
        print(f"sweep: {args.sweep}  (Pi={args.Pi:g}, Pi0={args.Pi0:g}, c={args.c:g})")
        print(f"R2 = {_fmt(args.R2)}")
        print(f"class: {cls_name}")
        if comps:
            print("failure components (theta):")
            for lo, hi in comps:
                print(f"  ({_fmt(lo)}, {_fmt(hi)})")
        else:
            print("failure components (theta): none")
        print_signature(A)
    return 0


if __name__ == "__main__":
    sys.exit(main())
