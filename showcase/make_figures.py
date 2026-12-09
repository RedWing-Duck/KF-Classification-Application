"""Generate every figure on the classification showcase page.

Run from the repository root:

    python showcase/make_figures.py

Outputs (written to showcase/assets/):

- four-shapes.png        the four failure-set shapes, each produced and
                         verified by kfclass.core.analyse / classify
- classifier-two-rays.png  the README worked example (prior sweep, Pi = 60)
- epstein-audit.png      Epstein et al. 2008, Example 14
- sinopoli-audit.png     Sinopoli et al. 2004, scalar example
- mo-sinopoli-audit.png  Mo & Sinopoli 2008, Section V counterexample

Every curve is computed from the repository's own modules (kfclass.core
and audits.*); no published number is retyped into the plotting code
where a function exists.  The four-shapes cases are asserted against
classify() at generation time: if a case stops producing its named
shape, this script fails rather than drawing a mislabelled panel.

The mixed panel uses a Hill gain in the precision sweep -- the sweep in
which the thesis's mixed class (1, 0, 1) occurs (verification repo,
t10 fam_hill, n = 2): theta = Pi, G(Pi) = c / (1 + (Pi0/Pi)^2), built
from kfclass.core.sigma2 / dsigma2_dG and classified by
kfclass.core.analyse / classify.  (The fixed-Pi gain sweeps of
kfclass.core cannot produce a window or a mixed class at all --
Theorem 4.1 of the thesis -- so the mixed case must come from a
precision sweep.)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kfclass import core
from audits import epstein2008 as ep
from audits import sinopoli2004 as si
from audits import mo_sinopoli2008 as mo

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")

MIDNIGHT = "#191970"
ACCENT = "#2a78d6"
FAIL = "#eb6834"
GREY = "#666666"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "font.size": 10,
})


def hill_precision_curve(Pi0, c=1.0, n=2, lam=core.LAM, sig=core.SIG):
    """(f, df) for theta = Pi with Hill gain G = c / (1 + (Pi0/Pi)^n)."""
    def G(p):
        r = (Pi0 / p) ** n
        return c / (1.0 + r)

    def dG(p):
        r = (Pi0 / p) ** n
        return c * n * r / (p * (1.0 + r) ** 2)

    def f(p):
        return core.sigma2(G(p), p, lam, sig)

    def df(p):
        g = G(p)
        dPi = -g ** 2 / (2 * p ** 2 * (lam + g))  # explicit Pi dependence
        return core.dsigma2_dG(g, p, lam, sig) * dG(p) + dPi

    return f, df


def draw_panel(ax, f, R2, xrange_, yrange, title, subtitle):
    """Plot sigma^2 vs theta (log x), the R2 line, and shade F(R2)."""
    th = np.logspace(np.log10(xrange_[0]), np.log10(xrange_[1]), 2000)
    with np.errstate(all="ignore"):
        y = np.asarray(f(th), dtype=float)
    ax.plot(th, y, color=MIDNIGHT, lw=1.8)
    ax.axhline(R2, color=FAIL, lw=1.2, ls="--")
    ax.fill_between(th, R2, y, where=(y > R2), color=FAIL, alpha=0.30,
                    step=None, interpolate=True)
    ax.set_xscale("log")
    ax.set_xlim(*xrange_)
    ax.set_ylim(*yrange)
    ax.set_title(title, fontsize=11, color=MIDNIGHT, loc="left")
    ax.text(0.015, 0.965, subtitle, transform=ax.transAxes, fontsize=8,
            color=GREY, va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none",
                      pad=1.5))
    ax.set_xlabel(r"swept parameter $\theta$ (log scale)")
    ax.set_ylabel(r"$\sigma^2(\theta)$")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.grid(True, which="minor", color="#f0f0f0", lw=0.4)


def four_shapes():
    cases = []

    # Threshold: a single ray.  Coupling sweep, Prop. 4.5 parameters.
    f, df = core.coupling_sweep(1.0, 1.0)
    A = core.analyse(f, df)
    R2 = 0.015
    out = core.classify(A, R2)
    assert core.name(out["class"]) == "upper ray", core.name(out["class"])
    cases.append(("Threshold", f, R2, (1e-3, 1e3), (0.0, 0.03),
                  "classify: upper ray",
                  "coupling sweep, Pi = 1, Pi0 = 1, R2 = 0.015"))

    # Bounded window: precision sweep (thesis worked-example regime).
    f, df = core.precision_sweep(1.0, 1.0)
    A = core.analyse(f, df)
    R2 = 0.03
    out = core.classify(A, R2)
    assert core.name(out["class"]) == "window", core.name(out["class"])
    cases.append(("Bounded window", f, R2, (1e-3, 1e3), (0.0, 0.105),
                  "classify: window",
                  "precision sweep, Pi0 = 1, c = 1, R2 = 0.03"))

    # Two rays: the README worked example.
    f, df = core.prior_sweep(60.0, 1.0)
    A = core.analyse(f, df)
    R2 = 0.008610330811826106
    out = core.classify(A, R2)
    assert core.name(out["class"]) == "two rays", core.name(out["class"])
    cases.append(("Two rays", f, R2, (1e-2, 1e5), (0.0075, 0.0105),
                  "classify: two rays",
                  "prior sweep, Pi = 60, c = 1, R2 = 0.0086103308"))

    # Mixed: a ray plus a window.  Hill gain in the precision sweep.
    f, df = hill_precision_curve(20.0, c=1.0, n=2)
    A = core.analyse(f, df)
    R2 = 0.0099
    out = core.classify(A, R2)
    assert out["class"] == (1, 0, 1), (out["class"], core.name(out["class"]))
    cases.append(("Mixed", f, R2, (1e-1, 1e3), (0.0093, 0.0112),
                  "classify: mixed (1, 0, 1)",
                  "Hill gain (n = 2), precision sweep, Pi0 = 20, R2 = 0.0099"))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, (shape, f, R2, xr, yr, verdict, sub) in zip(axes.flat, cases):
        draw_panel(ax, f, R2, xr, yr, f"{shape} — {verdict}", sub)
    fig.tight_layout()
    path = os.path.join(ASSETS, "four-shapes.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def classifier_two_rays():
    f, df = core.prior_sweep(60.0, 1.0)
    A = core.analyse(f, df)
    R2 = 0.008610330811826106
    out = core.classify(A, R2)
    assert core.name(out["class"]) == "two rays"
    comps = [(10 ** a, 10 ** b) for a, b in out["components"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    draw_panel(ax, f, R2, (1e-2, 1e5), (0.0075, 0.0105),
               "Prior sweep, Pi = 60 — classify: two rays",
               "R2 = 0.0086103308 (Prop. 4.3 P2 row of the thesis record)")
    for lo, hi in comps:
        edge = lo if np.isfinite(hi) and hi >= 1e250 else hi
        if lo <= 1e-200:
            edge = hi
        ax.annotate(f"edge at {edge:.4g}", xy=(edge, R2),
                    xytext=(edge, 0.0099), fontsize=8, color=FAIL,
                    ha="center",
                    arrowprops=dict(arrowstyle="-", color=FAIL, lw=0.8))
    fig.tight_layout()
    path = os.path.join(ASSETS, "classifier-two-rays.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def epstein_fig():
    Pbar = ep.dare_fixed_point().value
    M = ep.PUBLISHED["M"]
    ks = list(range(0, 6))
    hs = [ep.h_iter(Pbar, k) for k in ks]
    crit = ep.critical_tolerances(Pbar, kmax_max=6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    ax1.plot(ks, hs, "o-", color=MIDNIGHT, lw=1.8)
    ax1.axhline(M, color=FAIL, lw=1.2, ls="--")
    ax1.text(4.95, M * 1.04, "tolerance M = 6.25", color=FAIL,
             fontsize=9, ha="right")
    for k, v in zip(ks, hs):
        ax1.annotate(f"{v:.3f}", (k, v), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=8, color=GREY)
    ax1.set_ylim(0, 34)
    ax1.set_xlabel("consecutive dropped packets k")
    ax1.set_ylabel(r"error covariance $h_k(\bar{P})$")
    ax1.set_title("Covariance growth under consecutive drops",
                  fontsize=11, color=MIDNIGHT, loc="left")
    ax1.grid(True, color="#dddddd", lw=0.6)

    Ms = np.linspace(1.6, 30, 600)
    km = [ep.kmax_of_M(m, Pbar) for m in Ms]
    ax2.plot(Ms, km, color=MIDNIGHT, lw=1.8, drawstyle="steps-post")
    for k, cv in crit:
        if cv <= 30:
            ax2.axvline(cv, color="#bbbbbb", lw=0.7, ls=":")
    ax2.set_xlim(1.5, 30)
    ax2.axvline(M, color=FAIL, lw=1.2, ls="--")
    ax2.plot([M], [ep.kmax_of_M(M, Pbar)], "o", color=FAIL)
    ax2.annotate("M = 6.25: kmax = 3", (M, 3), textcoords="offset points",
                 xytext=(8, 10), fontsize=9, color=FAIL)
    ax2.set_xlabel("tolerance M")
    ax2.set_ylabel("kmax(M): drops that first exceed M, from Pbar")
    ax2.set_title("The edge as a staircase in the tolerance",
                  fontsize=11, color=MIDNIGHT, loc="left")
    ax2.grid(True, color="#dddddd", lw=0.6)
    fig.tight_layout()
    path = os.path.join(ASSETS, "epstein-audit.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def sinopoli_fig():
    lams = np.concatenate([[0.37, 0.385], np.linspace(0.40, 0.99, 16)])
    vals = []
    for lam in lams:
        r = si.mare_fixed_point(float(lam))
        assert r.converged, lam
        vals.append(r.value)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(lams, vals, "o-", color=MIDNIGHT, lw=1.8, ms=4)
    lam_c = si.critical_value()
    ax.axvline(lam_c, color=FAIL, lw=1.4, ls="--")
    ax.text(lam_c - 0.012, 90, "lambda_c = 0.36 (published)", rotation=90,
            color=FAIL, fontsize=9, va="top")
    for R2 in (50.0, 200.0):
        e = si.edge_lambda(R2)
        ax.axhline(R2, color="#bbbbbb", lw=0.8, ls=":")
        ax.plot([e], [R2], "o", color=ACCENT)
        ax.annotate(f"edge lambda*(R2 = {R2:g}) = {e:.3f}", (e, R2),
                    textcoords="offset points", xytext=(8, 6),
                    fontsize=9, color=ACCENT)
    ax.set_yscale("log")
    ax.set_xlim(0.34, 1.0)
    ax.set_xlabel("arrival probability lambda")
    ax.set_ylabel(r"$P_{mare}(\lambda)$ (log scale)")
    ax.set_title("MARE bound vs arrival rate — Sinopoli et al. 2004",
                 fontsize=11, color=MIDNIGHT, loc="left")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.grid(True, which="minor", color="#f0f0f0", lw=0.4)
    fig.tight_layout()
    path = os.path.join(ASSETS, "sinopoli-audit.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def mo_fig():
    grid = [0.80, 0.85, 0.90, 0.9375, 0.96, 0.99]
    ctrl_p, ctrl_t = [], []
    for p in grid:
        r = mo.mare_fixed_point_mat(mo.C_CONTROL, p)
        assert r.converged, ("control", p)
        ctrl_p.append(p)
        ctrl_t.append(r.trace)
    cex_p, cex_t = [], []
    for p in (0.96, 0.99):
        r = mo.mare_fixed_point_mat(mo.C_COUNTEREXAMPLE, p)
        assert r.converged, ("counterexample", p)
        cex_p.append(p)
        cex_t.append(r.trace)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.axvspan(0.75, 0.9375, color=FAIL, alpha=0.10)
    ax.text(0.844, 8.75, "counterexample MARE diverges throughout this band",
            color=FAIL, fontsize=8.5, ha="center")
    ax.plot(ctrl_p, ctrl_t, "o-", color=MIDNIGHT, lw=1.8,
            label="control, C = I (critical value 0.75)")
    ax.plot(cex_p, cex_t, "s", color=FAIL, ms=8,
            label="counterexample, C = [[1,1],[1,1]] (converged points only)")
    ax.axvline(0.75, color=MIDNIGHT, lw=1.0, ls="--")
    ax.axvline(0.9375, color=FAIL, lw=1.0, ls="--")
    ax.text(0.752, 8.6, "0.75", fontsize=9, color=MIDNIGHT)
    ax.text(0.934, 58, "0.9375", fontsize=9, color=FAIL, ha="right")
    ax.set_yscale("log")
    ax.set_xlim(0.72, 1.0)
    ax.set_ylim(8, 70)
    ax.set_xlabel("arrival probability p")
    ax.set_ylabel("MARE fixed-point trace (log scale)")
    ax.set_title("Mo & Sinopoli 2008: two critical values, one formula apart",
                 fontsize=11, color=MIDNIGHT, loc="left")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.grid(True, which="minor", color="#f0f0f0", lw=0.4)
    fig.tight_layout()
    path = os.path.join(ASSETS, "mo-sinopoli-audit.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    for make in (four_shapes, classifier_two_rays, epstein_fig,
                 sinopoli_fig, mo_fig):
        print("wrote", make())
