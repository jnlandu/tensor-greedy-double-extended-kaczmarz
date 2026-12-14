#!/usr/bin/env python3
"""
revision_pf_figures.py — figures for Algorithm 2 (pseudoinverse-free TGDBEK, Example 4.6 of v2).

  pf-dense.pdf        IT and CPU vs n on the dense problems (from results/ex-pf.json)
  pf-convergence.pdf  RSE vs iteration and vs CPU time, one run each on the dense problem
                      n = 80 (the system of Fig. ex1-rse), nos5 and the color image, for
                      TGDBEK, Algorithm 2 (t^a and t^s, eta = 0.1) and TREABK (new traced runs,
                      cached in results/figures/cache-pf.pkl)
  pf-eta.pdf          IT of Algorithm 2 vs eta, both steps, on every problem (from ex-pf.json)

Usage:  python revision_pf_figures.py [--replot] [--dest DIR] [--data ex-pf-cgls.json]
"""
import argparse, json, os, shutil
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, LogLocator, FuncFormatter, NullLocator

import revision_figures as rf
from revision_figures import (load, cache, lin_time, log_y, run_tgdbek_traced, dense_problem,
                              sparse_problem, _image_problems, FIGDIR, SEED)
from v1_experiments import make_partitions
import v1_experiments as rae
from trk_algorithms.methods import treabk_algorithm
from tensor_toolbox.tensorLinalg import t_product as tp
import revision_baselines as rb
from tgdbeak import tgdbeak
import figstyle as fs
from figstyle import TEXTWIDTH, SUB

ETA_PF = 0.1
PF = {"PF-a": "adaptive", "PF-s": "sd"}
LABEL = {"TGDBEK": "TGDBEK", "TREABK": "TREABK",
         "PF-a": r"Alg.~2, $t_k^{\rm a}$", "PF-s": r"Alg.~2, $t_k^{\rm s}$"}
fs.STYLE["PF-a"] = dict(color=fs.SLOTS[5], linestyle="-", marker="P", zorder=4)
fs.STYLE["PF-s"] = dict(color=fs.SLOTS[5], linestyle=(0, (4, 1.5)), marker="X", zorder=4)
ORDER = ["TGDBEK", "PF-a", "PF-s", "TREABK"]
DEST = None
DATA = "ex-pf.json"          # --data ex-pf-cgls.json: the same-session run with t-CGLS


def save(fig, stem):
    p = os.path.join(FIGDIR, f"{stem}.pdf")
    fig.savefig(p)
    if DEST:
        shutil.copy(p, os.path.join(DEST, f"{stem}.pdf"))
    plt.close(fig)
    print(f"  saved {stem}.pdf", flush=True)


def int_log_ticks(ax):
    """Log y-axis with labelled ticks at 1, 2, 5 x 10^j when the axis spans at most
    2.5 decades (otherwise at the powers of 10 only), written as plain integers."""
    lo, hi = ax.get_ylim()
    span = np.log10(hi / lo)
    subs = ((1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0) if span < 1.0 else
            (1.0, 2.0, 5.0) if span <= 2.5 else (1.0,))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def line(ax, x, y, m, **kw):
    return fs.line(ax, x, y, m, label=LABEL[m], **kw)


# ─────────────────────────────────────────────────────────────────────────────
# traced runs
# ─────────────────────────────────────────────────────────────────────────────
def run_four(A, B, T, X_ls, tol, eta_tg, alpha):
    m, n, _ = A.shape
    rp = make_partitions(m, tau=10, sequential=True)
    cp = make_partitions(n, tau=10, sequential=True)
    out = {}
    r = run_tgdbek_traced(A, B, T, X_ls, eta_tg, tol)
    out["TGDBEK"] = dict(it=r["it"], cpu=r["cpu"], h=r["h"], t=r["t"])
    (X, k, h, _), t = treabk_algorithm(A, B, T, X_ls, row_partitions=rp, col_partitions=cp,
                                        alpha=alpha, tol=tol, seed=SEED)
    h = np.asarray(h, float)
    if len(h) == k:                       # TREABK does not record the initial RSE (= 1)
        h = np.r_[1.0, h]
    out["TREABK"] = dict(it=int(k), cpu=float(t), h=h, t=lin_time(h, t))
    for name, step in PF.items():
        (X, k, h, _), t = tgdbeak(A, B, T, X_ls, eta=ETA_PF, tol=tol, step=step)
        h = np.asarray(h, float)
        out[name] = dict(it=int(k), cpu=float(t), h=h, t=lin_time(h, t))
    for mth in ORDER:
        r = out[mth]
        print(f"    {mth:<7} IT={r['it']:5d}  CPU={r['cpu']:7.3f}s  RSE={r['h'][-1]:.2e}",
              flush=True)
    return out


def run_traced():
    pf = load(DATA)
    runs = {}
    print("  dense n = 80", flush=True)
    A, B, X_ls = dense_problem(80)
    runs["dense"] = dict(res=run_four(A, B, 800, X_ls, 1e-5, 0.6,
                                      pf["dense"]["per_n"]["80"]["treabk_alpha"]),
                         tol=1e-5, title=r"Dense, $n=80$")
    print("  nos5", flush=True)
    A, B, X_ls = sparse_problem("nos5", 12, 1e-2)
    runs["nos5"] = dict(res=run_four(A, B, 300, X_ls, 1e-6, 0.6,
                                     pf["sparse"]["problems"]["nos5"]["results"]["TREABK"]["alpha"]),
                        tol=1e-6, title=r"\texttt{nos5}")
    print("  color image", flush=True)
    name, _, A, X_true, noise = _image_problems()[0]
    Bc = tp(A, X_true); B = Bc + rae.make_noise(Bc, noise, SEED)
    X_ls = rb.tpa(A, B, None)
    runs["color"] = dict(res=run_four(A, B, 1000, X_ls, 1e-5, 0.5,
                                      pf["images"]["problems"]["color"]["results"]["TREABK"]["alpha"]),
                         tol=1e-5, title="Color image")
    return cache("pf", runs)


# ─────────────────────────────────────────────────────────────────────────────
# figures
# ─────────────────────────────────────────────────────────────────────────────
def plot_dense():
    d = load(DATA)["dense"]
    Ns = d["setup"]["N_vals"]
    key = {"TGDBEK": "TGDBEK", "TREABK": "TREABK",
           "PF-a": f"PF-a eta={ETA_PF}", "PF-s": f"PF-s eta={ETA_PF}"}
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.40 * TEXTWIDTH))
    for ax, q, ylab in [(axes[0], "it", "Iterations (IT)"), (axes[1], "cpu", "CPU time (s)")]:
        for m in ORDER:
            line(ax, Ns, [d["per_n"][str(n)]["results"][key[m]][q] for n in Ns], m, every=1)
        log_y(ax)
        if q == "it":
            int_log_ticks(ax)
        ax.set_xlabel("$n$"); ax.set_ylabel(ylab); ax.set_xticks(Ns)
    fig.tight_layout(w_pad=1.5)
    fs.legend_top(fig, axes, ncol=4)
    save(fig, "pf-dense")


def plot_convergence(runs):
    keys = ["dense", "nos5", "color"]
    fig, axes = plt.subplots(3, 2, figsize=(TEXTWIDTH, 1.10 * TEXTWIDTH))
    summary = {}
    for row, k in zip(axes, keys):
        res, tol = runs[k]["res"], runs[k]["tol"]
        summary[k] = {m: dict(it=res[m]["it"], cpu=res[m]["cpu"], rse=float(res[m]["h"][-1]))
                      for m in ORDER}
        for ax, xkey in zip(row, ("it", "cpu")):
            for m in ORDER:
                h = np.where(np.isfinite(res[m]["h"]), res[m]["h"], np.nan)
                x = np.arange(len(h)) if xkey == "it" else res[m]["t"]
                line(ax, x, h, m)
            log_y(ax); fs.tol_line(ax, tol)
            ax.set_xlabel("Iteration $k$" if xkey == "it" else "CPU time (s)")
            ax.set_xlim(left=0)
            ax.set_title(runs[k]["title"])
        row[0].set_ylabel("RSE")
    fig.tight_layout(w_pad=1.5, h_pad=1.0)
    fs.legend_top(fig, axes[0], ncol=4)
    save(fig, "pf-convergence")
    with open(os.path.join(FIGDIR, "fig-pf.json"), "w") as f:
        json.dump(summary, f, indent=1)


def plot_eta():
    d = load(DATA)
    etas = d["sparse"]["setup"]["etas"]
    panels = [("Dense, $n=80$", d["dense"]["per_n"]["80"]["results"], 800, True)]
    for grp in ("sparse", "images"):
        for name, p in d[grp]["problems"].items():
            title = {"color": "Color image", "gray": "Gray image"}.get(
                name, r"\texttt{" + name.replace("_", r"\_") + "}")
            panels.append((title, p["results"], p.get("T", d["images"]["setup"]["T"]), False))
    fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH, 0.56 * TEXTWIDTH))
    for ax, (title, res, T, dense) in zip(axes.flat, panels):
        ok = (lambda r: r["converged"] == 5) if dense else (lambda r: r["reached"])
        for m in ("PF-a", "PF-s"):
            rs = [res[f"{m} eta={e}"] for e in etas]
            y = np.array([r["it"] for r in rs], float)
            conv = np.array([ok(r) for r in rs])
            st = fs.STYLE[m]
            ax.plot(etas, y, color=st["color"], linestyle=st["linestyle"], linewidth=1.0,
                    zorder=st["zorder"], label=LABEL[m])
            ax.plot(np.array(etas)[conv], y[conv], linestyle="none", marker=st["marker"],
                    color=st["color"], markersize=3.4, zorder=st["zorder"] + 1)
            ax.plot(np.array(etas)[~conv], y[~conv], linestyle="none", marker=st["marker"],
                    markerfacecolor="white", markeredgecolor=st["color"],
                    markeredgewidth=0.7, markersize=3.4, zorder=st["zorder"] + 1)
        tg = res["TGDBEK"]
        ax.axhline(tg["it"], color=fs.SLOTS[0], linestyle=(0, (1, 1.5)), linewidth=0.9,
                   label="TGDBEK", zorder=2)
        ax.axhline(T, color=fs.MUTED, linestyle="--", linewidth=0.6, zorder=1,
                   label="iteration limit")
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        lo = min(min(res[f"{m} eta={e}"]["it"] for m in PF for e in etas), tg["it"])
        ax.set_ylim(max(0.7, lo / 1.6), T * 1.6)
        int_log_ticks(ax)
        ax.set_title(title)
        ax.set_xticks([0.2, 0.6, 1.0]); ax.set_xticks(np.arange(0.1, 1.01, 0.1), minor=True)
        ax.grid(False, axis="x", which="minor")
    for ax in axes[1]:
        ax.set_xlabel(r"$\eta$")
    for ax in axes[:, 0]:
        ax.set_ylabel("IT")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    fs.legend_top(fig, axes[0], ncol=4)
    save(fig, "pf-eta")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--replot", action="store_true", help="plot from the cached runs")
    ap.add_argument("--dest", default=None)
    ap.add_argument("--data", default="ex-pf.json")
    a = ap.parse_args()
    DEST = a.dest
    DATA = a.data
    if DEST:
        os.makedirs(DEST, exist_ok=True)
    fs.use()
    plot_dense()
    plot_eta()
    plot_convergence(cache("pf") if a.replot else run_traced())
