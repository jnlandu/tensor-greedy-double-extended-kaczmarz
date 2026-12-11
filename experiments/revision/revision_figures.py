#!/usr/bin/env python3
"""
revision_figures.py
===================
Figures of the revised paper (Numerical Algorithms, R1), regenerated with the
settings of the revised tables (revision_baselines.py --rcond auto):

  * every pseudoinverse uses rcond = max(rows, cols) * eps(float32);
  * TREK uses the exact projections (trk_algorithms, revised);
  * TREABK is added, with the relaxation alpha tuned for the tables
    (read from results/*-auto.json);
  * TGDBEK: eta = 0.6 (dense, sparse), 0.5 (images), as in the tables.

IT/CPU-vs-n and IT/CPU-vs-eta curves are plotted from the json results of the
tables.  Convergence histories, block sizes and reconstructions come from new
single runs on the first system of each example, in the same session.

RSE vs CPU time: for TGDBEK the elapsed time is measured at every iteration;
for the other methods, whose cost per iteration is (nearly) constant, the
k-th iterate is placed at k * (total CPU time) / IT.

Two stages: the runs are cached in results/figures/cache-*.pkl;
--replot draws the figures from the cache without running the solvers.
Style: figstyle.py (printed size, LaTeX fonts, validated palette).

Usage:  python revision_figures.py [--only eta,dense,sparse,images] [--replot] [--dest DIR]
Output: PDF (line plots) / PNG (images) in results/figures/, copied to DIR.
"""

import argparse, json, os, pickle, shutil, time

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter

import revision_baselines as rb
rb.AUTO = True                               # common rcond everywhere
import v1_experiments as rae
from v1_experiments import (device, dtype, SEED, make_partitions,
                                 trek_algorithm, trebk_algorithm,
                                 tregbk_algorithm, tgdbek_algorithm_faithful)
from trk_algorithms.methods import treabk_algorithm
import tgdbek.methods as tgm
from tensor_toolbox.tensorLinalg import t_product as tp, t_frobenius_norm as tfn

import figstyle as fs
from figstyle import METHODS, STYLE, TEXTWIDTH, SUB

RES = rb.OUT
FIGDIR = os.path.join(RES, "figures")
os.makedirs(FIGDIR, exist_ok=True)
DEST = None


def save(fig, stem, raster=False):
    ext = "png" if raster else "pdf"
    p = os.path.join(FIGDIR, f"{stem}.{ext}")
    fig.savefig(p)
    if DEST:
        shutil.copy(p, os.path.join(DEST, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"  saved {stem}.{ext}", flush=True)


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def cache(name, data=None):
    p = os.path.join(FIGDIR, f"cache-{name}.pkl")
    if data is not None:
        with open(p, "wb") as f:
            pickle.dump(data, f)
        return data
    with open(p, "rb") as f:
        return pickle.load(f)


def _sync():
    if device.type == "mps":
        torch.mps.synchronize()


# ─────────────────────────────────────────────────────────────────────────────
# Runners returning histories
# ─────────────────────────────────────────────────────────────────────────────
def lin_time(h, t):
    """k-th entry of h (h[0] = initial iterate) placed at k * t / (len(h) - 1)."""
    n = max(len(h) - 1, 1)
    return np.arange(len(h)) * t / n


def run_tgdbek_traced(A, B, T, X_ls, eta, tol, track_z=False):
    """TGDBEK (tgdbek_algorithm_faithful) with per-iteration time, |U_k|, |J_k|,
    and optionally the squared RSE^Z, ||Z^(k) - Z*||^2 / ||Z*||^2, Z* = B - A*X_ls
    (the paper and the plots use its square root, like rel_se for X).
    _pinv_apply is called with A_U (Z-step), then A_J (X-step)."""
    U, J, times, zr = [], [], [0.0], []
    orig = tgm._pinv_apply
    if track_z:
        Zs = B - tp(A, X_ls)
        zden = float(tfn(Zs)) ** 2
        zr.append(float(tfn(B - Zs)) ** 2 / zden)
    t0 = [0.0]
    calls = [0]

    def wrapped(A_blk, Y, rcond):
        out = orig(A_blk, Y, rcond)
        if calls[0] % 2 == 0:                        # Z-step: Y = Z^(k)
            U.append(A_blk.shape[1])
            if track_z:
                Zn = Y - tp(A_blk, out)
                zr.append(float(tfn(Zn - Zs)) ** 2 / zden)
        else:                                        # X-step
            J.append(A_blk.shape[0])
            _sync()
            times.append(time.time() - t0[0])
        calls[0] += 1
        return out

    tgm._pinv_apply = wrapped
    try:
        _sync()
        t0[0] = time.time()
        (X, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=eta, tol=tol,
                                                     rcond=None)
    finally:
        tgm._pinv_apply = orig
    return dict(X=X, it=int(k), cpu=float(t), h=np.asarray(h, float),
                t=np.asarray(times[:len(h)]), U=np.array(U), J=np.array(J),
                hz=np.array(zr))


def run_all(A, B, T, X_ls, tol, eta, alpha, tau=10, delta=0.7, seed=SEED,
            keep_X=False):
    m, n, _ = A.shape
    rp = make_partitions(m, tau=tau, sequential=True)
    cp = make_partitions(n, tau=tau, sequential=True)
    out = {}
    calls = [
        ("TREK",   lambda: trek_algorithm(A, B, T, X_ls, tol=tol, seed=seed, rcond=None)),
        ("TREBK",  lambda: trebk_algorithm(A, B, T, X_ls, row_partitions=rp,
                                           col_partitions=cp, tol=tol, seed=seed,
                                           rcond=None)),
        ("TREGBK", lambda: tregbk_algorithm(A, B, T, X_ls, delta=delta, row_partitions=rp,
                                            tol=tol, seed=seed, rcond=None)),
        ("TREABK", lambda: treabk_algorithm(A, B, T, X_ls, row_partitions=rp,
                                            col_partitions=cp, alpha=alpha, tol=tol,
                                            seed=seed)),
    ]
    for name, f in calls:
        (X, k, h, xh), t = f()
        del xh
        h = np.asarray(h, float)
        if len(h) == k:                  # TREABK does not record the initial RSE (= 1)
            h = np.r_[1.0, h]
        out[name] = dict(it=int(k), cpu=float(t), h=h, t=lin_time(h, t),
                         X=X if keep_X else None)
        print(f"    {name:<7} IT={k:5d}  CPU={t:7.3f}s  RSE={h[-1]:.2e}", flush=True)
    r = run_tgdbek_traced(A, B, T, X_ls, eta, tol)
    if not keep_X:
        r["X"] = None
    out["TGDBEK"] = r
    print(f"    TGDBEK  IT={r['it']:5d}  CPU={r['cpu']:7.3f}s  RSE={r['h'][-1]:.2e}",
          flush=True)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────
def log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_hist(ax, res, xkey, tol, methods=METHODS):
    for m in methods:
        h = np.where(np.isfinite(res[m]["h"]), res[m]["h"], np.nan)
        x = np.arange(len(h)) if xkey == "it" else res[m]["t"]
        fs.line(ax, x, h, m)
    log_y(ax)
    fs.tol_line(ax, tol)
    ax.set_xlabel("Iteration $k$" if xkey == "it" else "CPU time (s)")
    ax.set_ylabel("RSE")
    ax.set_xlim(left=0)


def plot_block_sizes(u_hist, j_hist, n, m, stem):
    for h, lab, bound, sfx, col in [
            (u_hist, r"$|U_k|$", n, "U", fs.SLOTS[0]),
            (j_hist, r"$|J_k|$", m, "J", fs.SLOTS[0])]:
        h = np.asarray(h, float)
        it = np.arange(len(h))
        fig, ax = plt.subplots(figsize=(SUB, 0.72 * SUB))
        ax.plot(it, h, color=col, marker="o", markersize=2.2, linewidth=1.0,
                label=lab)
        ax.axhline(h[1:].mean() if len(h) > 1 else h.mean(), color=col,
                   linestyle=(0, (1, 1.5)), linewidth=0.8,
                   label=rf"mean for $k\ge1$: {h[1:].mean():.1f}")
        ax.axhline(bound, color=fs.MUTED, linestyle="--", linewidth=0.7,
                   label=(r"$N_2$" if sfx == "U" else r"$N_1$") + f" $= {bound}$")
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Iteration $k$"); ax.set_ylabel(lab)
        ax.set_ylim(0.8, bound * 1.3)
        ax.set_xlim(left=-0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6,
                  handlelength=2.0, columnspacing=0.8)
        save(fig, f"{stem}-{sfx}")


# ─────────────────────────────────────────────────────────────────────────────
# Example 4.1 — dense
# ─────────────────────────────────────────────────────────────────────────────
def dense_problem(n, M=500, P=10, K=10, noise=1e-3):
    """First system of the convergence plots of ex1_dense.py (fresh rng(SEED))."""
    rng = np.random.default_rng(SEED)
    A = torch.from_numpy(rng.standard_normal((M, n, P)).astype(np.float32)).to(device, dtype)
    Xs = torch.from_numpy(rng.standard_normal((n, K, P)).astype(np.float32)).to(device, dtype)
    Bc = tp(A, Xs)
    g = torch.Generator(device=device); g.manual_seed(SEED)
    z = torch.randn(Bc.shape, device=device, dtype=dtype, generator=g)
    B = Bc + noise * torch.linalg.norm(Bc) / (torch.linalg.norm(z) + 1e-12) * z
    return A, B, rb.tpa(A, B, None)


def run_dense():
    d = load("ex1-dense-auto.json")
    T, TOL, ETA = 800, 1e-5, 0.6
    runs = {}
    for n in (20, 80):
        print(f"  n = {n}", flush=True)
        A, B, X_ls = dense_problem(n)
        alpha = d["per_n"][str(n)]["treabk_alpha"]
        runs[n] = run_all(A, B, T, X_ls, TOL, ETA, alpha)
        zr = run_tgdbek_traced(A, B, T, X_ls, ETA, TOL, track_z=True)
        runs[n]["TGDBEK"]["hz"] = zr["hz"]
        runs[n]["TGDBEK"]["hx"] = zr["h"]
        runs[n]["alpha"] = alpha
    return cache("dense", runs)


def plot_dense(runs):
    d = load("ex1-dense-auto.json")
    Ns = d["setup"]["N_vals"]
    for key, ylab, stem in [("it", "Iterations (IT)", "ex1-IT"),
                            ("cpu", "CPU time (s)", "ex1-CPU")]:
        fig, ax = plt.subplots(figsize=(SUB, 0.78 * SUB))
        for m in METHODS:
            y = [d["per_n"][str(n)]["results"][m][key] for n in Ns]
            fs.line(ax, Ns, y, m, every=1)
        if key == "it":
            log_y(ax)
        ax.set_xlabel("$n$"); ax.set_ylabel(ylab)
        ax.set_xticks(Ns)
        ax.legend(ncol=2, loc="upper left" if key == "cpu" else "best")
        save(fig, stem)

    TOL = 1e-5
    summary = {}
    for n in (20, 80):
        tg = runs[n]["TGDBEK"]
        summary[n] = dict(alpha=runs[n]["alpha"],
                          **{m: dict(it=runs[n][m]["it"], cpu=runs[n][m]["cpu"],
                                     rse=float(runs[n][m]["h"][-1])) for m in METHODS},
                          U=tg["U"].tolist(), J=tg["J"].tolist(),
                          z_final=float(np.sqrt(tg["hz"][-1])))
        plot_block_sizes(tg["U"], tg["J"], n, 500, f"ex1-block-sizes-n{n}")

        fig, ax = plt.subplots(figsize=(SUB, 0.72 * SUB))
        ax.plot(tg["hx"], color=fs.SLOTS[0], label=r"$\mathrm{RSE}^X$")
        ax.plot(np.sqrt(tg["hz"]), color=fs.SLOTS[0], linestyle="--", label=r"$\mathrm{RSE}^Z$")
        log_y(ax); fs.tol_line(ax, TOL)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
        ax.set_ylim(bottom=TOL / 3)
        ax.set_xlabel("Iteration $k$"); ax.set_ylabel("RSE"); ax.set_xlim(left=0)
        ax.legend(loc="upper right")
        save(fig, f"ex1-z-rse-n{n}")

    for xkey, stem in [("it", "ex1-rse-it"), ("cpu", "ex1-rse-cpu")]:
        fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 0.42 * TEXTWIDTH))
        for ax, n in zip(axes, (20, 80)):
            plot_hist(ax, runs[n], xkey, TOL)
            ax.set_title(f"$n = {n}$")
        axes[1].set_ylabel("")
        fig.tight_layout(w_pad=1.5)
        fs.legend_top(fig, axes)
        save(fig, stem)
    with open(os.path.join(FIGDIR, "fig-dense.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ─────────────────────────────────────────────────────────────────────────────
# Example 4.2 — sparse: nos5 and gre_216a
# ─────────────────────────────────────────────────────────────────────────────
def sparse_problem(name, N3, noise):
    from scipy.io import mmread
    N2 = mmread(os.path.join(rae.SS_CACHE, name, f"{name}.mtx")).shape[1] // N3
    A = rae.sparse_mtx_to_tensor(name, N2, N3)
    torch.manual_seed(1)
    Xs = torch.randn(A.shape[1], N3, A.shape[2], device=device, dtype=dtype)
    Bc = tp(A, Xs); E = torch.randn_like(Bc); E = E / (tfn(E) + 1e-12)
    B = Bc + noise * tfn(Bc) * E
    return A, B, rb.tpa(A, B, None)


SPARSE_FIG = [("nos5", 12, 1e-2, 300), ("gre_216a", 9, 1e-3, 6000)]


def run_sparse():
    s = load("ex2-sparse-auto.json")
    runs = {}
    for name, N3, noise, T in SPARSE_FIG:
        print(f"  {name}", flush=True)
        A, B, X_ls = sparse_problem(name, N3, noise)
        alpha = s["problems"][name]["results"]["TREABK"]["alpha"]
        runs[name] = run_all(A, B, T, X_ls, 1e-6, 0.6, alpha)
        runs[name]["alpha"] = alpha
        runs[name]["shape"] = tuple(A.shape)
    return cache("sparse", runs)


def plot_sparse(runs):
    TOL = 1e-6
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 0.78 * TEXTWIDTH))
    summary = {}
    for row, (name, *_rest) in zip(axes, SPARSE_FIG):
        res = runs[name]
        summary[name] = {m: dict(it=res[m]["it"], cpu=res[m]["cpu"],
                                 rse=float(res[m]["h"][-1])) for m in METHODS}
        shape = r"\times".join(str(x) for x in res["shape"])
        plot_hist(row[0], res, "it", TOL)
        plot_hist(row[1], res, "cpu", TOL)
        row[1].set_ylabel("")
        for ax in row:
            ax.set_title(r"\texttt{" + name.replace("_", r"\_") + "}" + f" (${shape}$)")
    fig.tight_layout(w_pad=1.5, h_pad=1.2)
    fs.legend_top(fig, axes[0])
    save(fig, "ex2-convergence")
    with open(os.path.join(FIGDIR, "fig-sparse.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ─────────────────────────────────────────────────────────────────────────────
# Examples 4.3–4.4 — images
# ─────────────────────────────────────────────────────────────────────────────
def _image_problems():
    return [("color", "ex3", rae.make_blur_tensor(200, 3, sigma=4.0, band=32),
             rae.load_rgb_tensor(rb.FLOWER, N=200), 1e-2),
            ("gray", "gray", rae.make_blur_tensor(128, 27, sigma=4.0, band=64),
             rae.make_shepp_logan_tensor(N=128, p=27), 1e-3)]


def run_images():
    im = load("ex3-ex4-images-auto.json")
    runs = {}
    for name, prefix, A, X_true, noise in _image_problems():
        print(f"  {name}", flush=True)
        Bc = tp(A, X_true)
        B = Bc + rae.make_noise(Bc, noise, SEED)
        X_ls = rb.tpa(A, B, None)
        alpha = im["problems"][name]["results"]["TREABK"]["alpha"]
        res = run_all(A, B, 1000, X_ls, 1e-5, 0.5, alpha, keep_X=True)
        res.update(alpha=alpha, X_true=rb._np(X_true), B=rb._np(B), X_ls=rb._np(X_ls),
                   psnr_ref=rb._psnr(X_ls, X_true))
        runs[name] = res
    return cache("images", runs)


def _imsave(img, stem, gray):
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(1.6, 1.6 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.clip(img, 0, 1), cmap="gray" if gray else None,
              vmin=0 if gray else None, vmax=1 if gray else None,
              interpolation="nearest")
    ax.axis("off")
    p = os.path.join(FIGDIR, f"{stem}.png")
    fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0)
    if DEST:
        shutil.copy(p, os.path.join(DEST, f"{stem}.png"))
    plt.close(fig)
    print(f"  saved {stem}.png", flush=True)


def plot_images(runs):
    summary = {}
    for name, prefix in [("color", "ex3"), ("gray", "gray")]:
        res = runs[name]
        gray = name == "gray"
        c = res["X_true"].shape[2] // 2
        sl = (lambda X: np.asarray(X)[..., c]) if gray else np.asarray
        _imsave(sl(res["X_true"]), "gray-original" if gray else "ex3-origin-after-resh", gray)
        Bd = sl(res["B"])                    # ||A_1||_2 ~ 1/(sigma*pi): shown rescaled
        _imsave((Bd - Bd.min()) / (Bd.max() - Bd.min()), f"{prefix}-blur", gray)
        _imsave(sl(res["X_ls"]), f"{prefix}-xls", gray)
        summary[name] = dict(alpha=res["alpha"], psnr_ref=res["psnr_ref"])
        for m in METHODS:
            _imsave(sl(res[m]["X"]), f"{prefix}-{m.lower()}", gray)
            summary[name][m] = dict(it=res[m]["it"], cpu=res[m]["cpu"],
                                    rse=float(res[m]["h"][-1]),
                                    psnr=rb._psnr(res[m]["X"], res["X_true"]))
        fig, ax = plt.subplots(figsize=(0.75 * TEXTWIDTH, 0.42 * TEXTWIDTH))
        plot_hist(ax, res, "it", 1e-5)
        ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
        save(fig, f"{prefix}-plot")
    with open(os.path.join(FIGDIR, "fig-images.json"), "w") as f:
        json.dump(summary, f, indent=1)


# ─────────────────────────────────────────────────────────────────────────────
# Example 4.5 — eta
# ─────────────────────────────────────────────────────────────────────────────
def run_eta():
    e = load("ex5-eta-dense-auto.json")
    etas = e["setup"]["etas"]
    M, N, P, K, T, TOL = 500, 20, 10, 10, 2000, 1e-6
    runs = {}
    for noise in (1e-2, 1e-1):
        rng = np.random.default_rng(SEED)
        A = torch.from_numpy(rng.standard_normal((M, N, P)).astype(np.float32)).to(device)
        Xs = torch.from_numpy(rng.standard_normal((N, K, P)).astype(np.float32)).to(device)
        Bc = tp(A, Xs)
        g = torch.Generator(device=device); g.manual_seed(SEED)
        z = torch.randn(Bc.shape, device=device, dtype=dtype, generator=g)
        B = Bc + noise * torch.linalg.norm(Bc) / (torch.linalg.norm(z) + 1e-12) * z
        X_ls = rb.tpa(A, B, None)
        runs[noise] = {}
        for eta in etas:
            r = run_tgdbek_traced(A, B, T, X_ls, eta, TOL)
            runs[noise][eta] = dict(it=r["it"], h=r["h"])
        print(f"  noise {noise:g}: " + ", ".join(f"{k}:{v['it']}" for k, v in runs[noise].items()),
              flush=True)
    return cache("eta", runs)


def plot_eta(runs):
    e = load("ex5-eta-dense-auto.json")
    etas = e["setup"]["etas"]
    fig, axes = plt.subplots(1, 2, figsize=(0.9 * TEXTWIDTH, 0.36 * TEXTWIDTH))
    for noise, st in [("0.01", dict(marker="o", linestyle="-", color=fs.SLOTS[0])),
                      ("0.1", dict(marker="s", linestyle="--", color=fs.SLOTS[1]))]:
        rows = e["noise"][noise]
        lab = f"$a = 10^{{{int(np.log10(float(noise)))}}}$"
        for ax, key in zip(axes, ("it", "cpu")):
            ax.plot(etas, [rows[str(x)][key] for x in etas], label=lab, **st)
    for ax, ylab in zip(axes, ("Iterations (IT)", "CPU time (s)")):
        log_y(ax)
        ax.set_xlabel(r"$\eta$"); ax.set_ylabel(ylab)
        ax.set_xticks(etas[1::2]); ax.set_xticklabels([f"{x:.1f}" for x in etas[1::2]])
        ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    save(fig, "eta-convergence")

    # sequential encoding for the ordered eta: one hue, light -> dark
    ramp = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
            "#1757ac", "#0f4a96", "#0e3d7e"]
    for noise, stem in [(1e-2, "eta-rse-it"), (1e-1, "eta-rse-it-noise1e-1")]:
        fig, ax = plt.subplots(figsize=(SUB, 0.7 * SUB))
        for i, eta in enumerate(etas):
            r = runs[noise][eta]
            ax.plot(np.arange(len(r["h"])), r["h"], color=ramp[i], linewidth=1.0,
                    marker="o" if len(r["h"]) < 6 else None, markersize=2.5,
                    label=f"{eta:.1f} ({r['it']})")
        log_y(ax); fs.tol_line(ax, 1e-6)
        ax.set_xscale("symlog", linthresh=10, linscale=0.8); ax.set_xlim(left=0)
        ax.set_xlabel("Iteration $k$"); ax.set_ylabel("RSE")
        ax.legend(ncol=5, title=r"$\eta$ (IT)", fontsize=6, title_fontsize=6,
                  loc="upper center", bbox_to_anchor=(0.5, -0.3), handlelength=1.4,
                  columnspacing=0.7)
        save(fig, stem)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="eta,dense,sparse,images")
    ap.add_argument("--replot", action="store_true", help="plot from the cached runs")
    ap.add_argument("--dest", default=None)
    a = ap.parse_args()
    DEST = a.dest
    if DEST:
        os.makedirs(DEST, exist_ok=True)
    fs.use()
    stages = dict(eta=(run_eta, plot_eta), dense=(run_dense, plot_dense),
                  sparse=(run_sparse, plot_sparse), images=(run_images, plot_images))
    for k in a.only.split(","):
        run, plot = stages[k]
        print(f"\n== {k} ==", flush=True)
        plot(cache(k) if a.replot else run())
