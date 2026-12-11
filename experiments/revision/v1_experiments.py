#!/usr/bin/env python3
"""
v1_experiments.py
=================
Experiment code of the first version of the paper (problem generators, TREK/TREBK/TREGBK
wrappers, image operators). The revision scripts in this folder import their problem
setup and helpers from here, so that they use exactly the same data.

It can still be run on its own (python v1_experiments.py) to reproduce the first-version
experiments; results then go to ./results/ and figures to ./results/v1-figures/.

Data: the SuiteSparse matrices are read from ../data/suitesparse/ (override with the
environment variable TGDBEK_SUITESPARSE); the color test image is read from
<repo>/imgs/flower.jpg (override with TGDBEK_IMGS), which is not part of the repository.
"""

import sys, os, time, argparse, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.io import mmread

# ── optional image libs (needed only for Ex 4.3–4.5) ──────────────────────────
try:
    import imageio.v3 as iio
    from skimage import transform as sk_transform, img_as_float32, data as sk_data
    from skimage.transform import rotate as sk_rotate
    from skimage.metrics import peak_signal_noise_ratio as psnr, \
                                structural_similarity as ssim
    _HAVE_IMAGE = True
except ImportError:
    _HAVE_IMAGE = False
    warnings.warn("scikit-image / imageio not found; image examples will be skipped.")

# ── paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_TGDBEK = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SS_CACHE    = os.environ.get("TGDBEK_SUITESPARSE",
                             os.path.join(REPO_TGDBEK, "experiments", "data", "suitesparse"))
IMGS_DIR    = os.environ.get("TGDBEK_IMGS", os.path.join(REPO_TGDBEK, "imgs"))
OUTDIR      = os.path.join(SCRIPT_DIR, "results")
PAPER_FIGS  = os.path.join(OUTDIR, "v1-figures")

for d in [OUTDIR, PAPER_FIGS]:
    os.makedirs(d, exist_ok=True)

sys.path.insert(0, REPO_TGDBEK)       # the tgdbek package of this repository

from tgdbek.methods import tgdbek_algorithm_faithful
from trk_algorithms.methods import (trek_algorithm, trebk_algorithm,
                                    tregbk_algorithm)
from trk_algorithms.utils import make_partitions, rel_se

# ── device ─────────────────────────────────────────────────────────────────────
device = (torch.device("mps")  if torch.backends.mps.is_available()  else
          torch.device("cuda") if torch.cuda.is_available()          else
          torch.device("cpu"))
dtype  = torch.float32
print(f"Device: {device}")

SEED = 1234
FIG_DPI = 600      # was 150; Springer wants >=300 dpi for halftones

# ══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

def make_tensor_problem(m, n, p, K, noise, rng):
    """Random Gaussian overdetermined tensor system (B = A*X* + eps)."""
    A_np   = rng.standard_normal((m, n, p)).astype(np.float32)
    Xs_np  = rng.standard_normal((n, K, p)).astype(np.float32)
    A   = torch.from_numpy(A_np).to(device=device, dtype=dtype)
    Xs  = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa
    B_clean = tp(A, Xs)
    g = torch.Generator(device=device); g.manual_seed(SEED)
    zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
    eps  = noise * torch.linalg.norm(B_clean) / (torch.linalg.norm(zeta) + 1e-12) * zeta
    B    = B_clean + eps
    X_ls = tpa(A, B, rcond=1e-12)
    return A, B, X_ls


def sparse_mtx_to_tensor(name, N2, N3, fill_cols=None):
    """
    Load a SuiteSparse .mtx file and reshape to a (m, N2, N3) tensor.
    fill_cols: if not None, take the first fill_cols columns before reshaping
               (used when N2*N3 < actual n).
    """
    path  = os.path.join(SS_CACHE, name, f"{name}.mtx")
    M_sp  = mmread(path)
    M     = np.array(M_sp.todense(), dtype=np.float32)
    m     = M.shape[0]
    ncols = N2 * N3 if fill_cols is None else fill_cols
    M_sub = M[:, :ncols]
    if M_sub.shape[1] < N2 * N3:
        pad = np.zeros((m, N2 * N3 - M_sub.shape[1]), dtype=np.float32)
        M_sub = np.concatenate([M_sub, pad], axis=1)
    # order="F" matches the notebook's MATLAB-like column-major reshape:
    # frontal slice k = columns [k*N2 : (k+1)*N2] of the original matrix
    A = torch.from_numpy(M_sub.reshape((m, N2, N3), order="F")).to(device=device, dtype=dtype)
    return A


def make_noise(B_clean, noise_level, seed):
    g   = torch.Generator(device=B_clean.device)
    g.manual_seed(seed)
    zeta = torch.randn(B_clean.shape, device=B_clean.device,
                       dtype=B_clean.dtype, generator=g)
    zeta = zeta / (torch.linalg.norm(zeta) + 1e-12)
    return noise_level * torch.linalg.norm(B_clean) * zeta


def run_methods(A, B, X_ls, T, eta, delta, tau,
                rcond_tgdbek=1e-12, n_trials=1, seed=SEED):
    """
    Run TREK, TREBK, TREGBK, TGDBEK and return a list of result dicts.
    If n_trials > 1, averages IT and CPU over trials (re-seeds each trial).
    """
    m, n, p = A.shape

    row_parts = make_partitions(m, tau=tau, sequential=True)
    col_parts = make_partitions(n, tau=tau, sequential=True)

    def _run_once(trial_seed):
        res = {}

        (_, k, h, _), t = trek_algorithm(A, B, T, X_ls, tol=1e-5, seed=trial_seed)
        res["TREK"]   = dict(it=k, cpu=t, rse=float(h[-1]), hist=h)

        (_, k, h, _), t = trebk_algorithm(A, B, T, X_ls,
                                           row_partitions=row_parts,
                                           col_partitions=col_parts,
                                           tol=1e-5, seed=trial_seed)
        res["TREBK"]  = dict(it=k, cpu=t, rse=float(h[-1]), hist=h)

        (_, k, h, _), t = tregbk_algorithm(A, B, T, X_ls, delta=delta,
                                            row_partitions=row_parts,
                                            tol=1e-5, rcond=1e-12,
                                            seed=trial_seed)
        res["TREGBK"] = dict(it=k, cpu=t, rse=float(h[-1]), hist=h)

        (X_tg, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls,
                                                         eta=eta, tol=1e-5,
                                                         rcond=rcond_tgdbek)
        res["TGDBEK"] = dict(it=k, cpu=t, rse=float(h[-1]), hist=h, X=X_tg)

        return res

    if n_trials == 1:
        return _run_once(seed)

    # Average over trials
    all_res = [_run_once(seed + i) for i in range(n_trials)]
    avg = {}
    for method in all_res[0]:
        avg[method] = dict(
            it  = np.mean([r[method]["it"]  for r in all_res]),
            cpu = np.mean([r[method]["cpu"] for r in all_res]),
            rse = np.mean([r[method]["rse"] for r in all_res]),
            hist=          all_res[0][method]["hist"],   # representative run
        )
    return avg


def print_table(title, rows):
    """rows: list of (Method, IT, CPU, RSE)"""
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")
    print(f"  {'Method':<10} {'IT':>8} {'CPU (s)':>10} {'RSE':>14}")
    print(f"  {'-'*46}")
    for method, it, cpu, rse in rows:
        it_str  = f"{it:.0f}" if isinstance(it, float) else str(it)
        rse_str = f"{rse:.3e}" if rse == rse else "NaN"
        print(f"  {method:<10} {it_str:>8} {cpu:>10.3f} {rse_str:>14}")
    print(f"{'='*65}\n")


def save_fig(fig, stem, subdir=""):
    """Save to results/ and optionally to paper figures dir."""
    dest = os.path.join(OUTDIR, subdir)
    os.makedirs(dest, exist_ok=True)
    p1 = os.path.join(dest, f"{stem}.png")
    fig.savefig(p1, dpi=FIG_DPI, bbox_inches="tight")
    p2 = os.path.join(PAPER_FIGS, f"{stem}.png")
    fig.savefig(p2, dpi=FIG_DPI, bbox_inches="tight")
    # vector copy for print (Springer/Elsevier line-art requirement)
    fig.savefig(os.path.join(dest, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(PAPER_FIGS, f"{stem}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {p1}")


METHODS      = ["TREK", "TREBK", "TREGBK", "TGDBEK"]
METHOD_STYLE = {
    "TREK":   dict(color="tab:blue",   linestyle="-",  marker="o"),
    "TREBK":  dict(color="tab:orange", linestyle="--", marker="s"),
    "TREGBK": dict(color="tab:green",  linestyle="-.", marker="^"),
    "TGDBEK": dict(color="tab:red",    linestyle="-",  marker="*"),
}


def tgdbek_with_z_rse(A, B, T, x_ls, eta=0.9, tol=1e-5, rcond=1e-12):
    """Run TGDBEK while tracking both X-RSE and Z-RSE.

    Z* = B - A·x_ls  (the range-complement component: null(A^T) projection of B).
    Z-RSE(k) = ‖Z^(k) - Z*‖_F² / ‖Z*‖_F²

    Returns ((X_np, iters, x_rse_hist, z_rse_hist), runtime).
    """
    from tensor_toolbox.tensorLinalg import (
        t_product as _tp, t_pinv_apply as _tpa,
        t_transpose as _tt, t_frobenius_norm as _tfn,
    )
    Z_star  = B - _tp(A, x_ls)
    z_denom = float(_tfn(Z_star) ** 2) + 1e-12

    m, n, p = A.shape
    K = x_ls.shape[1]
    X = torch.zeros((n, K, p), device=A.device, dtype=A.dtype)
    Z = B.clone()

    col_sq = torch.sum(A**2, dim=(0, 2)) + 1e-12
    row_sq = torch.sum(A**2, dim=(1, 2)) + 1e-12

    x_hist = [float(rel_se(X, x_ls))]
    z_hist = [float(_tfn(Z - Z_star) ** 2) / z_denom]

    t0 = time.time()
    with torch.no_grad():
        for k in range(T):
            tA  = _tt(A)
            tAZ = _tp(tA, Z)
            s_z = torch.sum(tAZ**2, dim=(1, 2)) / col_sq
            del tA, tAZ
            U   = torch.where(s_z >= eta * torch.max(s_z))[0]
            del s_z
            Au  = A[:, U, :]
            Z   = Z - _tp(Au, _tpa(Au, Z, rcond=rcond))
            del Au, U

            R   = B - Z - _tp(A, X)
            s_x = torch.sum(R**2, dim=(1, 2)) / row_sq
            J   = torch.where(s_x >= eta * torch.max(s_x))[0]
            del R, s_x
            Aj  = A[J, :, :]
            rhs = B[J,:,:] - Z[J,:,:] - _tp(Aj, X)
            X   = X + _tpa(Aj, rhs, rcond=rcond)
            del Aj, rhs, J

            xr = float(rel_se(X, x_ls))
            zr = float(_tfn(Z - Z_star) ** 2) / z_denom
            x_hist.append(xr)
            z_hist.append(zr)
            if xr < tol:
                break

    return (X.cpu().numpy(), k + 1,
            np.array(x_hist), np.array(z_hist)), time.time() - t0


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE UTILITIES  (Examples 4.3–4.5)
# ══════════════════════════════════════════════════════════════════════════════

def toeplitz_torch(c, r):
    c, r = c.flatten(), r.flatten()
    m, n = c.numel(), r.numel()
    i = torch.arange(m, device=c.device)[:, None]
    j = torch.arange(n, device=c.device)[None, :]
    diff = i - j
    return torch.where(diff >= 0, c[diff], r[-diff])


def make_blur_tensor(N, p, sigma=4.0, band=32):
    """Build the (N, N, p) Gaussian-Toeplitz blur tensor."""
    t = torch.arange(N, device=device, dtype=dtype)
    z = torch.zeros(N, device=device, dtype=dtype)
    z[:band] = torch.exp(-(t[:band] ** 2) / (2 * sigma ** 2))
    c  = torch.cat([z[:1], torch.flip(z[1:], dims=[0])], dim=0)
    A0 = toeplitz_torch(c, z)
    A0 = (1 / (sigma * torch.pi)) * A0 / (A0.sum(dim=1, keepdim=True) + 1e-12)
    A  = torch.zeros((N, N, p), device=device, dtype=dtype)
    A[:, :, 0] = A0
    return A


def load_rgb_tensor(path, N=200):
    img = iio.imread(path)
    img = img_as_float32(img)
    img = sk_transform.resize(img, (N, N), anti_aliasing=True,
                              preserve_range=True).astype(np.float32)
    img = np.clip(img, 0.0, 1.0)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    return torch.from_numpy(img).to(device=device, dtype=dtype)


def tensor_to_np(X):
    return np.clip(X.detach().cpu().numpy(), 0.0, 1.0)


def make_shepp_logan_tensor(N=128, p=27):
    base = sk_data.shepp_logan_phantom().astype(np.float32)
    base = sk_transform.resize(base, (N, N), anti_aliasing=True).astype(np.float32)
    base = np.clip(base, 0.0, 1.0)
    angles = np.linspace(-8, 8, p)
    scales = 0.95 + 0.1 * np.sin(np.linspace(0, 2 * np.pi, p))
    vol = np.zeros((N, N, p), dtype=np.float32)
    for k in range(p):
        sl = sk_rotate(base, float(angles[k]), resize=False,
                       mode="edge", preserve_range=True).astype(np.float32)
        vol[:, :, k] = np.clip(scales[k] * sl, 0.0, 1.0)
    return torch.from_numpy(vol).to(device=device, dtype=dtype)


def run_image_experiment(A, B, X_star, X_ls, T, eta, delta,
                         tau, rcond_tgdbek, name):
    """Run TREK, TREBK, TREGBK, TGDBEK on an image deblurring tensor system."""
    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    m, n, p = A.shape
    row_parts = make_partitions(m, tau=tau, sequential=True)
    col_parts = make_partitions(n, tau=tau, sequential=True)

    print(f"  Running TREK ...")
    (X_tr, k_tr, h_tr, _), t_tr = trek_algorithm(
        A, B, T, X_ls, tol=1e-5, seed=SEED)

    print(f"  Running TREBK ...")
    (X_tb, k_tb, h_tb, _), t_tb = trebk_algorithm(
        A, B, T, X_ls,
        row_partitions=row_parts, col_partitions=col_parts,
        tol=1e-5, seed=SEED)

    print(f"  Running TREGBK ...")
    (X_tg2, k_tg2, h_tg2, _), t_tg2 = tregbk_algorithm(
        A, B, T, X_ls, delta=delta,
        row_partitions=row_parts, tol=1e-5, rcond=1e-12, seed=SEED)

    print(f"  Running TGDBEK ...")
    (X_tg, k_tg, h_tg, h_z_tg), t_tg = tgdbek_with_z_rse(
        A, B, T, X_ls, eta=eta, tol=1e-5, rcond=rcond_tgdbek)

    results = {
        "TREK":   dict(X=X_tr,  it=k_tr,  cpu=t_tr,  hist=h_tr),
        "TREBK":  dict(X=X_tb,  it=k_tb,  cpu=t_tb,  hist=h_tb),
        "TREGBK": dict(X=X_tg2, it=k_tg2, cpu=t_tg2, hist=h_tg2),
        "TGDBEK": dict(X=X_tg,  it=k_tg,  cpu=t_tg,  hist=h_tg, z_hist=h_z_tg),
    }

    orig_np = tensor_to_np(X_star)
    blur_np = tensor_to_np(B)

    # Compute PSNR / SSIM
    is_color = (p <= 4)   # treat p≤4 as RGB-like, else slice-wise
    for method, r in results.items():
        Xrec = np.clip(r["X"], 0.0, 1.0)
        if is_color:
            r["psnr"] = float(psnr(orig_np, Xrec, data_range=1.0))
            r["ssim"] = float(ssim(orig_np, Xrec,
                                   channel_axis=-1, data_range=1.0))
        else:
            # use central slice
            sl = p // 2
            r["psnr"] = float(psnr(orig_np[..., sl], Xrec[..., sl],
                                   data_range=1.0))
            r["ssim"] = float(ssim(orig_np[..., sl], Xrec[..., sl],
                                   data_range=1.0))
        r["rse"] = float(r["hist"][-1])

    return results, orig_np, blur_np


def save_image_grid(results, orig_np, blur_np, name, is_color, central_slice=None):
    """Save individual reconstructed images and a summary convergence plot."""
    def _show(ax, img, title):
        if is_color:
            ax.imshow(np.clip(img, 0, 1))
        else:
            ax.imshow(np.clip(img[..., central_slice], 0, 1), cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    # Individual images
    fig, axes = plt.subplots(1, 2 + len(METHODS),
                             figsize=(3 * (2 + len(METHODS)), 3))
    _show(axes[0], orig_np, "Original (X*)")
    _show(axes[1], blur_np, "Blurred + noise")
    for ax, method in zip(axes[2:], METHODS):
        Xrec = np.clip(results[method]["X"], 0, 1)
        r = results[method]
        _show(ax, Xrec, f"{method}\nIT={r['it']} RSE={r['rse']:.1e}")
    plt.tight_layout()
    save_fig(fig, f"{name}-summary")

    # Save each image individually (for paper figures)
    # Original
    fig2, ax2 = plt.subplots(figsize=(3, 3))
    _show(ax2, orig_np, "Original (X*)")
    plt.tight_layout()
    save_fig(fig2, f"{name}-original")

    # Blurred
    fig3, ax3 = plt.subplots(figsize=(3, 3))
    _show(ax3, blur_np, "Blurred + noise")
    plt.tight_layout()
    save_fig(fig3, f"{name}-blur")

    for method in METHODS:
        Xrec = np.clip(results[method]["X"], 0, 1)
        fig4, ax4 = plt.subplots(figsize=(3, 3))
        _show(ax4, Xrec, method)
        plt.tight_layout()
        save_fig(fig4, f"{name}-{method.lower()}")

    # Convergence plot: X-RSE for all methods + Z-RSE for TGDBEK
    fig5, (ax5, ax5z) = plt.subplots(1, 2, figsize=(13, 5))
    for method in METHODS:
        h  = results[method]["hist"]
        st = METHOD_STYLE[method]
        ax5.semilogy(h, label=method,
                     color=st["color"], linestyle=st["linestyle"],
                     markevery=max(1, len(h)//20), marker=st["marker"],
                     markersize=5, linewidth=1.5)
    ax5.axhline(1e-5, color="k", linestyle=":", linewidth=1, label="tol=1e-5")
    ax5.set_xlabel("Iteration", fontsize=12)
    ax5.set_ylabel("RSE  ($\\|\\mathcal{X}^{(k)}-\\mathcal{X}^*\\|_F^2/\\|\\mathcal{X}^*\\|_F^2$)", fontsize=10)
    ax5.set_title(f"X-iterate RSE — {name.upper()}", fontsize=11)
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)

    # Z-RSE for TGDBEK
    hz = results["TGDBEK"].get("z_hist")
    st_tg = METHOD_STYLE["TGDBEK"]
    if hz is not None:
        ax5z.semilogy(hz, label="TGDBEK Z-RSE",
                      color=st_tg["color"], linestyle="--", linewidth=2.0)
    ax5z.axhline(1e-5, color="k", linestyle=":", linewidth=1, label="tol=1e-5")
    ax5z.set_xlabel("Iteration", fontsize=12)
    ax5z.set_ylabel("Z-RSE  ($\\|\\mathcal{Z}^{(k)}-\\mathcal{Z}^*\\|_F^2/\\|\\mathcal{Z}^*\\|_F^2$)", fontsize=10)
    ax5z.set_title(f"Z-iterate RSE (TGDBEK) — {name.upper()}", fontsize=11)
    ax5z.legend(fontsize=9)
    ax5z.grid(True, alpha=0.3)

    plt.tight_layout()
    save_fig(fig5, f"{name}-convergence")


def print_image_table(title, results):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    print(f"  {'Method':<10} {'IT':>6} {'CPU (s)':>10} {'RSE':>12} "
          f"{'PSNR (dB)':>12} {'SSIM':>8}")
    print(f"  {'-'*60}")
    for method in METHODS:
        r = results[method]
        print(f"  {method:<10} {r['it']:>6} {r['cpu']:>10.3f} "
              f"{r['rse']:>12.3e} {r['psnr']:>12.2f} {r['ssim']:>8.4f}")
    print(f"{'='*70}\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.1 — Dense overdetermined tensor systems
# ══════════════════════════════════════════════════════════════════════════════

def example_dense():
    print("\n" + "█"*65)
    print("  EXAMPLE 4.1  Dense overdetermined tensor systems")
    print("  A ∈ R^{500×n×10}, n ∈ {20,30,40,50,60,80}, noise=1e-3")
    print("  5 independent trials, max_iter=800, eta=0.6, tau=10")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    N_vals   = [20, 30, 40, 50, 60, 80]
    M, P, K  = 500, 10, 10   # m, p (tubal), K (RHS)
    T        = 800
    ETA      = 0.6
    DELTA    = 0.7
    TAU      = 10
    NOISE    = 1e-3
    N_TRIALS = 5

    rows_it  = {m: [] for m in METHODS}
    rows_cpu = {m: [] for m in METHODS}

    rng = np.random.default_rng(SEED)

    for n in N_vals:
        print(f"\n  n = {n} ...")
        A_trials, B_trials, Xls_trials = [], [], []
        for trial in range(N_TRIALS):
            A_np  = rng.standard_normal((M, n, P)).astype(np.float32)
            Xs_np = rng.standard_normal((n, K, P)).astype(np.float32)
            A_t   = torch.from_numpy(A_np).to(device=device, dtype=dtype)
            Xs_t  = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
            B_clean = tp(A_t, Xs_t)
            g = torch.Generator(device=device); g.manual_seed(SEED + trial)
            zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
            eps  = NOISE * torch.linalg.norm(B_clean) / (
                       torch.linalg.norm(zeta) + 1e-12) * zeta
            B_t  = B_clean + eps
            Xls_t = tpa(A_t, B_t, rcond=1e-12)
            A_trials.append(A_t)
            B_trials.append(B_t)
            Xls_trials.append(Xls_t)

        # Partition once per n (same size across trials)
        row_parts = make_partitions(M, tau=TAU, sequential=True)
        col_parts = make_partitions(n, tau=TAU, sequential=True)

        accum = {m: dict(it=[], cpu=[]) for m in METHODS}

        for i in range(N_TRIALS):
            A_t, B_t, Xls_t = A_trials[i], B_trials[i], Xls_trials[i]

            (_, k, _, _), t = trek_algorithm(A_t, B_t, T, Xls_t,
                                             tol=1e-5, seed=SEED + i)
            accum["TREK"]["it"].append(k); accum["TREK"]["cpu"].append(t)

            (_, k, _, _), t = trebk_algorithm(A_t, B_t, T, Xls_t,
                                              row_partitions=row_parts,
                                              col_partitions=col_parts,
                                              tol=1e-5, seed=SEED + i)
            accum["TREBK"]["it"].append(k); accum["TREBK"]["cpu"].append(t)

            (_, k, _, _), t = tregbk_algorithm(A_t, B_t, T, Xls_t,
                                               delta=DELTA,
                                               row_partitions=row_parts,
                                               tol=1e-5, seed=SEED + i)
            accum["TREGBK"]["it"].append(k); accum["TREGBK"]["cpu"].append(t)

            (_, k, _, _), t = tgdbek_algorithm_faithful(A_t, B_t, T, Xls_t,
                                                         eta=ETA, tol=1e-5,
                                                         rcond=1e-12)
            accum["TGDBEK"]["it"].append(k); accum["TGDBEK"]["cpu"].append(t)

        for m in METHODS:
            rows_it[m].append(round(np.mean(accum[m]["it"])))
            rows_cpu[m].append(round(np.mean(accum[m]["cpu"]), 3))
            print(f"    {m:<8}  IT={rows_it[m][-1]:4}  CPU={rows_cpu[m][-1]:.3f}s")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*78}")
    print("  TABLE 1  IT and CPU (averaged over 5 trials)")
    print(f"  {'Method':<8}", end="")
    for n in N_vals:
        print(f"  {'n='+str(n):>12}", end="")
    print()
    print(f"  {'-'*74}")
    for m in METHODS:
        print(f"  {m:<8}", end="")
        for i, n in enumerate(N_vals):
            print(f"  {rows_it[m][i]:>5} / {rows_cpu[m][i]:.3f}", end="")
        print()
    print(f"{'='*78}\n")

    # ── Figures: IT vs n and CPU vs n ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for m in METHODS:
        st = METHOD_STYLE[m]
        axes[0].plot(N_vals, rows_it[m],  label=m,
                     color=st["color"], linestyle=st["linestyle"],
                     marker=st["marker"], linewidth=1.8)
        axes[1].plot(N_vals, rows_cpu[m], label=m,
                     color=st["color"], linestyle=st["linestyle"],
                     marker=st["marker"], linewidth=1.8)
    for ax, ylabel, title in zip(axes,
                                  ["Iterations (IT)", "CPU time (s)"],
                                  ["Iteration count vs n", "CPU time vs n"]):
        ax.set_xlabel("n (column dimension)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "ex1-IT-CPU", "ex1")

    # Separate IT / CPU for paper
    for col, key, stem in [("Iterations (IT)", rows_it, "ex1-IT"),
                            ("CPU time (s)",    rows_cpu, "ex1-CPU")]:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        for m in METHODS:
            st = METHOD_STYLE[m]
            ax2.plot(N_vals, key[m], label=m,
                     color=st["color"], linestyle=st["linestyle"],
                     marker=st["marker"], linewidth=1.8)
        ax2.set_xlabel("n", fontsize=12)
        ax2.set_ylabel(col, fontsize=12)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        save_fig(fig2, stem)

    # ── RSE convergence for n=20 and n=80 ────────────────────────────────────
    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5))
    for ax3, n_plot in zip(axes3, [20, 80]):
        rng2 = np.random.default_rng(SEED)
        A_np  = rng2.standard_normal((M, n_plot, P)).astype(np.float32)
        Xs_np = rng2.standard_normal((n_plot, K, P)).astype(np.float32)
        A_t   = torch.from_numpy(A_np).to(device=device, dtype=dtype)
        Xs_t  = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
        B_clean = tp(A_t, Xs_t)
        g = torch.Generator(device=device); g.manual_seed(SEED)
        zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
        eps  = NOISE * torch.linalg.norm(B_clean) / (
                   torch.linalg.norm(zeta) + 1e-12) * zeta
        B_t  = B_clean + eps
        Xls_t = tpa(A_t, B_t, rcond=1e-12)

        row_p = make_partitions(M,     tau=TAU, sequential=True)
        col_p = make_partitions(n_plot, tau=TAU, sequential=True)

        for method, fn, kw in [
            ("TREK",   trek_algorithm,   dict(tol=1e-5, seed=SEED)),
            ("TREBK",  trebk_algorithm,  dict(row_partitions=row_p,
                                              col_partitions=col_p, tol=1e-5,
                                              seed=SEED)),
            ("TREGBK", tregbk_algorithm, dict(delta=DELTA,
                                              row_partitions=row_p,
                                              tol=1e-5, seed=SEED)),
        ]:
            (_, _, h, _), _ = fn(A_t, B_t, T, Xls_t, **kw)
            st = METHOD_STYLE[method]
            ax3.semilogy(h, label=method,
                         color=st["color"], linestyle=st["linestyle"],
                         linewidth=1.5)

        (_, _, h_tg, h_z_tg), _ = tgdbek_with_z_rse(A_t, B_t, T, Xls_t,
                                                      eta=ETA, tol=1e-5,
                                                      rcond=1e-12)
        st = METHOD_STYLE["TGDBEK"]
        ax3.semilogy(h_tg, label="TGDBEK (X-RSE)",
                     color=st["color"], linestyle=st["linestyle"], linewidth=1.5)
        ax3.semilogy(h_z_tg, label="TGDBEK (Z-RSE)",
                     color=st["color"], linestyle="--", linewidth=1.5, alpha=0.7)

        ax3.axhline(1e-5, color="k", linestyle=":", linewidth=1)
        ax3.set_xlabel("Iteration", fontsize=11)
        ax3.set_ylabel("RSE", fontsize=11)
        ax3.set_title(f"n = {n_plot}", fontsize=11)
        ax3.legend(fontsize=7)
        ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    save_fig(fig3, "ex1-rse-it")

    # Separate figure: TGDBEK X-RSE vs Z-RSE for n=20 and n=80
    fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5))
    for ax4, n_plot in zip(axes4, [20, 80]):
        rng3 = np.random.default_rng(SEED)
        A_np  = rng3.standard_normal((M, n_plot, P)).astype(np.float32)
        Xs_np = rng3.standard_normal((n_plot, K, P)).astype(np.float32)
        A_t   = torch.from_numpy(A_np).to(device=device, dtype=dtype)
        Xs_t  = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
        B_clean = tp(A_t, Xs_t)
        g = torch.Generator(device=device); g.manual_seed(SEED)
        zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
        eps  = NOISE * torch.linalg.norm(B_clean) / (
                   torch.linalg.norm(zeta) + 1e-12) * zeta
        B_t   = B_clean + eps
        Xls_t = tpa(A_t, B_t, rcond=1e-12)

        (_, _, h_tg, h_z_tg), _ = tgdbek_with_z_rse(A_t, B_t, T, Xls_t,
                                                      eta=ETA, tol=1e-5, rcond=1e-12)
        ax4.semilogy(h_tg,   label="X-RSE  $\\|\\mathcal{X}^{(k)}-\\mathcal{X}^*\\|_F^2/\\|\\mathcal{X}^*\\|_F^2$",
                     color="tab:red",  linestyle="-",  linewidth=2.0)
        ax4.semilogy(h_z_tg, label="Z-RSE  $\\|\\mathcal{Z}^{(k)}-\\mathcal{Z}^*\\|_F^2/\\|\\mathcal{Z}^*\\|_F^2$",
                     color="tab:red",  linestyle="--", linewidth=2.0, alpha=0.7)
        ax4.axhline(1e-5, color="k", linestyle=":", linewidth=1, label="tol=1e-5")
        ax4.set_xlabel("Iteration", fontsize=12)
        ax4.set_ylabel("RSE", fontsize=12)
        ax4.set_title(f"TGDBEK X-RSE and Z-RSE  (n={n_plot})", fontsize=11)
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    save_fig(fig4, "ex1-z-rse")

    print("  Example 4.1 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.2 — Sparse tensor systems from SuiteSparse
# ══════════════════════════════════════════════════════════════════════════════

def example_sparse():
    print("\n" + "█"*65)
    print("  EXAMPLE 4.2  Sparse tensor systems (SuiteSparse)")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import (t_product as tp, t_pinv_apply as tpa,
                                              t_frobenius_norm as tfn)

    # (name, N3=p=K, noise, max_iter, eta, rcond_tgdbek)
    # N2 is inferred as n_matrix // N3 (split-cols with Fortran reshape, matching notebook).
    # Notebook: make_tensor_system_from_A with seed=1, rcond=1e-3, K=p, tol=1e-6.
    configs = [
        ("nos5",        12, 1e-2,  300, 0.5, 1e-1),
        ("ash85",        5, 1e-3,  300, 0.5, 1e-3),
        ("Cities",       2, 1e-3, 6000, 0.5, 1e-2),
        ("WorldCities", 10, 1e-1, 6000, 0.7, 1e-2),
    ]

    DELTA    = 0.7
    TAU      = 10
    TOL      = 1e-6

    all_rows = []

    for (name, N3, noise, T, eta, rcond_tgdbek) in configs:
        # Infer N2 from the matrix's column count
        path  = os.path.join(SS_CACHE, name, f"{name}.mtx")
        M_sp  = mmread(path)
        N2    = M_sp.shape[1] // N3

        print(f"\n  Matrix: {name}  N2={N2}, N3={N3}, noise={noise}, T={T}")
        A = sparse_mtx_to_tensor(name, N2, N3)
        m, n, p = A.shape
        K = N3  # K == p, matching the notebook's make_tensor_system_from_A
        print(f"    Tensor shape: {tuple(A.shape)}, K={K}")

        # Build system matching notebook: torch.manual_seed(1), rcond=1e-3
        torch.manual_seed(1)
        Xs_t    = torch.randn(n, K, p, device=device, dtype=dtype)
        B_clean = tp(A, Xs_t)
        E       = torch.randn_like(B_clean)
        E       = E / (tfn(E) + 1e-12)
        B_t     = B_clean + noise * tfn(B_clean) * E
        Xls_t   = tpa(A, B_t, rcond=1e-3)

        row_parts = make_partitions(m, tau=TAU, sequential=True)
        col_parts = make_partitions(n, tau=TAU, sequential=True)

        hists = {}  # save RSE histories for convergence plots

        for method, fn, kw in [
            ("TREK",   trek_algorithm,   dict(tol=TOL, seed=SEED)),
            ("TREBK",  trebk_algorithm,  dict(row_partitions=row_parts,
                                              col_partitions=col_parts,
                                              tol=TOL, seed=SEED)),
            ("TREGBK", tregbk_algorithm, dict(delta=DELTA,
                                              row_partitions=row_parts,
                                              tol=TOL, seed=SEED)),
        ]:
            (_, k, h, _), t = fn(A, B_t, T, Xls_t, **kw)
            rse = float(h[-1])
            hists[method] = h
            print(f"    {method:<8}  IT={k:5}  CPU={t:.3f}s  RSE={rse:.3e}")
            all_rows.append((name, method, k, t, rse))

        # TGDBEK with Z-RSE tracking
        (_, k, h_tg, h_z_tg), t = tgdbek_with_z_rse(A, B_t, T, Xls_t,
                                                       eta=eta, tol=TOL,
                                                       rcond=rcond_tgdbek)
        rse = float(h_tg[-1])
        hists["TGDBEK"] = h_tg
        hists["TGDBEK_Z"] = h_z_tg
        print(f"    TGDBEK   IT={k:5}  CPU={t:.3f}s  RSE={rse:.3e}")
        all_rows.append((name, "TGDBEK", k, t, rse))

        # Convergence plot for this matrix
        fig_sp, (ax_x, ax_z) = plt.subplots(1, 2, figsize=(12, 5))
        for method in METHODS:
            h = hists.get(method)
            if h is None:
                continue
            st = METHOD_STYLE[method]
            # clip NaN/Inf for plotting
            h_plot = np.where(np.isfinite(h), h, np.nan)
            ax_x.semilogy(h_plot, label=method,
                          color=st["color"], linestyle=st["linestyle"],
                          linewidth=1.5,
                          markevery=max(1, len(h_plot)//15), marker=st["marker"],
                          markersize=4)
        ax_x.axhline(TOL, color="k", linestyle=":", linewidth=1, label=f"tol={TOL:.0e}")
        ax_x.set_xlabel("Iteration", fontsize=12)
        ax_x.set_ylabel("X-RSE", fontsize=12)
        ax_x.set_title(f"X-iterate RSE — {name}", fontsize=11)
        ax_x.legend(fontsize=8)
        ax_x.grid(True, alpha=0.3)

        h_z = hists["TGDBEK_Z"]
        ax_z.semilogy(h_z, color=METHOD_STYLE["TGDBEK"]["color"],
                      linestyle="--", linewidth=2.0, label="TGDBEK Z-RSE")
        ax_z.axhline(TOL, color="k", linestyle=":", linewidth=1, label=f"tol={TOL:.0e}")
        ax_z.set_xlabel("Iteration", fontsize=12)
        ax_z.set_ylabel("Z-RSE", fontsize=12)
        ax_z.set_title(f"Z-iterate RSE (TGDBEK) — {name}", fontsize=11)
        ax_z.legend(fontsize=9)
        ax_z.grid(True, alpha=0.3)

        plt.tight_layout()
        stem = f"ex2-{name.lower()}-convergence"
        save_fig(fig_sp, stem)

    # Print full table
    print(f"\n{'='*68}")
    print("  TABLE 2  Sparse tensor systems")
    print(f"  {'Matrix':<15} {'Method':<10} {'IT':>7} {'CPU (s)':>9} {'RSE':>13}")
    print(f"  {'-'*57}")
    cur_mat = None
    for (mat, meth, it, cpu, rse) in all_rows:
        if mat != cur_mat:
            if cur_mat is not None:
                print(f"  {'-'*57}")
            cur_mat = mat
        rse_str = f"{rse:.3e}" if rse == rse else "NaN"
        bold = " *" if meth == "TGDBEK" else "  "
        print(f"{bold} {mat:<15} {meth:<10} {it:>7} {cpu:>9.3f} {rse_str:>13}")
    print(f"{'='*68}\n")

    print("  Example 4.2 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.3 — Color image deblurring (flower.jpg, noise=1e-2, T=1000)
# ══════════════════════════════════════════════════════════════════════════════

def example_color_image():
    if not _HAVE_IMAGE:
        print("  Skipping Example 4.3 (image libs not available)")
        return

    print("\n" + "█"*65)
    print("  EXAMPLE 4.3  Color image deblurring (flower.jpg)")
    print("  200×200×3, σ=4, band=32, noise=1e-2, T=1000, η=0.5")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    IMG_PATH = os.path.join(IMGS_DIR, "flower.jpg")
    N, P     = 200, 3
    SIGMA, BAND = 4.0, 32
    NOISE    = 1e-2
    T, ETA   = 1000, 0.5
    DELTA    = 0.7
    TAU      = 10
    RCOND    = 1e-2

    X_star = load_rgb_tensor(IMG_PATH, N=N)
    A      = make_blur_tensor(N, P, sigma=SIGMA, band=BAND)
    B_clean = tp(A, X_star)
    B       = B_clean + make_noise(B_clean, NOISE, SEED)
    X_ls    = tpa(A, B, rcond=RCOND)

    print(f"  A shape: {tuple(A.shape)}, X*: {tuple(X_star.shape)}")

    results, orig_np, blur_np = run_image_experiment(
        A, B, X_star, X_ls, T, ETA, DELTA, TAU, RCOND, "ex3")

    print_image_table("TABLE 3  Color image deblurring (flower, 200×200×3)", results)
    save_image_grid(results, orig_np, blur_np, "ex3", is_color=True)

    # Paper-compatible individual filenames
    for method, paper_stem in [("TREK",   "ex3-trek"),
                                ("TREBK",  "ex3-trebk"),
                                ("TREGBK", "ex3-tregbk"),
                                ("TGDBEK", "ex3-tgdbek")]:
        img = np.clip(results[method]["X"], 0, 1)
        fig5, ax5 = plt.subplots(figsize=(3, 3))
        ax5.imshow(img); ax5.axis("off")
        plt.tight_layout()
        save_fig(fig5, paper_stem)

    # Original reshaped
    fig6, ax6 = plt.subplots(figsize=(3, 3))
    ax6.imshow(orig_np); ax6.axis("off")
    plt.tight_layout()
    save_fig(fig6, "ex3-origin-after-resh")

    # Blurred
    fig7, ax7 = plt.subplots(figsize=(3, 3))
    ax7.imshow(np.clip(blur_np, 0, 1)); ax7.axis("off")
    plt.tight_layout()
    save_fig(fig7, "ex3-blur")

    # Convergence plot
    fig8, ax8 = plt.subplots(figsize=(7, 5))
    for method in METHODS:
        h  = results[method]["hist"]
        st = METHOD_STYLE[method]
        ax8.semilogy(h, label=method,
                     color=st["color"], linestyle=st["linestyle"],
                     linewidth=1.5, markevery=max(1, len(h)//20),
                     marker=st["marker"], markersize=4)
    ax8.axhline(1e-5, color="k", linestyle=":", linewidth=1, label="tol")
    ax8.set_xlabel("Iteration", fontsize=12)
    ax8.set_ylabel("RSE", fontsize=12)
    ax8.set_title("RSE vs iteration — color image deblurring", fontsize=11)
    ax8.legend(fontsize=9)
    ax8.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig8, "ex3-plot")

    print("  Example 4.3 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.4 — High-iteration image deblurring (original.jpg, noise=1e-1, T=3000)
# ══════════════════════════════════════════════════════════════════════════════

def example_high_iter_image():
    if not _HAVE_IMAGE:
        print("  Skipping Example 4.4 (image libs not available)")
        return

    print("\n" + "█"*65)
    print("  EXAMPLE 4.4  High-iteration image deblurring (original.jpg)")
    print("  200×200×3, σ=4, band=32, noise=1e-1, T=3000, η=0.5")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    IMG_PATH = os.path.join(IMGS_DIR, "original.jpg")
    N, P     = 200, 3
    SIGMA, BAND = 4.0, 32
    NOISE    = 1e-1
    T, ETA   = 3000, 0.5
    DELTA    = 0.7
    TAU      = 10
    RCOND    = 1e-2

    X_star  = load_rgb_tensor(IMG_PATH, N=N)
    A       = make_blur_tensor(N, P, sigma=SIGMA, band=BAND)
    B_clean = tp(A, X_star)
    B       = B_clean + make_noise(B_clean, NOISE, SEED)
    X_ls    = tpa(A, B, rcond=RCOND)

    print(f"  A shape: {tuple(A.shape)}, X*: {tuple(X_star.shape)}")

    results, orig_np, blur_np = run_image_experiment(
        A, B, X_star, X_ls, T, ETA, DELTA, TAU, RCOND, "ex4")

    print_image_table("TABLE 4  High-iteration image deblurring (200×200×3, noise=1e-1)", results)
    save_image_grid(results, orig_np, blur_np, "ex4", is_color=True)

    print("  Example 4.4 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.5 — Gray (MRI-like) image deblurring, Shepp-Logan 128×128×27
# ══════════════════════════════════════════════════════════════════════════════

def example_gray_image():
    if not _HAVE_IMAGE:
        print("  Skipping Example 4.5 (image libs not available)")
        return

    print("\n" + "█"*65)
    print("  EXAMPLE 4.5  Gray MRI-like image deblurring (Shepp-Logan)")
    print("  128×128×27, σ=4, band=64, noise=1e-3, T=1000, η=0.5")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    N, P     = 128, 27
    SIGMA, BAND = 4.0, 64
    NOISE    = 1e-3
    T, ETA   = 1000, 0.5
    DELTA    = 0.7
    TAU      = 10
    RCOND    = 1e-2
    CENTRAL  = P // 2   # slice index for display

    X_star  = make_shepp_logan_tensor(N=N, p=P)
    A       = make_blur_tensor(N, P, sigma=SIGMA, band=BAND)
    B_clean = tp(A, X_star)
    B       = B_clean + make_noise(B_clean, NOISE, SEED)
    X_ls    = tpa(A, B, rcond=RCOND)

    print(f"  A shape: {tuple(A.shape)}, X*: {tuple(X_star.shape)}")

    results, orig_np, blur_np = run_image_experiment(
        A, B, X_star, X_ls, T, ETA, DELTA, TAU, RCOND, "gray")

    print_image_table("TABLE 5  Gray MRI image deblurring (128×128×27, noise=1e-3)", results)
    save_image_grid(results, orig_np, blur_np, "gray",
                    is_color=False, central_slice=CENTRAL)

    # Paper-compatible individual filenames
    orig_slice = np.clip(orig_np[..., CENTRAL], 0, 1)
    blur_slice = np.clip(blur_np[..., CENTRAL], 0, 1)

    for arr, stem in [(orig_slice, "gray-original"), (blur_slice, "gray-blur")]:
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(arr, cmap="gray"); ax.axis("off")
        plt.tight_layout()
        save_fig(fig, stem)

    for method in METHODS:
        arr = np.clip(results[method]["X"][..., CENTRAL], 0, 1)
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow(arr, cmap="gray"); ax.axis("off")
        plt.tight_layout()
        save_fig(fig, f"gray-{method.lower()}")

    print("  Example 4.5 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE 4.6 — Effect of greedy threshold η  (TGDBEK only)
# ══════════════════════════════════════════════════════════════════════════════

def example_eta():
    print("\n" + "█"*65)
    print("  EXAMPLE 4.6  Effect of η on TGDBEK")
    print("  A ∈ R^{500×20×10}, noise=1e-2, T=2000, tol=1e-6, 20 trials")
    print("█"*65)

    from tensor_toolbox.tensorLinalg import t_product as tp, t_pinv_apply as tpa

    M, N, P, K = 500, 20, 10, 10
    NOISE, T   = 1e-2, 2000
    N_TRIALS   = 20
    ETA_VALS   = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    rng = np.random.default_rng(SEED)

    eta_it_mean  = []
    eta_cpu_mean = []

    for eta in ETA_VALS:
        it_list, cpu_list = [], []
        for trial in range(N_TRIALS):
            A_np  = rng.standard_normal((M, N, P)).astype(np.float32)
            Xs_np = rng.standard_normal((N, K, P)).astype(np.float32)
            A_t   = torch.from_numpy(A_np).to(device=device, dtype=dtype)
            Xs_t  = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
            B_clean = tp(A_t, Xs_t)
            g = torch.Generator(device=device); g.manual_seed(SEED + trial)
            zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
            eps  = NOISE * torch.linalg.norm(B_clean) / (
                       torch.linalg.norm(zeta) + 1e-12) * zeta
            B_t  = B_clean + eps
            Xls_t = tpa(A_t, B_t, rcond=1e-12)

            (_, k, _, _), t = tgdbek_algorithm_faithful(
                A_t, B_t, T, Xls_t, eta=eta, tol=1e-6, rcond=1e-12)
            it_list.append(k); cpu_list.append(t)

        eta_it_mean.append(np.mean(it_list))
        eta_cpu_mean.append(np.mean(cpu_list))
        print(f"  η={eta:.1f}  IT={eta_it_mean[-1]:.0f}  CPU={eta_cpu_mean[-1]:.3f}s")

    print(f"\n{'='*45}")
    print("  TABLE 6  Effect of greedy threshold η")
    print(f"  {'η':>5}  {'IT':>8}  {'CPU (s)':>10}")
    print(f"  {'-'*28}")
    for eta, it, cpu in zip(ETA_VALS, eta_it_mean, eta_cpu_mean):
        print(f"  {eta:>5.1f}  {it:>8.0f}  {cpu:>10.3f}")
    print(f"{'='*45}\n")

    # Figures
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, y, ylabel, stem in zip(
            axes,
            [eta_it_mean, eta_cpu_mean],
            ["Iterations (IT)", "CPU time (s)"],
            ["IT vs η", "CPU vs η"]):
        ax.plot(ETA_VALS, y, "o-", color="tab:red", linewidth=1.8, markersize=6)
        ax.set_xlabel("η", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(stem, fontsize=11)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "eta-convergence")

    # Separate figures for paper
    for y, ylabel, stem in [(eta_it_mean,  "Iterations (IT)", "eta-IT"),
                             (eta_cpu_mean, "CPU time (s)",    "eta-cpu")]:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        ax2.plot(ETA_VALS, y, "o-", color="tab:red", linewidth=1.8, markersize=6)
        ax2.set_xlabel("η", fontsize=12)
        ax2.set_ylabel(ylabel, fontsize=12)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        save_fig(fig2, stem)

    print("  Example 4.6 complete.\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Replication script for TGDBEK experiments")
    parser.add_argument("--example", type=int, default=0,
                        help="Run only example N (1-6). 0 = run all.")
    parser.add_argument("--skip-images", action="store_true",
                        help="Skip image deblurring examples (4.3, 4.4, 4.5)")
    args = parser.parse_args()

    dispatch = {
        1: example_dense,
        2: example_sparse,
        3: example_color_image,
        4: example_high_iter_image,
        5: example_gray_image,
        6: example_eta,
    }

    if args.example:
        if args.example not in dispatch:
            print(f"Unknown example {args.example}. Choose 1-6.")
            sys.exit(1)
        dispatch[args.example]()
    else:
        for num, fn in dispatch.items():
            if args.skip_images and num in (3, 4, 5):
                print(f"  Skipping Example 4.{num} (--skip-images)")
                continue
            fn()

    print(f"\nAll results saved to:  {OUTDIR}")
    print(f"Paper figures also at: {os.path.abspath(PAPER_FIGS)}\n")


if __name__ == "__main__":
    main()
