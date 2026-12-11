#!/usr/bin/env python3
"""
revision_baselines.py
=====================
Experiments requested in the first round of reviews (Numerical Algorithms):

  (TREK = trk_algorithms.trek_algorithm, which since the revision uses the
   exact projections of eqs. (4)-(5); TGDBEK = tgdbek_algorithm_faithful,
   with A^T formed once and the X-step right-hand side taken from R.)

  * TREABK (pseudoinverse-free, An et al.) added to the comparison   (Reviewer 2)
  * t-CGLS and a direct Fourier-domain least-squares solve as baselines (Reviewer 3)

All methods are re-run in the same session, on the same data as
v1_experiments.py, so that CPU times are comparable.

Usage (from this directory, with the project venv):
  python revision_baselines.py --example dense      # Example 4.1
  python revision_baselines.py --example rcond      # diagnostic: effect of rcond

Results: ./results/*.json
"""

import argparse, json, os, time

import numpy as np
import torch

import v1_experiments as rae          # sets sys.path, device, dtype, SEED
from v1_experiments import (device, dtype, SEED, make_partitions,
                                 trek_algorithm, trebk_algorithm,
                                 tregbk_algorithm, tgdbek_algorithm_faithful,
                                 rel_se)
from trk_algorithms.methods import treabk_algorithm
import tgdbek.methods as tgm
from tensor_toolbox.tensorLinalg import (t_product as tp, t_transpose as tt,
                                         t_pinv_apply as _tpa)


def tpa(A, B, rcond):
    """t_pinv_apply; rcond=None -> max(rows, cols) * eps (torch.linalg.pinv default)."""
    if rcond is None:
        rcond = max(A.shape[0], A.shape[1]) * torch.finfo(A.dtype).eps
    return _tpa(A, B, rcond=rcond)

OUT = rae.OUTDIR                      # experiments/revision/results
FLOWER = os.path.join(rae.IMGS_DIR, "flower.jpg")   # not in the repository; see README.md
os.makedirs(OUT, exist_ok=True)

# --rcond auto: every pseudoinverse (reference X_*, direct solve, TREK, TREBK,
# TREGBK, TGDBEK) uses rcond=None, i.e. torch.linalg.pinv's default cutoff
# max(rows, cols) * eps(float32) in each Fourier slice. Results get "-auto".
AUTO = False


def _rc(fixed):
    return None if AUTO else fixed


def _out(fname):
    return os.path.join(OUT, fname.replace(".json", "-auto.json") if AUTO else fname)


def _rcname(r):
    return "auto" if r is None else f"{r:g}"


def _sync():
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


# ─────────────────────────────────────────────────────────────────────────────
# t-CGLS: CGLS for min ||A*X - B||_F under the t-product, Frobenius inner
# product.  Started from X0 = O, the iterates stay in R(A^T), so they converge
# to the minimum-norm least-squares solution A^dagger * B.
# Cost per iteration: one t-product with A and one with A^T.
# ─────────────────────────────────────────────────────────────────────────────
def _fro(X):
    """Frobenius norm computed with scaling, so that ||X||^2 cannot overflow
    in float32 (needed for nos5, whose entries reach 4e5: ||A*P||^2 ~ 1e37)."""
    m = X.abs().max()
    return m * torch.linalg.vector_norm(X / m) if m > 0 else m


def t_cgls(A, B, T, x_ls, tol=1e-5, return_X=False):
    n, K, p = A.shape[1], B.shape[1], A.shape[2]
    At = tt(A)
    X = torch.zeros((n, K, p), device=A.device, dtype=A.dtype)
    hist = []
    _sync()
    t0 = time.time()
    with torch.no_grad():
        R = B.clone()                      # B - A*X with X = 0
        S = tp(At, R)                      # A^T * R
        P = S.clone()
        nS = _fro(S)                       # gamma = nS^2, kept as a norm
        k = 0
        for k in range(T):
            Q = tp(A, P)
            alpha = (nS / _fro(Q)) ** 2         # = gamma / ||Q||^2
            X = X + alpha * P
            R = R - alpha * Q
            S = tp(At, R)
            nS_new = _fro(S)
            P = S + (nS_new / nS) ** 2 * P      # beta = gamma_new / gamma
            nS = nS_new
            rse = float(rel_se(X, x_ls))
            hist.append(rse)
            if rse < tol:
                break
    _sync()
    t = time.time() - t0
    if return_X:
        return k + 1, t, np.array(hist), X
    return k + 1, t, np.array(hist)


def direct_solve_time(A, B, rcond):
    """Time of the Fourier-domain least-squares solve used to compute X_*."""
    _sync()
    t0 = time.time()
    X = tpa(A, B, rcond=rcond)
    _sync()
    return time.time() - t0, X


def treabk_run(A, B, T, x_ls, row_parts, col_parts, alpha, tol, seed):
    (_, k, h, _), t = treabk_algorithm(A, B, T, x_ls,
                                        row_partitions=row_parts,
                                        col_partitions=col_parts,
                                        alpha=alpha, tol=tol, seed=seed)
    return k, t, np.asarray(h)


def tune_treabk_alpha(A, B, T, x_ls, row_parts, col_parts, tol, seed,
                      grid=(0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0)):
    """Pick the relaxation alpha of TREABK by a grid search on one problem:
    the alpha with the smallest IT among the runs that reach tol (ties: CPU);
    if none reaches tol, the alpha with the smallest finite final RSE; if every
    run diverges, alpha = 1.
    Returns (best_alpha, table) where table lists (alpha, it, cpu, final_rse)."""
    table = []
    for a in grid:
        k, t, h = treabk_run(A, B, T, x_ls, row_parts, col_parts, a, tol, seed)
        final = float(h[-1]) if len(h) else float("nan")
        table.append((a, int(k), float(t), final))
    ok = [r for r in table if np.isfinite(r[3]) and r[3] < tol]
    if ok:
        return min(ok, key=lambda r: (r[1], r[2]))[0], table
    finite = [r for r in table if np.isfinite(r[3])]
    if finite:
        return min(finite, key=lambda r: r[3])[0], table
    return 1.0, table


# ─────────────────────────────────────────────────────────────────────────────
# Example 4.1 — dense systems, same data as v1_experiments.example_dense
# ─────────────────────────────────────────────────────────────────────────────
def example_dense():
    N_vals = [20, 30, 40, 50, 60, 80]
    M, P, K = 500, 10, 10
    T, ETA, DELTA, TAU, NOISE, N_TRIALS, TOL = 800, 0.6, 0.7, 10, 1e-3, 5, 1e-5
    methods = ["TREK", "TREBK", "TREGBK", "TREABK", "TGDBEK", "t-CGLS", "Direct"]

    rng = np.random.default_rng(SEED)          # identical stream to example_dense
    out = dict(setup=dict(N_vals=N_vals, M=M, P=P, K=K, T=T, eta=ETA,
                          delta=DELTA, tau=TAU, noise=NOISE, trials=N_TRIALS,
                          tol=TOL, device=str(device), dtype=str(dtype)),
               per_n={})

    for n in N_vals:
        print(f"\n=== n = {n} ===", flush=True)
        data = []
        for trial in range(N_TRIALS):
            A_np = rng.standard_normal((M, n, P)).astype(np.float32)
            Xs_np = rng.standard_normal((n, K, P)).astype(np.float32)
            A_t = torch.from_numpy(A_np).to(device=device, dtype=dtype)
            Xs_t = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
            B_clean = tp(A_t, Xs_t)
            g = torch.Generator(device=device); g.manual_seed(SEED + trial)
            zeta = torch.randn(B_clean.shape, device=device, dtype=dtype, generator=g)
            eps = NOISE * torch.linalg.norm(B_clean) / (torch.linalg.norm(zeta) + 1e-12) * zeta
            B_t = B_clean + eps
            Xls_t = tpa(A_t, B_t, rcond=_rc(1e-12))
            data.append((A_t, B_t, Xls_t))

        row_parts = make_partitions(M, tau=TAU, sequential=True)
        col_parts = make_partitions(n, tau=TAU, sequential=True)

        # TREABK relaxation: tuned on trial 0
        A0, B0, X0 = data[0]
        alpha, grid_tab = tune_treabk_alpha(A0, B0, T, X0, row_parts, col_parts,
                                            TOL, SEED)
        print(f"  TREABK alpha grid: " +
              ", ".join(f"{a:g}:{k}it/{t:.2f}s/{r:.1e}" for a, k, t, r in grid_tab),
              flush=True)
        print(f"  -> alpha = {alpha:g}", flush=True)

        acc = {m: dict(it=[], cpu=[], rse=[]) for m in methods}
        for i, (A_t, B_t, Xls_t) in enumerate(data):
            def rec(m, k, t, h):
                acc[m]["it"].append(int(k)); acc[m]["cpu"].append(float(t))
                acc[m]["rse"].append(float(h[-1]) if len(h) else float("nan"))

            (_, k, h, _), t = trek_algorithm(A_t, B_t, T, Xls_t, tol=TOL, seed=SEED + i,
                                             rcond=_rc(1e-6))
            rec("TREK", k, t, h)
            (_, k, h, _), t = trebk_algorithm(A_t, B_t, T, Xls_t, row_partitions=row_parts,
                                              col_partitions=col_parts, tol=TOL, seed=SEED + i,
                                              rcond=_rc(1e-12))
            rec("TREBK", k, t, h)
            (_, k, h, _), t = tregbk_algorithm(A_t, B_t, T, Xls_t, delta=DELTA,
                                               row_partitions=row_parts, tol=TOL, seed=SEED + i,
                                               rcond=_rc(1e-12))
            rec("TREGBK", k, t, h)
            k, t, h = treabk_run(A_t, B_t, T, Xls_t, row_parts, col_parts, alpha, TOL, SEED + i)
            rec("TREABK", k, t, h)
            (_, k, h, _), t = tgdbek_algorithm_faithful(A_t, B_t, T, Xls_t, eta=ETA,
                                                         tol=TOL, rcond=_rc(1e-12))
            rec("TGDBEK", k, t, h)
            k, t, h = t_cgls(A_t, B_t, T, Xls_t, tol=TOL)
            rec("t-CGLS", k, t, h)
            t, _ = direct_solve_time(A_t, B_t, rcond=_rc(1e-12))
            rec("Direct", 1, t, np.array([0.0]))

        res = {}
        for m in methods:
            res[m] = dict(it=float(np.mean(acc[m]["it"])), cpu=float(np.mean(acc[m]["cpu"])),
                          converged=int(sum(r < TOL for r in acc[m]["rse"])),
                          raw=acc[m])
            print(f"  {m:<9} IT={res[m]['it']:7.1f}  CPU={res[m]['cpu']:.3f}s  "
                  f"converged {res[m]['converged']}/{N_TRIALS}", flush=True)
        out["per_n"][str(n)] = dict(treabk_alpha=alpha, treabk_grid=grid_tab, results=res)

        with open(_out("ex1-dense.json"), "w") as f:
            json.dump(out, f, indent=1)

    print(f"\nSaved {_out('ex1-dense.json')}")


# ─────────────────────────────────────────────────────────────────────────────
# Single-problem comparison (Examples 4.2–4.4): every method on one system,
# in one session.  TGDBEK is run twice: with the truncation used for the
# published tables (rcond_tg) and with rcond = 1e-12 like the competitors.
# ─────────────────────────────────────────────────────────────────────────────
def _np(X):
    return X.detach().cpu().numpy() if torch.is_tensor(X) else np.asarray(X)


def _psnr(X, X_true):
    if X_true is None:
        return float("nan")
    a, b = np.clip(_np(X), 0, 1), _np(X_true)
    mse = float(np.mean((a - b) ** 2))
    return float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf")


def run_single_problem(A, B, X_ls, T, tol, eta, delta, tau, rcond_tg,
                       X_true=None, seed=SEED):
    m, n, _ = A.shape
    row_parts = make_partitions(m, tau=tau, sequential=True)
    col_parts = make_partitions(n, tau=tau, sequential=True)
    res = {}

    def rec(name, X, k, t, h, **extra):
        h = np.asarray(h, dtype=float)
        final = float(h[-1]) if len(h) else float("nan")
        res[name] = dict(it=int(k), cpu=float(t), rse=final,
                         reached_tol=bool(np.isfinite(final) and final < tol),
                         psnr=_psnr(X, X_true), **extra)
        print(f"    {name:<16} IT={int(k):6d}  CPU={t:8.3f}s  RSE={final:.3e}"
              f"{'' if res[name]['reached_tol'] else '  (limit)'}", flush=True)

    (X, k, h, _), t = trek_algorithm(A, B, T, X_ls, tol=tol, seed=seed, rcond=_rc(1e-6))
    rec("TREK", X, k, t, h)
    (X, k, h, _), t = trebk_algorithm(A, B, T, X_ls, row_partitions=row_parts,
                                      col_partitions=col_parts, tol=tol, seed=seed,
                                      rcond=_rc(1e-12))
    rec("TREBK", X, k, t, h)
    (X, k, h, _), t = tregbk_algorithm(A, B, T, X_ls, delta=delta,
                                       row_partitions=row_parts, tol=tol, seed=seed,
                                       rcond=_rc(1e-12))
    rec("TREGBK", X, k, t, h)

    alpha, grid_tab = tune_treabk_alpha(A, B, T, X_ls, row_parts, col_parts, tol, seed)
    print("    TREABK alpha grid: " +
          ", ".join(f"{a:g}:{k}it/{t:.2f}s/{r:.1e}" for a, k, t, r in grid_tab), flush=True)
    (X, k, h, _), t = treabk_algorithm(A, B, T, X_ls, row_partitions=row_parts,
                                        col_partitions=col_parts, alpha=alpha,
                                        tol=tol, seed=seed)
    rec("TREABK", X, k, t, h, alpha=alpha, alpha_grid=grid_tab)

    tgm.PINV_FALLBACKS = 0
    (X, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=eta, tol=tol,
                                                 rcond=rcond_tg)
    rec(f"TGDBEK(rcond={_rcname(rcond_tg)})", X, k, t, h, pinv_fallbacks=tgm.PINV_FALLBACKS)
    if rcond_tg is not None and rcond_tg != 1e-12:
        tgm.PINV_FALLBACKS = 0
        (X, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=eta, tol=tol,
                                                     rcond=1e-12)
        rec("TGDBEK(rcond=1e-12)", X, k, t, h, pinv_fallbacks=tgm.PINV_FALLBACKS)

    k, t, h, X = t_cgls(A, B, T, X_ls, tol=tol, return_X=True)
    rec("t-CGLS", X, k, t, h)
    t, X = direct_solve_time(A, B, rcond=_rc(1e-12))
    rec("Direct", X, 1, t, [float(rel_se(X, X_ls))])
    return res


def example_sparse():
    from scipy.io import mmread
    from tensor_toolbox.tensorLinalg import t_frobenius_norm as tfn
    # Configuration of Table 2 of the paper (R1):
    # (name, N3 = K, noise, max_iter, eta, rcond used by TGDBEK in the notebook)
    configs = [
        ("nos5",        12, 1e-2,  300, 0.5, 1e-1),
        ("ash85",        5, 1e-3,  300, 0.5, 1e-3),
        ("Cities",       2, 1e-3, 6000, 0.5, 1e-2),
        ("WorldCities",  5, 1e-1, 6000, 0.7, 1e-2),
        ("gre_216a",     9, 1e-3, 6000, 0.7, 1e-2),
    ]
    TOL, DELTA, TAU = 1e-6, 0.7, 10
    out = dict(setup=dict(tol=TOL, delta=DELTA, tau=TAU, configs=configs,
                          device=str(device), dtype=str(dtype)), problems={})
    for (name, N3, noise, T, eta, rc) in configs:
        N2 = mmread(os.path.join(rae.SS_CACHE, name, f"{name}.mtx")).shape[1] // N3
        A = rae.sparse_mtx_to_tensor(name, N2, N3)
        torch.manual_seed(1)
        Xs = torch.randn(A.shape[1], N3, A.shape[2], device=device, dtype=dtype)
        Bc = tp(A, Xs); E = torch.randn_like(Bc); E = E / (tfn(E) + 1e-12)
        B = Bc + noise * tfn(Bc) * E
        X_ls = tpa(A, B, rcond=_rc(1e-3))
        print(f"\n=== {name} {tuple(A.shape)}  noise={noise:g}  T={T}  eta={eta} ===",
              flush=True)
        out["problems"][name] = dict(shape=list(A.shape), noise=noise, T=T, eta=eta,
                                     results=run_single_problem(A, B, X_ls, T, TOL, eta,
                                                                DELTA, TAU, _rc(rc)))
        with open(_out("ex2-sparse.json"), "w") as f:
            json.dump(out, f, indent=1)


def example_images():
    if not rae._HAVE_IMAGE:
        raise SystemExit("image libraries not available")
    TOL, ETA, DELTA, TAU, T, RCOND = 1e-5, 0.5, 0.7, 10, 1000, 1e-2
    out = dict(setup=dict(tol=TOL, eta=ETA, delta=DELTA, tau=TAU, T=T,
                          rcond_ref=RCOND, device=str(device), dtype=str(dtype)),
               problems={})
    probs = []
    X = rae.load_rgb_tensor(FLOWER, N=200)
    A = rae.make_blur_tensor(200, 3, sigma=4.0, band=32)
    probs.append(("color", A, X, 1e-2))
    X = rae.make_shepp_logan_tensor(N=128, p=27)
    A = rae.make_blur_tensor(128, 27, sigma=4.0, band=64)
    probs.append(("gray", A, X, 1e-3))
    for name, A, X_true, noise in probs:
        Bc = tp(A, X_true)
        B = Bc + rae.make_noise(Bc, noise, SEED)
        X_ls = tpa(A, B, rcond=_rc(RCOND))
        print(f"\n=== {name} {tuple(A.shape)}  noise={noise:g} ===", flush=True)
        out["problems"][name] = dict(shape=list(A.shape), noise=noise,
                                     psnr_reference=_psnr(X_ls, X_true),
                                     results=run_single_problem(A, B, X_ls, T, TOL, ETA,
                                                                DELTA, TAU, _rc(RCOND),
                                                                X_true=X_true))
        with open(_out("ex3-ex4-images.json"), "w") as f:
            json.dump(out, f, indent=1)


# ─────────────────────────────────────────────────────────────────────────────
# Effect of eta (Reviewer 2, comment 2.5): TGDBEK for eta = 0.1, ..., 1.0 on
# the sparse problems, the two images and the dense problem of Example 4.5.
# Every eta is run on the same data. The block sizes |U_k|, |J_k| are recorded
# by wrapping tgdbek.methods._pinv_apply (it is called with A_U, then A_J).
# ─────────────────────────────────────────────────────────────────────────────
ETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _tgdbek_sized(A, B, T, X_ls, eta, tol):
    sizes = []
    orig = tgm._pinv_apply
    def wrapped(A_blk, Y, rcond):
        # calls alternate: A_U (m, |U|, p), then A_J (|J|, n, p)
        sizes.append(A_blk.shape[1] if len(sizes) % 2 == 0 else A_blk.shape[0])
        return orig(A_blk, Y, rcond)
    tgm._pinv_apply = wrapped
    tgm.PINV_FALLBACKS = 0
    try:
        (_, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=eta, tol=tol,
                                                     rcond=_rc(1e-12))
    finally:
        tgm._pinv_apply = orig
    U, J = sizes[0::2], sizes[1::2]
    final = float(h[-1])
    return dict(it=int(k), cpu=float(t), rse=final,
                reached_tol=bool(np.isfinite(final) and final < tol),
                mean_U=float(np.mean(U)), mean_J=float(np.mean(J)),
                U0=int(U[0]), J0=int(J[0]), pinv_fallbacks=tgm.PINV_FALLBACKS)


def _eta_sweep(label, A, B, X_ls, T, tol, out, key):
    print(f"\n=== {label} {tuple(A.shape)}  T={T}  tol={tol:g} ===", flush=True)
    rows = {}
    for eta in ETAS:
        r = _tgdbek_sized(A, B, T, X_ls, eta, tol)
        rows[str(eta)] = r
        print(f"    eta={eta:.1f}  IT={r['it']:5d}  CPU={r['cpu']:8.3f}s  RSE={r['rse']:.2e}"
              f"{'' if r['reached_tol'] else ' (limit)'}  mean|U|={r['mean_U']:.1f} "
              f"mean|J|={r['mean_J']:.1f}  |U0|={r['U0']} |J0|={r['J0']}", flush=True)
    out["problems"][label] = dict(shape=list(A.shape), T=T, tol=tol, results=rows)
    with open(_out(key), "w") as f:
        json.dump(out, f, indent=1)


def example_eta_sparse():
    from scipy.io import mmread
    from tensor_toolbox.tensorLinalg import t_frobenius_norm as tfn
    configs = [("nos5", 12, 1e-2, 300), ("ash85", 5, 1e-3, 300), ("Cities", 2, 1e-3, 6000),
               ("WorldCities", 5, 1e-1, 6000), ("gre_216a", 9, 1e-3, 6000)]
    out = dict(setup=dict(etas=ETAS, tol=1e-6, configs=configs), problems={})
    for (name, N3, noise, T) in configs:
        N2 = mmread(os.path.join(rae.SS_CACHE, name, f"{name}.mtx")).shape[1] // N3
        A = rae.sparse_mtx_to_tensor(name, N2, N3)
        torch.manual_seed(1)
        Xs = torch.randn(A.shape[1], N3, A.shape[2], device=device, dtype=dtype)
        Bc = tp(A, Xs); E = torch.randn_like(Bc); E = E / (tfn(E) + 1e-12)
        B = Bc + noise * tfn(Bc) * E
        _eta_sweep(name, A, B, tpa(A, B, rcond=_rc(1e-3)), T, 1e-6, out, "ex5-eta-sparse.json")


def example_eta_images():
    out = dict(setup=dict(etas=ETAS, tol=1e-5, T=1000), problems={})
    for name, A, X, noise in [
            ("color", rae.make_blur_tensor(200, 3, sigma=4.0, band=32),
             rae.load_rgb_tensor(FLOWER, N=200), 1e-2),
            ("gray", rae.make_blur_tensor(128, 27, sigma=4.0, band=64),
             rae.make_shepp_logan_tensor(N=128, p=27), 1e-3)]:
        Bc = tp(A, X); B = Bc + rae.make_noise(Bc, noise, SEED)
        _eta_sweep(name, A, B, tpa(A, B, rcond=_rc(1e-2)), 1000, 1e-5, out, "ex5-eta-images.json")


def example_eta_dense():
    """Example 4.5: A in R^{500x20x10}, K = 10, T = 2000, tol = 1e-6, 20 trials,
    noise 1e-2 and 1e-1; the same 20 problems are used for every eta."""
    M, N, P, K, T, TOL, NT = 500, 20, 10, 10, 2000, 1e-6, 20
    out = dict(setup=dict(etas=ETAS, M=M, N=N, P=P, K=K, T=T, tol=TOL, trials=NT), noise={})
    for noise in (1e-2, 1e-1):
        rng = np.random.default_rng(SEED)
        data = []
        for trial in range(NT):
            A = torch.from_numpy(rng.standard_normal((M, N, P)).astype(np.float32)).to(device)
            Xs = torch.from_numpy(rng.standard_normal((N, K, P)).astype(np.float32)).to(device)
            Bc = tp(A, Xs)
            g = torch.Generator(device=device); g.manual_seed(SEED + trial)
            z = torch.randn(Bc.shape, device=device, dtype=dtype, generator=g)
            B = Bc + noise * torch.linalg.norm(Bc) / (torch.linalg.norm(z) + 1e-12) * z
            data.append((A, B, tpa(A, B, rcond=_rc(1e-12))))
        print(f"\n=== dense 500x20x10, noise={noise:g}, {NT} trials ===", flush=True)
        rows = {}
        for eta in ETAS:
            rs = [_tgdbek_sized(A, B, T, X, eta, TOL) for A, B, X in data]
            agg = {k: float(np.mean([r[k] for r in rs]))
                   for k in ("it", "cpu", "mean_U", "mean_J", "U0", "J0")}
            agg["converged"] = int(sum(r["reached_tol"] for r in rs))
            rows[str(eta)] = agg
            print(f"    eta={eta:.1f}  IT={agg['it']:7.1f}  CPU={agg['cpu']:7.3f}s  "
                  f"converged {agg['converged']}/{NT}  mean|U|={agg['mean_U']:.1f} "
                  f"mean|J|={agg['mean_J']:.1f}  |U0|={agg['U0']:.1f} |J0|={agg['J0']:.1f}",
                  flush=True)
        out["noise"][str(noise)] = rows
        with open(_out("ex5-eta-dense.json"), "w") as f:
            json.dump(out, f, indent=1)


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic: how much does the truncation (rcond) used for the reference
# solution and inside TGDBEK change the problem in Examples 4.2–4.4?
# ─────────────────────────────────────────────────────────────────────────────
def rcond_diagnostic():
    from tensor_toolbox.tensorLinalg import t_frobenius_norm as tfn
    rows = []

    def compare(name, A, B, rcond_ref):
        X_tr = tpa(A, B, rcond=rcond_ref)
        X_ex = tpa(A, B, rcond=1e-12)
        d = float(rel_se(X_tr, X_ex))
        # singular values of bcirc(A) via the Fourier slices
        Af = torch.fft.fft(A.cpu().to(torch.float64), dim=2)
        sv = torch.cat([torch.linalg.svdvals(Af[:, :, s]) for s in range(A.shape[2])])
        smax, smin = float(sv.max()), float(sv[sv > 0].min())
        frac = float((sv < rcond_ref * smax).double().mean())
        rows.append(dict(problem=name, rcond_ref=rcond_ref, rse_trunc_vs_exact=d,
                         sigma_max=smax, sigma_min=smin, cond=smax / smin,
                         frac_sv_truncated=frac))
        print(f"  {name:<12} rcond={rcond_ref:g}  cond(bcirc A)={smax/smin:.2e}  "
              f"truncated {100*frac:.1f}% of singular values  "
              f"RSE(X_trunc vs X_exact)={d:.2e}", flush=True)

    # sparse (as in example_sparse)
    from scipy.io import mmread
    for (name, N3, noise) in [("nos5", 12, 1e-2), ("ash85", 5, 1e-3),
                              ("Cities", 2, 1e-3), ("WorldCities", 10, 1e-1)]:
        path = os.path.join(rae.SS_CACHE, name, f"{name}.mtx")
        if not os.path.exists(path):
            print(f"  {name}: matrix not cached, skipped"); continue
        N2 = mmread(path).shape[1] // N3
        A = rae.sparse_mtx_to_tensor(name, N2, N3)
        torch.manual_seed(1)
        Xs = torch.randn(A.shape[1], N3, A.shape[2], device=device, dtype=dtype)
        Bc = tp(A, Xs); E = torch.randn_like(Bc); E = E / (tfn(E) + 1e-12)
        compare(name, A, Bc + noise * tfn(Bc) * E, 1e-3)

    # color image (as in example_color_image)
    if rae._HAVE_IMAGE:
        X = rae.load_rgb_tensor(FLOWER, N=200)
        A = rae.make_blur_tensor(200, 3, sigma=4.0, band=32)
        Bc = tp(A, X)
        compare("color", A, Bc + rae.make_noise(Bc, 1e-2, SEED), 1e-2)
        X = rae.make_shepp_logan_tensor(N=128, p=27)
        A = rae.make_blur_tensor(128, 27, sigma=4.0, band=64)
        Bc = tp(A, X)
        compare("gray", A, Bc + rae.make_noise(Bc, 1e-3, SEED), 1e-2)

    with open(os.path.join(OUT, "rcond-diagnostic.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", choices=["dense", "sparse", "images", "eta-sparse", "eta-images", "eta-dense", "rcond"], required=True)
    ap.add_argument("--rcond", choices=["fixed", "auto"], default="fixed",
                    help="fixed: values of the published runs; auto: rcond=None everywhere")
    args = ap.parse_args()
    AUTO = args.rcond == "auto"
    print(f"device={device}, dtype={dtype}, rcond={args.rcond}", flush=True)
    {"dense": example_dense, "sparse": example_sparse, "images": example_images,
     "eta-sparse": example_eta_sparse, "eta-images": example_eta_images,
     "eta-dense": example_eta_dense,
     "rcond": rcond_diagnostic}[args.example]()
