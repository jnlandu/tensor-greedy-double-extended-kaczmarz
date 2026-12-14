#!/usr/bin/env python3
"""
revision_pf.py — experiments for Algorithm 2 (pseudoinverse-free TGDBEK, Section 3.2 of v2).

Algorithm 2 = tgdbeak.tgdbeak with
    step="adaptive"  ->  t_k^a = ||R_J||^2 / ||A_J^T R_J||^2      (GBEK / FGBK step)
    step="sd"        ->  t_k^s = ||G||^2 / ||A_J G||^2            (steepest descent)
Z-step in both cases: tau_k = ||S||^2 / ||A_U S||^2.

Problems and settings are those of the revised tables (rcond auto everywhere):
  * Example 4.1: dense, n in {20,...,80}, 5 trials, same random stream as
    revision_baselines.example_dense, T=800, tol=1e-5;
  * Example 4.2: the five SuiteSparse problems, tol=1e-6, T as in Table 2;
  * Examples 4.3/4.4: color and gray deblurring, T=1000, tol=1e-5.
Algorithm 2 is run for eta = 0.1, ..., 1.0 with both steps. In the same session,
TGDBEK (eta of the tables) and TREABK (alpha of the tables) are re-run, so that
the CPU times are comparable.

Usage:  python revision_pf.py [--only dense,sparse,images] [--baselines] [--out FILE]
Output: results/ex-pf.json (saved after every problem)
        --baselines also runs t-CGLS and the direct solve in the same session
        (default output then: results/ex-pf-cgls.json)
"""
import argparse, json, os
import numpy as np
import torch

import revision_baselines as rb
rb.AUTO = True
import v1_experiments as rae
from v1_experiments import SEED, device, dtype, make_partitions, tgdbek_algorithm_faithful
from trk_algorithms.methods import treabk_algorithm
from tensor_toolbox.tensorLinalg import t_product as tp
from revision_figures import sparse_problem, load
from tgdbeak import tgdbeak

ETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
STEPS = {"PF-a": "adaptive", "PF-s": "sd"}
OUTF = os.path.join(rb.OUT, "ex-pf.json")
BASELINES = False


def summarize(k, t, h, X=None, X_true=None, tol=None, sizes=None):
    h = np.asarray(h, dtype=float)
    r = dict(it=int(k), cpu=float(t), rse=float(h[-1]),
             reached=bool(np.isfinite(h[-1]) and h[-1] < tol))
    if X_true is not None:
        r["psnr"] = rb._psnr(X, X_true)
    if sizes:
        u, j = np.array(sizes).T
        r["mean_U"] = float(u[1:].mean()) if len(u) > 1 else float(u[0])
        r["mean_J"] = float(j[1:].mean()) if len(j) > 1 else float(j[0])
        r["U0"], r["J0"] = int(u[0]), int(j[0])
    return r


def run_problem(A, B, X_ls, T, tol, eta_tg, alpha, X_true=None, label=""):
    m, n, _ = A.shape
    rp = make_partitions(m, tau=10, sequential=True)
    cp = make_partitions(n, tau=10, sequential=True)
    res = {}
    (X, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=eta_tg, tol=tol, rcond=None)
    res["TGDBEK"] = dict(eta=eta_tg, **summarize(k, t, h, X, X_true, tol))
    (X, k, h, _), t = treabk_algorithm(A, B, T, X_ls, row_partitions=rp, col_partitions=cp,
                                        alpha=alpha, tol=tol, seed=SEED)
    res["TREABK"] = dict(alpha=alpha, **summarize(k, t, h, X, X_true, tol))
    if BASELINES:
        k, t, h, X = rb.t_cgls(A, B, T, X_ls, tol=tol, return_X=True)
        res["t-CGLS"] = summarize(k, t, h, X, X_true, tol)
        t, X = rb.direct_solve_time(A, B, rcond=rb._rc(1e-12))
        res["Direct"] = summarize(1, t, [float(rae.rel_se(X, X_ls))], X, X_true, tol)
    for name, step in STEPS.items():
        for eta in ETAS:
            ((X, k, h, _), t), sizes = tgdbeak(A, B, T, X_ls, eta=eta, tol=tol, step=step,
                                               return_sizes=True)
            res[f"{name} eta={eta}"] = dict(eta=eta, **summarize(k, t, h, X, X_true, tol, sizes))
    if label:
        print(f"  {label}", flush=True)
        for key, r in res.items():
            flag = "" if r["reached"] else ("  (limit)" if np.isfinite(r["rse"]) else "  (diverged)")
            extra = f"  PSNR={r['psnr']:.2f}" if "psnr" in r else ""
            print(f"    {key:<16} IT={r['it']:6d}  CPU={r['cpu']:8.3f}s  RSE={r['rse']:.2e}{extra}{flag}",
                  flush=True)
    return res


def save(out):
    with open(OUTF, "w") as f:
        json.dump(out, f, indent=1)


def dense(out):
    """Same random stream as revision_baselines.example_dense (all n, all trials, in order)."""
    N_vals = [20, 30, 40, 50, 60, 80]
    M, P, K, T, NOISE, N_TRIALS, TOL = 500, 10, 10, 800, 1e-3, 5, 1e-5
    d = load("ex1-dense-auto.json")
    rng = np.random.default_rng(SEED)
    out["dense"] = dict(setup=dict(N_vals=N_vals, M=M, P=P, K=K, T=T, tol=TOL, trials=N_TRIALS,
                                   eta_tgdbek=0.6, etas=ETAS), per_n={})
    for n in N_vals:
        print(f"\n=== dense n = {n} ===", flush=True)
        data = []
        for trial in range(N_TRIALS):
            A_np = rng.standard_normal((M, n, P)).astype(np.float32)
            Xs_np = rng.standard_normal((n, K, P)).astype(np.float32)
            A = torch.from_numpy(A_np).to(device=device, dtype=dtype)
            Xs = torch.from_numpy(Xs_np).to(device=device, dtype=dtype)
            Bc = tp(A, Xs)
            g = torch.Generator(device=device); g.manual_seed(SEED + trial)
            z = torch.randn(Bc.shape, device=device, dtype=dtype, generator=g)
            B = Bc + NOISE * torch.linalg.norm(Bc) / (torch.linalg.norm(z) + 1e-12) * z
            data.append((A, B, rb.tpa(A, B, None)))
        alpha = d["per_n"][str(n)]["treabk_alpha"]
        trials = [run_problem(A, B, X, T, TOL, 0.6, alpha, label=f"trial {i}" if i == 0 else "")
                  for i, (A, B, X) in enumerate(data)]
        agg = {}
        for key in trials[0]:
            agg[key] = dict(it=float(np.mean([r[key]["it"] for r in trials])),
                            cpu=float(np.mean([r[key]["cpu"] for r in trials])),
                            converged=int(sum(r[key]["reached"] for r in trials)),
                            raw=[r[key] for r in trials])
        print("  mean over trials:", flush=True)
        for key, r in agg.items():
            print(f"    {key:<16} IT={r['it']:7.1f}  CPU={r['cpu']:7.3f}s  conv {r['converged']}/{N_TRIALS}",
                  flush=True)
        out["dense"]["per_n"][str(n)] = dict(treabk_alpha=alpha, results=agg)
        save(out)


def sparse(out):
    s = load("ex2-sparse-auto.json")
    configs = [("nos5", 12, 1e-2, 300), ("ash85", 5, 1e-3, 300), ("Cities", 2, 1e-3, 6000),
               ("WorldCities", 5, 1e-1, 6000), ("gre_216a", 9, 1e-3, 6000)]
    out["sparse"] = dict(setup=dict(tol=1e-6, eta_tgdbek=0.6, etas=ETAS), problems={})
    for name, N3, noise, T in configs:
        print(f"\n=== {name} ===", flush=True)
        A, B, X_ls = sparse_problem(name, N3, noise)
        alpha = s["problems"][name]["results"]["TREABK"]["alpha"]
        out["sparse"]["problems"][name] = dict(shape=list(A.shape), T=T, noise=noise,
                                               results=run_problem(A, B, X_ls, T, 1e-6, 0.6, alpha,
                                                                   label=name))
        save(out)


def images(out):
    im = load("ex3-ex4-images-auto.json")
    out["images"] = dict(setup=dict(tol=1e-5, T=1000, eta_tgdbek=0.5, etas=ETAS), problems={})
    probs = [("color", rae.make_blur_tensor(200, 3, sigma=4.0, band=32),
              rae.load_rgb_tensor(rb.FLOWER, N=200), 1e-2),
             ("gray", rae.make_blur_tensor(128, 27, sigma=4.0, band=64),
              rae.make_shepp_logan_tensor(N=128, p=27), 1e-3)]
    for name, A, X_true, noise in probs:
        print(f"\n=== {name} ===", flush=True)
        Bc = tp(A, X_true); B = Bc + rae.make_noise(Bc, noise, SEED)
        X_ls = rb.tpa(A, B, None)
        alpha = im["problems"][name]["results"]["TREABK"]["alpha"]
        out["images"]["problems"][name] = dict(
            shape=list(A.shape), psnr_reference=rb._psnr(X_ls, X_true),
            results=run_problem(A, B, X_ls, 1000, 1e-5, 0.5, alpha, X_true=X_true, label=name))
        save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="dense,sparse,images")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    which = args.only.split(",")
    BASELINES = args.baselines
    OUTF = os.path.join(rb.OUT, args.out) if args.out else \
        os.path.join(rb.OUT, "ex-pf-cgls.json" if BASELINES else "ex-pf.json")
    out = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
    out["meta"] = dict(device=str(device), dtype=str(dtype), steps=STEPS, baselines=BASELINES)
    for part, fn in [("dense", dense), ("sparse", sparse), ("images", images)]:
        if part in which:
            fn(out)
    print(f"\nSaved {OUTF}", flush=True)
