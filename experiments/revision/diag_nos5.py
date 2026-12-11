#!/usr/bin/env python3
"""
diag_nos5.py — why is the RSE of TGDBEK spiky on nos5?

With E = X - X_*, B = A*X_* + B_perp, one TGDBEK X-step reads
    E^{k+1} = (I - P_J) E^k + A_J^dagger * (B_perp - Z^{k+1})_J ,
so the error of Z on the rows J is amplified by ||A_J^dagger|| = 1/sigma_min(A_J)
(smallest singular value kept by the pseudoinverse, over the Fourier slices).

Part 1 (rcond = auto): per iteration, record |J_k|, sigma_max/sigma_min of the
kept spectrum of A_J, ||(B_perp - Z^{k+1})_J||_F, the bound
||A_J^dagger|| * ||(B_perp - Z)_J|| relative to ||X_*||, and the RSE.
Part 2: rcond sweep.
"""
import json, os, sys
import numpy as np
import torch

import revision_baselines as rb
rb.AUTO = True
import v1_experiments as rae
from v1_experiments import device, dtype, tgdbek_algorithm_faithful
import tgdbek.methods as tgm
from tensor_toolbox.tensorLinalg import t_product as tp, t_frobenius_norm as tfn
from revision_figures import sparse_problem

A, B, X_ls = sparse_problem("nos5", 12, 1e-2)
T, TOL, ETA = 300, 1e-6, 0.6
Bp = B - tp(A, X_ls)
nX = float(tfn(X_ls))
print("A", tuple(A.shape), " ||B_perp||/||B|| =", float(tfn(Bp) / tfn(B)), flush=True)


def kept_spectrum(Ablk, rcond):
    if rcond is None:
        rcond = max(Ablk.shape[0], Ablk.shape[1]) * torch.finfo(Ablk.dtype).eps
    S = torch.linalg.svdvals(torch.fft.fft(Ablk.cpu().double(), dim=2).permute(2, 0, 1))
    smax = S.max(dim=1).values
    keep = S > rcond * smax[:, None]
    smin = torch.where(keep, S, torch.full_like(S, np.inf)).min(dim=1).values
    return float(S.max()), float(smin.min())


def run(rcond, trace):
    rows, state = [], {}
    orig = tgm._pinv_apply
    # J_k is recomputed exactly as in tgdbek_algorithm_faithful, from Z^{k+1}
    # and X^k (X^k = sum of the previous X-step updates).
    row_sq = torch.sum(A**2, dim=(1, 2)) + 1e-12
    state["X"] = torch.zeros((A.shape[1], B.shape[1], A.shape[2]), device=A.device, dtype=A.dtype)

    def wrapped2(A_blk, Y, rcond):
        rc = rcond
        out = orig(A_blk, Y, rc)
        if "Z" not in state:
            state["Z"] = Y - tp(A_blk, out)
            return out
        Z = state.pop("Z")
        R = B - Z - tp(A, state["X"])
        sc = torch.sum(R**2, dim=(1, 2)) / row_sq
        idx = torch.where(sc >= ETA * torch.max(sc))[0]
        assert idx.numel() == A_blk.shape[0] and torch.equal(A[idx], A_blk)
        state["X"] = state["X"] + out
        dZ = float(tfn((Bp - Z)[idx]))
        smax, smin = kept_spectrum(A_blk, rc)
        rows.append(dict(J=int(A_blk.shape[0]), cond=smax / smin, smin=smin,
                         dZJ=dZ, dZ=float(tfn(Bp - Z)), bound=dZ / smin / nX))
        return out
    tgm._pinv_apply = wrapped2 if trace else orig
    try:
        (_, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=ETA, tol=TOL, rcond=rcond)
    finally:
        tgm._pinv_apply = orig
    return int(k), float(t), np.asarray(h, float), rows



k, t, h, rows = run(None, True)
out = dict(auto=dict(it=k, rse=h.tolist(), rows=rows))
rse = h[1:]
jump = np.r_[False, rse[1:] > 5 * rse[:-1]]          # RSE grows by > 5x in one step
cond = np.array([r["cond"] for r in rows]); bound = np.array([r["bound"] for r in rows])
print(f"\nrcond=auto: IT={k}, {jump.sum()} jumps (x5)")
print(f"  cond(A_J): median {np.median(cond):.2e}; at jumps median {np.median(cond[jump]):.2e}, "
      f"elsewhere (k>60) median {np.median(cond[60:][~jump[60:]]):.2e}")
print(f"  sqrt(RSE) vs bound ||A_J^+|| ||(B_perp-Z)_J||/||X*|| (k>60): corr(log) = "
      f"{np.corrcoef(np.log(np.sqrt(rse[60:])), np.log(bound[60:]))[0,1]:.2f}")
print(f"  ||B_perp - Z|| / ||B_perp|| at k=60,150,300: " +
      ", ".join(f"{rows[i]['dZ']/float(tfn(Bp)):.1e}" for i in (59, 149, len(rows)-1)))
for i in np.where(jump)[0][:8]:
    r = rows[i]
    print(f"   jump at k={i+1:3d}: RSE {rse[i-1]:.1e}->{rse[i]:.1e}  |J|={r['J']:3d}  "
          f"cond={r['cond']:.1e}  smin={r['smin']:.1e}  bound={r['bound']:.1e}")

print("\nrcond sweep (eta=0.6, T=300, tol=1e-6):")
out["sweep"] = {}
for rc in [None, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
    k, t, h, _ = run(rc, False)
    out["sweep"][str(rc)] = dict(it=k, cpu=t, final=float(h[-1]), min=float(h.min()))
    print(f"  rcond={rb._rcname(rc):>6}: IT={k:4d}  CPU={t:6.2f}s  final RSE={h[-1]:.2e}  "
          f"min RSE={h.min():.2e}", flush=True)
with open(os.path.join(rb.OUT, "diag-nos5.json"), "w") as f:
    json.dump(out, f, indent=1)
