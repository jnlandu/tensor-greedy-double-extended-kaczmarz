#!/usr/bin/env python3
"""
revision_nos5_precision.py — TGDBEK on nos5 (Example 4.2) with the truncation and
precision variants discussed for Table 2:

  gpu-f32-auto   MPS, float32, rcond = max(m,n)*eps   (the setting of Table 2)
  gpu-f32-1e-2   MPS, float32, rcond = 1e-2
  cpu-f32-auto   CPU, float32, rcond = max(m,n)*eps   (diagnostic: GPU vs FFT round trips)
  cpu-f64-auto   CPU, float64, rcond = max(m,n)*eps(float64)

Same code (tgdbek.methods.tgdbek_algorithm_faithful), eta = 0.6, T = 300, tol = 1e-6.
For the CPU runs, the toolbox t_product (whose default device is MPS) is called with
device=A.device; t_pinv_apply already follows the device of its input.
In float64, X_* is recomputed in float64.

Output: results/nos5-precision.json
"""
import json, os
import numpy as np
import torch

import revision_baselines as rb
rb.AUTO = True
import tgdbek.methods as tgm
from tensor_toolbox import tensorLinalg as tl
from revision_figures import sparse_problem
from tgdbek.methods import tgdbek_algorithm_faithful

ETA, T, TOL = 0.6, 300, 1e-6
_tp_default = tgm.t_product


def run(A, B, X_ls, rcond, label):
    (_, k, h, _), t = tgdbek_algorithm_faithful(A, B, T, X_ls, eta=ETA, tol=TOL, rcond=rcond)
    h = np.asarray(h, dtype=float)
    jumps = int(np.sum(h[2:] > 5 * h[1:-1]))
    r = dict(it=int(k), cpu=float(t), rse=float(h[-1]), reached=bool(h[-1] < TOL),
             jumps_x5=jumps, hist=h.tolist(), device=str(A.device), dtype=str(A.dtype),
             rcond=rcond)
    print(f"  {label:<14} IT={k:4d}  CPU={t:7.3f}s  RSE={h[-1]:.3e}  jumps(x5)={jumps}"
          f"{'' if r['reached'] else '  (limit)'}", flush=True)
    return r


A, B, X_ls = sparse_problem("nos5", 12, 1e-2)
out = dict(setup=dict(eta=ETA, T=T, tol=TOL, shape=list(A.shape)), runs={})
print(f"nos5 {tuple(A.shape)}", flush=True)
out["runs"]["gpu-f32-auto"] = run(A, B, X_ls, None, "gpu-f32-auto")
out["runs"]["gpu-f32-1e-2"] = run(A, B, X_ls, 1e-2, "gpu-f32-1e-2")

tgm.t_product = lambda X, Y: tl.t_product(X, Y, device=X.device)
try:
    Ac, Bc, Xc = A.cpu(), B.cpu(), X_ls.cpu()
    out["runs"]["cpu-f32-auto"] = run(Ac, Bc, Xc, None, "cpu-f32-auto")
    Ad, Bd = Ac.double(), Bc.double()
    rc64 = max(Ad.shape[0], Ad.shape[1]) * torch.finfo(torch.float64).eps
    Xd = tl.t_pinv_apply(Ad, Bd, rcond=rc64)
    out["runs"]["cpu-f64-auto"] = run(Ad, Bd, Xd, None, "cpu-f64-auto")
finally:
    tgm.t_product = _tp_default

with open(os.path.join(rb.OUT, "nos5-precision.json"), "w") as f:
    json.dump(out, f, indent=1)
print("saved", os.path.join(rb.OUT, "nos5-precision.json"))
