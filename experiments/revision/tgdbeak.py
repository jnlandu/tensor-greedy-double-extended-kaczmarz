#!/usr/bin/env python3
"""
tgdbeak.py — prototype of a pseudoinverse-free (averaged) TGDBEK.

Same greedy sets as TGDBEK (tgdbek_algorithm_faithful):
    U_k = { j : ||A_{:,j,:}^T * Z||^2 / ||A_{:,j,:}||^2 >= eta * max }
    J_k = { i : ||R_i||^2 / ||A_{i,:,:}||^2 >= eta * max },  R = B - Z^{k+1} - A*X^k
but the two block projections are replaced by averaged single-slice steps
(as in REABK / TREABK, weights proportional to the slice norms):

    S = (A^T * Z)_{U_k}                     (already formed for the scores)
    Z <- Z - t_Z * A_{:,U,:} * S
    X <- X + t_X * A_{J,:,:}^T * R_J        (R_J already formed for the scores)

Step sizes
  * "fixed":    t_Z = alpha / ||A_{:,U,:}||_F^2,  t_X = alpha / ||A_{J,:,:}||_F^2
                (the TREABK step; alpha is a relaxation parameter)
  * "sd":       t_Z as "adaptive"; t_X = ||A_J^T R_J||^2 / ||A_J A_J^T R_J||^2 (exact line
                search on 1/2 ||A_J X - (B - Z)_J||^2: steepest descent on block J)
  * "adaptive": t_Z = ||S||^2 / ||A_U * S||^2,  t_X = ||R_J||^2 / ||A_J^T * R_J||^2
                (adaptive extrapolated step of Necoara (2019) for averaged block
                Kaczmarz, which with weights ||A_i||^2/||A_J||^2 reduces to this
                closed form; no parameter)
No pseudoinverse is computed.

Returns the same structure as the library methods:
    (X_np, iters, res_hist (with the initial RSE), None), runtime
"""
import time
import numpy as np
import torch
from tensor_toolbox.tensorLinalg import t_product as tp, t_transpose as tt
from trk_algorithms.utils import rel_se


def _nrm(X):
    """Frobenius norm, scaled so that it cannot overflow in float32."""
    m = X.abs().max()
    return m * torch.linalg.vector_norm(X / m) if m > 0 else m


def _ratio2(P, Q):
    """||P||^2 / ||Q||^2, formed as (||P|| / ||Q||)^2 to avoid overflow."""
    return (_nrm(P) / (_nrm(Q) + 1e-30)) ** 2


def tgdbeak(A, B, T, x_ls, eta=0.6, tol=1e-5, step="adaptive", alpha=1.0,
            return_sizes=False):
    m, n, p = A.shape
    K = B.shape[1]
    X = torch.zeros((n, K, p), dtype=A.dtype, device=A.device)
    Z = B.clone()
    col_sq = torch.sum(A**2, dim=(0, 2)) + 1e-12
    row_sq = torch.sum(A**2, dim=(1, 2)) + 1e-12
    hist = [float(rel_se(X, x_ls))]
    sizes = []
    At = tt(A)
    t0 = time.time()
    with torch.no_grad():
        for k in range(T):
            # Z-step. The blocks are applied as 0/1 masks on full-size tensors: the
            # arithmetic is that of A_U * A_U^T * Z and A_J^T * R_J, but every tensor keeps
            # the same shape at every iteration (on MPS, blocks of varying sizes trigger
            # kernel recompilation and cost up to 5x more time per iteration).
            AtZ = tp(At, Z)                                       # (n, K, p)
            sz = torch.sum(AtZ**2, dim=(1, 2)) / col_sq
            mU = (sz >= eta * sz.max()).to(A.dtype)
            S = AtZ * mU[:, None, None]                           # A_U^T * Z, zero-padded
            G = tp(A, S)                                          # A_U * A_U^T * Z
            if step in ("adaptive", "sd"):
                tZ = _ratio2(S, G)
            else:
                tZ = alpha / (col_sq * mU).sum()
            Z = Z - tZ * G
            # X-step
            R = B - Z - tp(A, X)
            sx = torch.sum(R**2, dim=(1, 2)) / row_sq
            mJ = (sx >= eta * sx.max()).to(A.dtype)
            RJ = R * mJ[:, None, None]                            # R_J, zero-padded
            D = tp(At, RJ)                                        # A_J^T * R_J
            if step == "adaptive":
                tX = _ratio2(RJ, D)
            elif step == "sd":                                    # steepest descent on block J
                tX = _ratio2(D, tp(A, D) * mJ[:, None, None])     # ||D||^2 / ||A_J * D||^2
            else:
                tX = alpha / (row_sq * mJ).sum()
            X = X + tX * D
            if return_sizes:
                sizes.append((int(mU.sum()), int(mJ.sum())))
            rse = float(rel_se(X, x_ls))
            hist.append(rse)
            if not np.isfinite(rse) or rse < tol:
                break
    runtime = time.time() - t0
    out = (X.detach().cpu().numpy(), k + 1, np.array(hist), None), runtime
    return (out, sizes) if return_sizes else out
