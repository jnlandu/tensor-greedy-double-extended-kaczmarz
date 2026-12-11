"""
TGDBEK algorithm implementations.
"""

import time
import numpy as np
import torch

from tensor_toolbox.tensorLinalg import (
    t_product,
    t_transpose,
    t_pinv_apply,
)

from tgdbek.utils import rel_se


# Number of times the float64 fallback below was used (reset by the caller).
PINV_FALLBACKS = 0


def _pinv_apply(A_blk, Y, rcond):
    """(A_blk)^dagger * Y under the t-product.

    Uses t_pinv_apply (float32, on A's device). In rare cases the float32 SVD
    inside torch.linalg.pinv does not converge (LinAlgError from gesdd), e.g. on
    some row blocks of the Toeplitz blur operator of Example 4.3. The same
    pseudoinverse is then computed in float64 on the CPU, slice by slice in
    the Fourier domain, and cast back.
    """
    global PINV_FALLBACKS
    # rcond=None: torch.linalg.pinv's default cutoff max(rows, cols) * eps
    # (resolved here because t_pinv_apply passes rcond positionally).
    if rcond is None:
        rcond = max(A_blk.shape[0], A_blk.shape[1]) * torch.finfo(A_blk.dtype).eps
    try:
        return t_pinv_apply(A_blk, Y, rcond=rcond)
    except torch.linalg.LinAlgError:
        PINV_FALLBACKS += 1
        Af = torch.fft.fft(A_blk.detach().cpu().double(), dim=2)
        Yf = torch.fft.fft(Y.detach().cpu().double(), dim=2)
        Xf = torch.stack([torch.linalg.pinv(Af[:, :, s], rcond=rcond) @ Yf[:, :, s]
                          for s in range(Af.shape[2])], dim=2)
        X = torch.fft.ifft(Xf, dim=2).real
        return X.to(device=A_blk.device, dtype=A_blk.dtype)


def tgdbek_algorithm_faithful(A, B, T, x_ls, eta=0.9, tol=1e-5, rcond=1e-12):
    """
    Faithful TGDBEK (per the latest screenshot with corrected J_k):

    Z-step:
      eps_z^k = eta * max_j  || (A_{:,j,:})^T * Z^k ||_F^2 / ||A_{:,j,:}||_F^2
      U_k = { j : ||(A_{:,j,:})^T * Z^k||_F^2 >= eps_z^k * ||A_{:,j,:}||_F^2 }
      Z^{k+1} = Z^k - A_{:,U_k,:} * (A_{:,U_k,:})^dagger * Z^k

    X-step (corrected):
      eps_x^k = eta * max_i  ||B_{i,:,:} - Z^{k+1}_{i,:,:} - A_{i,:,:}*X^k||_F^2 / ||A_{i,:,:}||_F^2
      J_k = { i : ||B_i - Z_i^{k+1} - A_i*X^k||_F^2 >= eps_x^k * ||A_i||_F^2 }
      X^{k+1} = X^k + (A_{J_k,:,:})^dagger * (B_{J_k,:,:} - Z^{k+1}_{J_k,:,:} - A_{J_k,:,:}*X^k)

    Parameters
    ----------
    A : (m, n, p) tensor
    B : (m, k, p) tensor
    T : int max iterations
    x_ls : (n, k, p) tensor reference (e.g. least-squares solution)
    eta : greedy parameter in (0,1]
    tol : stopping threshold on RSE
    rcond : rcond for torch.linalg.pinv. None: PyTorch's default,
            max(rows, cols) * eps of the dtype, for each Fourier slice.

    Returns (same style you use)
    -------
    (X_np, iters, res_hist, x_hist_np), runtime
    """
    m, n, p = A.shape
    m_b, k, p_b = B.shape
    assert (m == m_b) and (p == p_b), "A:(m,n,p), B:(m,k,p) required"

    device = A.device
    dtype = A.dtype

    X = torch.zeros((n, k, p), dtype=dtype, device=device)
    Z = B.clone()

    # Precompute squared Frobenius norms of tensor-columns and tensor-rows
    # ||A_{:,j,:}||_F^2 over dims (0,2); shape (n,)
    col_norms_sq = torch.sum(A**2, dim=(0, 2)) + 1e-12
    # ||A_{i,:,:}||_F^2 over dims (1,2); shape (m,)
    row_norms_sq = torch.sum(A**2, dim=(1, 2)) + 1e-12

    res_hist = []
    x_hist = []

    res_hist.append(float(rel_se(X, x_ls)))
    x_hist.append(X.clone())

    t0 = time.time()
    with torch.no_grad():
        # A^T does not change: form it once, outside the loop.
        trans_A = t_transpose(A)      # (n, m, p)

        for iter_k in range(T):

            # =========================================================
            # Z-step: greedy set U_k (exactly as in the screenshot)
            # =========================================================

            trans_A_Z = t_product(trans_A, Z) # (n, m, p) * (m, k, p) = (n, k, p)
            scores_z = torch.sum(trans_A_Z**2, dim=(1, 2)) / col_norms_sq

            del trans_A_Z  # to free memory

            eps_z = eta * torch.max(scores_z)
            U_k = torch.where(scores_z >= eps_z)[0]

            del eps_z
            del scores_z


            # Block projection: Z <- Z - A_U * (A_U)^dagger * Z
            A_U = A[:, U_k, :]                 # (m, |U|, p)
            W = _pinv_apply(A_U, Z, rcond=rcond)  # (|U|, k, p) = (A_U)^dagger * Z
            Z = Z - t_product(A_U, W)          # (m, k, p)

            del W
            del A_U
            del U_k

            # =========================================================
            # X-step: corrected greedy set J_k (row-wise residual!)
            # =========================================================
            AX = t_product(A, X)               # (m, k, p)
            R = B - Z - AX                     # (m, k, p)

            del AX
            scores_x = torch.sum(R**2, dim=(1, 2)) / row_norms_sq
            eps_x = eta * torch.max(scores_x)
            J_k = torch.where(scores_x >= eps_x)[0]

            del scores_x
            del eps_x

            # Block correction: X <- X + (A_J)^dagger * (B_J - Z_J - A_J*X)
            # The right-hand side is the J_k rows of R = B - Z - A*X, already
            # formed above: no second t-product with A_J is needed.
            A_J = A[J_k, :, :]  # (|J|, n, p)
            rhs = R[J_k, :, :]  # (|J|, k, p)
            del R
            dX = _pinv_apply(A_J, rhs, rcond=rcond)               # (n, k, p)
            X = X + dX

            del A_J
            del rhs
            del dX

            # =========================================================
            # Monitor with RSE to x_ls (your style)
            # =========================================================
            rse = rel_se(X, x_ls)
            res_hist.append(float(rse))
            x_hist.append(X.clone())
            
            if rse < tol:
                break

    runtime = time.time() - t0

    return (
        X.detach().cpu().numpy(),
        iter_k + 1,
        np.array(res_hist),
        np.array([x.detach().cpu().numpy() for x in x_hist])
    ), runtime